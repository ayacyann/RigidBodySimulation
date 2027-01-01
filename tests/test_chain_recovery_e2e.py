"""Blender regression coverage for Delete Chain Keys -> reset -> simulate."""
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_gpu_bake_cache_e2e import CHAIN, _curves, _keys, bridge  # noqa: E402

OTHER = ("Ribbon_01", "Ribbon_02", "Ribbon_03")
START, END = 0, 8


def _rig(two=False, foreign=False):
    arm, _ = bridge._build_test_rig()
    if two:
        bpy.ops.object.mode_set(mode="EDIT")
        edit = arm.data.edit_bones
        parent = edit["Head"]
        for source, name in zip(CHAIN, OTHER):
            bone = edit.new(name)
            bone.parent = parent
            bone.head, bone.tail = edit[source].head.copy(), edit[source].tail.copy()
            bone.head.x += 0.5
            bone.tail.x += 0.5
            bone.use_connect = source != CHAIN[0]
            parent = bone
        bpy.ops.object.mode_set(mode="OBJECT")
    scene = bpy.context.scene
    settings = scene.rbs_settings
    settings.bake_frame_start, settings.bake_frame_end = START, END
    settings.frames_bake_rotation_only = True
    settings.frames_bake_new_action = False
    settings.frames_bake_scope = "ALL_CHAINS"
    settings.use_pose_angle_clamp = True
    for group in ([CHAIN, OTHER] if two else [CHAIN]):
        bridge._select_pose_bones(arm, group)
        assert bpy.ops.rbs.build_chain() == {"FINISHED"}
    if foreign:
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.mesh.primitive_cube_add(size=0.3, location=(5, 6, 7))
        assert bpy.ops.rigidbody.object_add() == {"FINISHED"}
        bpy.context.object.select_set(False)
        arm.select_set(True)
    bridge._select_pose_bones(arm, CHAIN)
    return scene, arm, settings


def _seed(arm, *, edited_tip=False):
    for bone in arm.pose.bones:
        for frame in range(END + 1):
            manual = edited_tip and bone.name == CHAIN[-1] and frame == 4
            bone.location = (0.1 if manual else 1e-7, 0.0, -1e-7)
            bone.keyframe_insert("location", frame=frame)
            if bone.name == "Head":
                bone.rotation_quaternion.y = 0.04 * frame
                bone.keyframe_insert("rotation_quaternion", frame=frame)
            bone.keyframe_insert("scale", frame=frame)
        if bone.name != CHAIN[0]:
            for frame in (END + 1, 30):
                bone.location = (0.2, -0.5, 0.2)
                bone.keyframe_insert("location", frame=frame)
    for curve in _curves(arm):
        if curve.data_path.endswith(".location"):
            curve.mute = True
            for point in curve.keyframe_points:
                point.interpolation = "LINEAR" if point.co.x < END else "CONSTANT"


def _expected(arm, names):
    paths = {arm.pose.bones[name].path_from_id("location") for name in names}
    result = {}
    for key, points in _keys(arm).items():
        if key[0] in paths:
            points = tuple(p for p in points if not START <= p[0][0] <= END)
        if points:
            result[key] = points
    return result


def _driver_list(arm, names=CHAIN):
    from RigidBodySimulation.modules import chain

    bodies, anchors, _ = chain._chain_pose_targets(bpy.context.scene, arm)
    return [c for name, c in chain._chain_simulation_drivers(arm, bodies + anchors) if name in names]


def _legacy():
    scene, arm, settings = _rig()
    _seed(arm, edited_tip=True)
    drivers = _driver_list(arm)
    assert len(drivers) >= 5
    custom = arm.pose.bones[CHAIN[0]].constraints.new("DAMPED_TRACK")
    custom.name, custom.mute = "Manual follow", True
    other = arm.pose.bones["Head"].constraints.new("LIMIT_ROTATION")
    other.name, other.mute = "RBS_SIMULATION_LIMIT_ROTATION", True
    assert bpy.ops.rbs.toggle_physics_mute() == {"FINISHED"}
    assert all(c.mute for c in drivers)
    scene.rigidbody_world.enabled = False
    original = _keys(arm)
    expected = _expected(arm, CHAIN[:2])
    # No mutation (including the mute flag) until the slot is private.
    shared = bpy.data.objects.new("Shared", arm.data.copy())
    scene.collection.objects.link(shared)
    ad = shared.animation_data_create()
    ad.action = arm.animation_data.action
    ad.action_slot = arm.animation_data.action_slot
    assert bpy.ops.rbs.delete_rigid_chain_frames() == {"CANCELLED"}
    assert original == _keys(arm) and not scene.rigidbody_world.enabled
    assert all(c.mute for c in drivers) and arm.get("rbs_physics_muted")
    bpy.data.objects.remove(shared, do_unlink=True)
    bridge._select_pose_bones(arm, ["Head"])
    settings.frames_bake_running = True
    assert bpy.ops.rbs.delete_rigid_chain_frames() == {"CANCELLED"}
    settings.frames_bake_running = False
    assert bpy.ops.rbs.delete_rigid_chain_frames() == {"FINISHED"}
    assert scene.rigidbody_world.enabled and not any(c.mute for c in drivers)
    assert not arm.get("rbs_physics_muted") and not arm.get("rbs_physics_muted_list")
    assert custom.mute and other.mute
    assert _keys(arm) == expected
    assert bpy.ops.rbs.delete_rigid_chain_frames() == {"CANCELLED"}
    # No metadata or position samples left. Recover individually muted drivers too.
    for c in drivers:
        c.mute = True
    assert bpy.ops.rbs.delete_rigid_chain_frames() == {"FINISHED"}
    assert not any(c.mute for c in drivers)
    assert bpy.ops.rbs.reset_body_positions() == {"FINISHED"}
    assert _keys(arm) == expected and custom.mute and other.mute
    print("CHAIN_LEGACY_RECOVERY_OK")


def _selected(new_action, *, foreign=False, change_range=False):
    from RigidBodySimulation.modules import core, frames

    scene, arm, settings = _rig(two=True, foreign=foreign)
    _seed(arm)
    original, original_keys = arm.animation_data.action, _keys(arm)
    expected = _expected(arm, CHAIN)
    drivers = _driver_list(arm)
    untouched = _driver_list(arm, OTHER)
    assert len(drivers) == len(untouched) >= 5
    drivers[1].mute = True  # This driver will not be in the bake's mute list.
    untouched[0].mute = True
    prev_other = [c.mute for c in untouched]
    settings.frames_bake_scope = "SELECTED_CHAINS"
    settings.frames_bake_new_action = new_action
    settings.frames_bake_step = 2
    assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
    assert bpy.ops.rbs.bake_to_frames() == {"FINISHED"}
    rows = core._read_scene_json_list(scene, frames._SCENE_BONES_KEY)
    assert {r[1] for r in rows} == set(CHAIN)
    assert all(c.mute for c in drivers)
    assert [c.mute for c in untouched] == prev_other
    # A switch of Action after baking must not clear another Action or the cache.
    ad = arm.animation_data
    baked = ad.action
    ad.action = baked.copy()
    wrong = _keys(arm)
    assert bpy.ops.rbs.delete_rigid_chain_frames() == {"CANCELLED"}
    assert _keys(arm) == wrong and scene.rigidbody_world.point_cache.is_baked
    assert core._read_scene_json_list(scene, frames._SCENE_BONES_KEY) == rows
    ad.action = baked
    if change_range:
        assert bpy.ops.rbs.delete_bake() == {"FINISHED"}
        settings.bake_frame_start, settings.bake_frame_end = 2, 5
    bridge._select_pose_bones(arm, OTHER)
    settings.frames_bake_scope = "ALL_CHAINS"
    if change_range:
        # A partial overlap is no longer allowed to delete the containing segment.
        assert bpy.ops.rbs.delete_rigid_chain_frames() == {"CANCELLED"}
        assert core._read_scene_json_list(scene, frames._SCENE_BONES_KEY) == rows
        settings.bake_frame_start, settings.bake_frame_end = START, END
    assert bpy.ops.rbs.delete_rigid_chain_frames() == {"FINISHED"}
    assert not core._read_scene_json_list(scene, frames._SCENE_BONES_KEY)
    assert not core._read_scene_json_list(scene, frames._SCENE_MUTED_KEY)
    assert not any(c.mute for c in drivers)
    assert [c.mute for c in untouched] == prev_other
    assert _keys(arm) == expected, set(_keys(arm)) ^ set(expected)
    if new_action:
        clean = ad.action
        assert clean != original
        ad.action = original
        assert _keys(arm) == original_keys
        ad.action = clean
    else:
        assert ad.action == original
    assert bool(scene.rigidbody_world.point_cache.is_baked) == foreign
    if foreign:
        assert bpy.ops.rbs.delete_bake() == {"FINISHED"}
    assert bpy.ops.rbs.reset_body_positions() == {"FINISHED"}
    assert _keys(arm) == expected
    print("CHAIN_SELECTED_RECOVERY_OK", new_action, foreign, change_range)


def _preserve_later_shot():
    scene, arm, settings = _rig()
    settings.frames_bake_rotation_only = False
    _seed(arm)
    for name in CHAIN:
        bone = arm.pose.bones[name]
        for frame in (-10, -2, 9, 27):
            bone.rotation_quaternion.x = 0.01 * frame
            bone.keyframe_insert("rotation_quaternion", frame=frame)
    for curve in _curves(arm):
        for point in curve.keyframe_points:
            if not START <= point.co.x <= END:
                point.interpolation = "BEZIER"
                point.type = "BREAKDOWN"
                point.handle_left_type = point.handle_right_type = "FREE"
                point.handle_left = (point.co.x - 0.2, point.co.y + 0.3)
                point.handle_right = (point.co.x + 0.7, point.co.y - 0.1)
    expected = _expected(arm, CHAIN)

    def outside():
        return {(curve.data_path, curve.array_index, point.co.x): (
                    point.type, point.handle_left_type, point.handle_right_type, point.interpolation,
                    tuple(point.co), tuple(point.handle_left), tuple(point.handle_right))
                for curve in _curves(arm) for point in curve.keyframe_points
                if not START <= point.co.x <= END}

    original = outside()
    assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
    assert bpy.ops.rbs.bake_to_frames() == {"FINISHED"}
    assert outside() == original
    assert bpy.ops.rbs.delete_rigid_chain_frames() == {"FINISHED"}
    scene.frame_set(9)
    assert outside() == original
    assert _keys(arm) == expected
    print("CHAIN_LATER_HANDLES_OK")


def _cache_only():
    from RigidBodySimulation.modules import gpu_solver, gpu_cache

    for stale in (False, True):
        scene, arm, settings = _rig()
        drivers = _driver_list(arm)
        drivers[1].mute = stale
        settings.solver_backend = "XPBD_GPU"
        try:
            assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
            assert gpu_cache.is_playing(scene)
            assert len(gpu_cache.playback_mutes(scene, arm)) == len(drivers) - int(stale)
            result = bpy.ops.rbs.delete_rigid_chain_frames()
            if stale:
                assert result == {"FINISHED"} and not gpu_cache.has_bake(scene)
                assert settings.gpu_preview_active
            else:
                # A healthy cache merely pauses the drivers. Do not destroy it.
                assert result == {"CANCELLED"} and gpu_cache.is_playing(scene)
                assert bpy.ops.rbs.delete_bake() == {"FINISHED"}
        finally:
            gpu_solver.stop_gpu_preview()
        assert not any(c.mute for c in drivers)
    print("CHAIN_CACHE_MUTES_OK")


def _xpbd():
    from RigidBodySimulation.modules import gpu_solver, gpu_cache

    scene, arm, settings = _rig()
    _seed(arm)
    expected = _expected(arm, CHAIN)
    drivers = _driver_list(arm)
    for con in drivers:
        con.mute = True
    scene.rigidbody_world.enabled = False
    settings.solver_backend = "XPBD_GPU"
    try:
        assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
        assert bpy.ops.rbs.bake_to_frames() == {"FINISHED"}
        assert gpu_cache.has_bake(scene) and not settings.gpu_preview_active
        assert bpy.ops.rbs.delete_rigid_chain_frames() == {"FINISHED"}
        assert not gpu_cache.has_bake(scene) and settings.gpu_preview_active
        session = gpu_solver._ACTIVE_SESSION
        assert session and all(not old for _, _, old in session.muted)
        assert not scene.rigidbody_world.enabled
        assert bpy.ops.rbs.delete_rigid_chain_frames() == {"CANCELLED"}
        assert gpu_solver._ACTIVE_SESSION is session
        assert bpy.ops.rbs.gpu_reset_state() == {"FINISHED"}
        scene.frame_set(2)
        assert session.last_frame == 2
    finally:
        gpu_solver.stop_gpu_preview()
    assert scene.rigidbody_world.enabled and not any(c.mute for c in drivers)
    assert _keys(arm) == expected
    print("CHAIN_XPBD_RECOVERY_OK")


def main():
    addon = bridge._load_addon()
    try:
        _legacy()
        _selected(False)
        _selected(True)
        _selected(False, change_range=True)
        _selected(False, foreign=True)
        _preserve_later_shot()
        _cache_only()
        _xpbd()
        print("CHAIN_RECOVERY_OK", bpy.app.version_string)
    finally:
        addon.unregister()


if __name__ == "__main__":
    main()
