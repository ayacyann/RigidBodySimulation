"""Blender 5.2 regression for live Bullet playback and an initially disabled world."""
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_gpu_bake_cache_e2e import CHAIN, bridge


def _build_sloping_chain():
    arm, _mesh = bridge._build_test_rig()
    scene = bpy.context.scene
    settings = scene.rbs_settings
    settings.bake_frame_start, settings.bake_frame_end = 1, 12
    settings.bake_preroll_frames = 0
    settings.frames_bake_scope = "ALL_CHAINS"
    bpy.ops.object.mode_set(mode="EDIT")
    for index, name in enumerate(CHAIN):
        bone = arm.data.edit_bones[name]
        if index:
            bone.head = bone.parent.tail
        bone.tail = bone.head + Vector((0.09, 0.0, -0.08))
    bpy.ops.object.mode_set(mode="OBJECT")
    bridge._select_pose_bones(arm, CHAIN)
    assert bpy.ops.rbs.build_chain() == {"FINISHED"}
    bpy.ops.object.mode_set(mode="OBJECT")
    scene.frame_set(1)
    return scene, arm, settings


def run():
    from RigidBodySimulation.modules import core, bake, segments

    scene, arm, settings = _build_sloping_chain()
    world = scene.rigidbody_world
    cache = world.point_cache
    tip = next(o for o in scene.objects if o.get("rbs_kind") == "BODY" and o.get("rbs_bone") == CHAIN[-1])
    joint = next(o for o in scene.objects if o.get("rbs_kind") == "CONSTRAINT"
                 and o.rigid_body_constraint.object2 == tip)
    constraint = joint.rigid_body_constraint
    original = core._original_joint_angles(joint)
    linear = constraint.spring_stiffness_x
    for enabled in (False, True, True):
        settings.bullet_natural_drape = enabled
        core._sync_bullet_drape(scene)
        assert (constraint.spring_stiffness_ang_x < original[0]) == enabled
        assert core._original_joint_angles(joint) == original
        assert constraint.spring_stiffness_x == linear

    assert core._rbs_playback_pre in bpy.app.handlers.animation_playback_pre
    scene.sync_mode = "AUDIO_SYNC"
    core._rbs_playback_pre(scene)
    assert scene.sync_mode == "NONE"
    core._rbs_playback_save_pre(None)
    assert scene.sync_mode == "AUDIO_SYNC"
    core._rbs_playback_save_post(None)
    assert scene.sync_mode == "NONE"

    def read(frame):
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        return (tip.evaluated_get(graph).matrix_world.translation.copy(),
                arm.evaluated_get(graph).pose.bones[CHAIN[-1]].tail.copy())

    live = [read(frame) for frame in range(1, 13)]
    assert all(live[4][index].z < live[0][index].z - 0.001 for index in (0, 1))
    core._rbs_playback_post(scene)
    assert scene.sync_mode == "AUDIO_SYNC"

    # In Blender 5.2 ptcache.bake can report FINISHED and is_baked for zero frames.
    world.enabled = False
    assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
    assert world.enabled and cache.is_baked and bake.bake_cache_info(bpy.context)["playing"]
    core._rbs_playback_pre(scene)
    assert scene.sync_mode == "AUDIO_SYNC"
    for frame in (1, 8, 5, 12):
        for actual, expected in zip(read(frame), live[frame - 1]):
            assert (actual - expected).length < 2e-4, (frame, actual, expected)
    assert bpy.ops.rbs.delete_bake() == {"FINISHED"}

    settings.bake_frame_end = 1
    assert bpy.ops.rbs.bake_cache() == {"CANCELLED"}
    assert not cache.is_baked and segments.BULLET_OUTPUT not in settings
    settings.bake_frame_end = 12
    world.enabled = False
    assert bpy.ops.rbs.reset_body_positions() == {"FINISHED"}
    assert world.enabled
    settings.solver_backend = "XPBD_GPU"
    assert constraint.spring_stiffness_ang_x == original[0]
    settings.solver_backend = "BULLET_CPU"
    assert world.enabled and core._original_joint_angles(joint) == original

    # An explicitly paused world shared with another dynamic body stays paused.
    bpy.ops.mesh.primitive_cube_add(location=(10, 0, 0))
    bpy.ops.rigidbody.object_add()
    bpy.context.view_layer.objects.active = arm
    world.enabled = False
    assert bpy.ops.rbs.bake_cache() == {"CANCELLED"}
    assert not world.enabled and not cache.is_baked
    print("BULLET_PLAYBACK_OK", bpy.app.version_string, flush=True)


if __name__ == "__main__":
    addon = bridge._load_addon()
    try:
        run()
    finally:
        addon.unregister()
