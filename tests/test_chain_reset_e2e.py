"""Run in Blender 5.2 with -b --factory-startup --python-exit-code 1 -P this file."""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_unity_bridge_e2e as bridge  # noqa: E402
from test_gpu_reset_e2e import CHAIN, animate, animation_snapshot, assert_identity  # noqa: E402


SIDE = ("SideRoot", "SideTip")
NORMAL = ("Head", "Control")


def build_rigs():
    arm, _ = bridge._build_test_rig()
    bpy.ops.object.mode_set(mode="EDIT")
    bones = arm.data.edit_bones
    for name, parent in ((SIDE[0], "Head"), (SIDE[1], SIDE[0]), ("Control", CHAIN[1])):
        bone = bones.new(name)
        bone.parent = bones[parent]
        bone.head = Vector((0.5, 0, 1.65)) if name == SIDE[0] else bone.parent.tail.copy()
        bone.tail = bone.head + Vector((0.065 if name == SIDE[1] else 0.0, 0.0, -0.16))
    bpy.ops.object.mode_set(mode="OBJECT")
    other = arm.copy()
    other.data = arm.data.copy()
    other.location.x = 2.0
    bpy.context.scene.collection.objects.link(other)
    arm.select_set(False)
    other.select_set(True)
    bridge._select_pose_bones(other, list(CHAIN))
    assert bpy.ops.rbs.build_chain() == {"FINISHED"}
    bpy.ops.object.mode_set(mode="OBJECT")
    other.select_set(False)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    parent = animate(arm)
    # Build away from neutral to catch follow offsets that undo the reset.
    arm.pose.bones[SIDE[0]].location = (0.3, 0.12, -0.04)
    arm.pose.bones[SIDE[0]].scale = (1.4, 1.4, 1.4)
    for names in (CHAIN, SIDE):
        bridge._select_pose_bones(arm, list(names))
        assert bpy.ops.rbs.build_chain() == {"FINISHED"}
    bridge._select_pose_bones(arm, ["Head"])
    assert bpy.ops.rbs.add_colliders() == {"FINISHED"}
    bridge._select_pose_bones(arm, ["Head", CHAIN[1]])
    bpy.context.scene.rbs_settings.distance_limit_match_mode = "SELECTED_PAIR"
    assert bpy.ops.rbs.add_distance_limit() == {"FINISHED"}
    return arm, other, parent


def check_alignment(arm):
    head = arm.pose.bones["Head"]
    to_world = arm.matrix_world @ head.matrix @ head.bone.matrix_local.inverted()
    seen = set()
    for obj in bpy.context.scene.objects:
        if obj.get("rbs_armature") != arm.name:
            continue
        kind = obj.get("rbs_kind")
        if kind in {"BODY", "ANCHOR"}:
            name = obj["rbs_bone"]
            seen.add(name)
            bone = arm.data.bones[name]
            center = bone.tail_local if kind == "ANCHOR" else (bone.head_local + bone.tail_local) * 0.5
            np.testing.assert_allclose(obj.matrix_world.translation, to_world @ center, atol=2e-5, err_msg=obj.name)
            rot = (to_world @ bone.matrix_local).to_quaternion()
            assert abs(rot.dot(obj.matrix_world.to_quaternion())) > 0.99999, obj.name
            assert obj.rigid_body.kinematic or kind == "BODY"
            pb = arm.pose.bones[name]
            np.testing.assert_allclose(arm.matrix_world @ pb.matrix, to_world @ bone.matrix_local,
                                       atol=2e-5, err_msg=name)
        elif kind == "CONSTRAINT":
            child = obj.rigid_body_constraint.object2
            pivot = to_world @ arm.data.bones[child["rbs_bone"]].head_local
            np.testing.assert_allclose(obj.matrix_world.translation, pivot, atol=2e-5, err_msg=obj.name)
    assert seen == set(CHAIN + SIDE)


def check_shot_boundary(gs):
    from RigidBodySimulation.modules import gpu_cache

    arm, _ = bridge._build_test_rig()
    scene = bpy.context.scene
    scene.frame_start = 0
    scene.gravity = (0, 0, 0)
    from test_segment_detection_e2e import camera_cuts
    camera_cuts(scene, (1, 9))
    scene["RBS分段烘焙"] = '[[1,8],[9,30]]'
    settings = scene.rbs_settings
    settings.chain_radius = 0.015
    settings.bake_frame_start, settings.bake_frame_end = 0, 8
    bridge._select_pose_bones(arm, CHAIN)
    assert bpy.ops.rbs.build_chain() == {"FINISHED"}
    for name in CHAIN:
        pb = arm.pose.bones[name]
        for frame, angle in ((9, 0.6), (12, 0.7)):
            pb.rotation_quaternion = Quaternion((1, 0, 0), angle)
            pb.keyframe_insert("rotation_quaternion", frame=frame)
    scene.frame_set(1)
    original = animation_snapshot(gs, arm)
    settings.solver_backend = "XPBD_GPU"
    try:
        session = gs._ACTIVE_SESSION
        assert session is not None
        assert arm.pose.bones[CHAIN[0]].rotation_quaternion.angle > 0.5
        assert bpy.ops.rbs.gpu_reset_state() == {"FINISHED"}
        start = session.last_pos.copy()
        for frame in (2, 1):
            scene.frame_set(frame)
            np.testing.assert_allclose(session.last_pos, start, atol=2e-5)
        assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
        bake = gpu_cache.get_bake(scene, arm)
        for name in CHAIN:
            np.testing.assert_allclose(bake.samples[name][:, :4], np.tile((1, 0, 0, 0), (9, 1)), atol=2e-5)
        assert bpy.ops.rbs.delete_bake() == {"FINISHED"}
    finally:
        settings.solver_backend = "BULLET_CPU"
    scene.frame_set(9)
    for name in CHAIN:
        assert abs(arm.pose.bones[name].rotation_quaternion.angle - 0.6) < 1e-5
    assert animation_snapshot(gs, arm) == original
    print("CHAIN_RESET_NEXT_SHOT_OK")


def main():
    bridge._load_addon()
    from RigidBodySimulation.modules import gpu_solver as gs

    arm, other, parent = build_rigs()
    scene = bpy.context.scene
    for pb in (arm.pose.bones["Control"], other.pose.bones[CHAIN[0]]):
        pb.location = (0.4, 0.3, -0.15)
        pb.rotation_quaternion = (0.8, 0, 0.6, 0)
        pb.scale = (1.1, 0.85, 1.2)
        for channel in ("location", "rotation_quaternion", "scale"):
            pb.keyframe_insert(channel, frame=8)
    bridge._select_pose_bones(arm, list(NORMAL))
    scene.frame_set(8, subframe=0.25)
    scene.tool_settings.use_keyframe_insert_auto = True
    # Include a manual adjustment on a keyed channel. frame_set would lose it.
    arm.pose.bones["Head"].location.x += 0.19
    arm.pose.bones[CHAIN[1]].constraints["RBS_SIMULATION_ROTATION"].mute = True
    bpy.context.view_layer.update()
    animation = animation_snapshot(gs, arm, other, parent)
    protected = [arm.pose.bones[name] for name in NORMAL] + list(other.pose.bones)
    originals = [pb.matrix_basis.copy() for pb in protected]
    mutes = [(c, c.mute) for pb in arm.pose.bones for c in pb.constraints]
    assert gs._ACTIVE_SESSION is None
    for op in (bpy.ops.rbs.reset_body_positions, bpy.ops.rbs.gpu_reset_state):
        for name in CHAIN + SIDE:
            pb = arm.pose.bones[name]
            pb.location = (0.1, 0.2, 0.3)
            pb.rotation_euler = (0.33, 0.2, -0.1)
            pb.rotation_axis_angle = (0.24, 0, 1, 0)
            pb.rotation_quaternion = (0.8, 0.6, 0, 0)
            pb.scale = (1.4, 0.6, 0.85)
        bpy.context.view_layer.update()
        assert op() == {"FINISHED"}
        arm.update_tag(refresh={"DATA"})
        bpy.context.view_layer.update()
        assert (scene.frame_current, scene.frame_subframe) == (8, 0.25)
        assert {pb.name for pb in bpy.context.selected_pose_bones} == set(NORMAL)
        assert all(c.mute == muted for c, muted in mutes)
        assert animation_snapshot(gs, arm, other, parent) == animation
        for pb, before in zip(protected, originals):
            np.testing.assert_array_equal(pb.matrix_basis, before, err_msg=pb.name)
        for name in CHAIN + SIDE:
            assert_identity(arm.pose.bones[name])
        check_alignment(arm)
        print("CHAIN_RESET_OK", op.idname(), bpy.app.version_string)
    scene.frame_set(9)
    bpy.context.view_layer.update()
    for obj in scene.objects:
        if obj.get("rbs_armature") == arm.name and obj.get("rbs_kind") in {"BODY", "ANCHOR", "DISTANCE_LINK"}:
            assert obj.rigid_body.kinematic == (obj["rbs_kind"] == "ANCHOR"), obj.name
    assert animation_snapshot(gs, arm, other, parent) == animation

    # A manual reset on one armature must leave another live session alone.
    bpy.ops.object.mode_set(mode="OBJECT")
    session = gs.start_xpbd_preview(bpy.context, armature=other)
    try:
        scene.frame_set(10)
        state = session.solver.read_state().copy()
        assert bpy.ops.rbs.gpu_reset_state() == {"FINISHED"}
        assert gs._ACTIVE_SESSION is session
        np.testing.assert_array_equal(session.solver.read_state(), state)
        for name in CHAIN + SIDE:
            assert_identity(arm.pose.bones[name])
    finally:
        gs.stop_gpu_preview()
    check_shot_boundary(gs)


if __name__ == "__main__":
    main()
