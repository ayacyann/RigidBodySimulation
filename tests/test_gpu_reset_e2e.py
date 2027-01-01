"""Run with Blender 5.2 -b --factory-startup --python-exit-code 1 -P this file."""

import sys
import traceback
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_unity_bridge_e2e as bridge  # noqa: E402


CHAIN = ("Hair_01", "Hair_02", "Hair_03")
TARGET = 18


def animate(arm):
    scene = bpy.context.scene
    parent = bpy.data.objects.new("AnimatedParent", None)
    scene.collection.objects.link(parent)
    arm.parent = parent
    head = arm.pose.bones["Head"]
    arm.pose.bones[CHAIN[0]].rotation_mode = "AXIS_ANGLE"
    tip = arm.pose.bones[CHAIN[-1]]
    tip.rotation_mode = "XYZ"
    tip.rotation_euler.y = 0.17  # Authored channel without a key.
    for frame, x in ((1, 0.0), (TARGET, 0.65), (30, 0.9)):
        parent.location.x = x
        parent.rotation_euler.z = x * 0.7
        parent.keyframe_insert("location", index=0, frame=frame)
        parent.keyframe_insert("rotation_euler", index=2, frame=frame)
        head.location = (x * 0.1, x * 0.2, 0)
        head.rotation_quaternion = (1, 0.11 * x, -0.05 * x, 0.07 * x)
        head.scale = (1 + x * 0.12,) * 3
        for channel in ("location", "rotation_quaternion", "scale"):
            head.keyframe_insert(channel, frame=frame)
        tip.rotation_euler.x = x * 0.5
        tip.keyframe_insert("rotation_euler", index=0, frame=frame)
    return parent


def read_bones(arm):
    bpy.context.view_layer.update()
    evaluated = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
    matrices = {}
    centers = {}
    for index, name in enumerate(CHAIN):
        bone = evaluated.pose.bones[name]
        matrices[name] = evaluated.matrix_world @ bone.matrix
        point = bone.tail if index == 0 else (bone.head + bone.tail) / 2
        centers[name] = evaluated.matrix_world @ point
    return matrices, centers


def animation_snapshot(gs, *owners):
    snapshot = []
    for owner in owners:
        data = owner.animation_data
        action = data.action
        snapshot.append((
            action.as_pointer(),
            getattr(getattr(data, "action_slot", None), "handle", None),
            tuple(
                (curve.data_path, curve.array_index, curve.mute, curve.extrapolation,
                 tuple((tuple(key.co), tuple(key.handle_left), tuple(key.handle_right),
                        key.interpolation) for key in curve.keyframe_points))
                for curve in gs._get_action_fcurves(action, owner)
            ),
        ))
    return snapshot


def assert_rotation(actual, expected, label):
    q = expected.to_quaternion()
    assert abs(np.dot(actual, (q.x, q.y, q.z, q.w))) > 0.99999, label


def assert_identity(bone):
    np.testing.assert_allclose(bone.location, (0, 0, 0), atol=1e-6, err_msg=bone.name)
    np.testing.assert_allclose(bone.scale, (1, 1, 1), atol=1e-6, err_msg=bone.name)
    np.testing.assert_allclose(bone.rotation_euler, (0, 0, 0), atol=1e-6, err_msg=bone.name)
    np.testing.assert_allclose(bone.rotation_quaternion, (1, 0, 0, 0), atol=1e-6, err_msg=bone.name)
    assert abs(bone.rotation_axis_angle[0]) < 1e-6, bone.name
    np.testing.assert_allclose(bone.matrix_basis, np.eye(4), atol=1e-6, err_msg=bone.name)


def check_reset(gs, operator, mode):
    arm, _ = bridge._build_test_rig()
    scene = bpy.context.scene
    scene.frame_start = 1
    from test_segment_detection_e2e import camera_cuts
    camera_cuts(scene, (1, 19))
    scene["RBS分段烘焙"] = '[[1,18],[19,30]]'
    parent = animate(arm)
    # Before physics exists, derive reference matrices for a neutral chain
    # inheriting the animated Head and parent. Only keyed X returns on a cut.
    tip_bone = arm.pose.bones[CHAIN[-1]]
    tip_bone.rotation_euler.y = 0.0
    scene.frame_set(TARGET + 1)
    cut_pose, cut_centers = read_bones(arm)
    scene.frame_set(TARGET)
    tip_bone.rotation_euler.x = 0.0
    expected, centers = read_bones(arm)
    tip_bone.rotation_euler.y = 0.17
    scene.frame_set(1)

    settings = scene.rbs_settings
    settings.chain_radius = 0.015
    settings.gpu_preview_mode = mode
    bridge._select_pose_bones(arm, list(CHAIN))
    assert bpy.ops.rbs.build_chain() == {"FINISHED"}
    scene.frame_set(2)
    try:
        settings.solver_backend = "XPBD_GPU"
        session = gs._ACTIVE_SESSION
        assert session is not None
        if gs._ensure_gpu_context():
            assert isinstance(session.solver, gs.BlenderGpuXpbdSolver)
        print("backend", session.solver.backend_name)
        for frame in range(3, TARGET + 1):
            scene.frame_set(frame)

        assert session.last_frame == scene.frame_current == TARGET
        if mode == "LIVE_ARMATURE":
            assert session.readback_count > 0
        before, _ = read_bones(arm)
        tip = CHAIN[-1]
        pose_error = np.max(np.abs(np.asarray(before[tip]) - np.asarray(expected[tip])))
        assert pose_error > 1e-3, "Playback must visibly change the partially keyed tip"
        state = session.solver.read_state().reshape((-1, 6, 4))
        speed = np.max(np.abs(state[1:, 4:6, :3]))
        assert speed > 1e-3, "Playback must generate dynamic velocity"
        print(f"{operator.idname()} frame={TARGET} pose_error={pose_error:.6g} speed={speed:.6g}", flush=True)

        # Perturb all transform channels, including the passive root. Select
        # only a normal keyed bone and turn on auto-key to catch broad resets.
        for bone_name in CHAIN:
            pb = arm.pose.bones[bone_name]
            pb.location = (0.17, -0.05, 0.02)
            pb.scale = (1.1, 0.7, 1.3)
            pb.rotation_euler = (0.22, 0.11, -0.23)
            pb.rotation_axis_angle = (0.31, 0, 0, 1)
            pb.rotation_quaternion = (0.8, 0.6, 0, 0)
        bridge._select_pose_bones(arm, ["Head"])
        scene.tool_settings.use_keyframe_insert_auto = True
        bpy.context.view_layer.update()
        head = arm.pose.bones["Head"].matrix_basis.copy()
        animation = animation_snapshot(gs, arm, parent)
        assert operator() == {"FINISHED"}
        assert scene.frame_current == TARGET
        assert animation_snapshot(gs, arm, parent) == animation

        np.testing.assert_array_equal(arm.pose.bones["Head"].matrix_basis, head)
        assert arm.data.bones.active.name == "Head"
        assert [arm.pose.bones[name].rotation_mode for name in CHAIN] == ["AXIS_ANGLE", "QUATERNION", "XYZ"]
        for name in CHAIN:
            assert_identity(arm.pose.bones[name])
        actual, _ = read_bones(arm)
        session = gs._ACTIVE_SESSION
        assert session is not None and session.last_frame == TARGET
        state = session.solver.read_state().reshape((-1, 6, 4))
        np.testing.assert_allclose(state[:, 4:6, :3], 0, atol=1e-6, rtol=0,
                                   err_msg="Reset retained GPU velocity")
        np.testing.assert_array_equal(state[:, 0, :3], state[:, 2, :3])
        np.testing.assert_array_equal(state[:, 1], state[:, 3])
        for i, name in enumerate(CHAIN):
            np.testing.assert_allclose(state[i, 0, :3], centers[name], atol=2e-5, rtol=0,
                                       err_msg=f"GPU position for {name}")
            assert_rotation(state[i, 1], expected[name], f"GPU rotation for {name}")
            np.testing.assert_allclose(actual[name], expected[name], atol=2e-5, rtol=0,
                                       err_msg=f"Neutral local pose for {name}")
        proxies = {obj["rbs_bone"]: obj for obj in scene.objects
                   if obj.get("rbs_kind") in {"BODY", "ANCHOR"} and obj.get("rbs_armature") == arm.name}
        assert set(proxies) == set(CHAIN)
        for name, body in proxies.items():
            matrix = body.matrix_world
            np.testing.assert_allclose(matrix.translation, centers[name], atol=2e-5, rtol=0,
                                       err_msg=f"Proxy position for {name}")
            q = matrix.to_quaternion()
            assert_rotation((q.x, q.y, q.z, q.w), expected[name], f"Proxy rotation for {name}")

        # A one-frame timeline advance may cross a declared shot boundary.
        scene.frame_set(TARGET + 1)
        state = session.solver.read_state().reshape((-1, 6, 4))
        np.testing.assert_allclose(state[:, 4:6, :3], 0, atol=1e-6, rtol=0)
        actual, _ = read_bones(arm)
        for i, name in enumerate(CHAIN):
            np.testing.assert_allclose(state[i, 0, :3], cut_centers[name], atol=2e-5)
            np.testing.assert_allclose(actual[name], cut_pose[name], atol=2e-5)
        assert animation_snapshot(gs, arm, parent) == animation
        # A subsequent reset must survive stopping preview. The original
        # unkeyed Euler Y value must not come back from the session snapshot.
        assert operator() == {"FINISHED"}
        settings.solver_backend = "BULLET_CPU"
        bpy.context.view_layer.update()
        assert gs._ACTIVE_SESSION is None
        for name in CHAIN:
            assert_identity(arm.pose.bones[name])
        assert animation_snapshot(gs, arm, parent) == animation
    finally:
        settings.solver_backend = "BULLET_CPU"


def main():
    bridge._load_addon()
    from RigidBodySimulation.modules import gpu_solver as gs

    failures = []
    for operator, mode in (
        (bpy.ops.rbs.gpu_reset_state, "LIVE_ARMATURE"),
        (bpy.ops.rbs.reset_body_positions, "LIVE_ARMATURE"),
        (bpy.ops.rbs.gpu_reset_state, "GPU_OVERLAY_ONLY"),
    ):
        try:
            check_reset(gs, operator, mode)
        except Exception:
            failures.append(f"{operator.idname()} ({mode})")
            traceback.print_exc()
    assert not failures, f"Reset regression failures: {', '.join(failures)}"
    print("GPU_RESET_REGRESSION_OK", bpy.app.version_string)


if __name__ == "__main__":
    main()
