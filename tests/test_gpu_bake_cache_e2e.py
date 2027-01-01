"""Run with Blender --background --factory-startup --python-exit-code 1 --python this file."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_unity_bridge_e2e as bridge


CHAIN = ("Hair_01", "Hair_02", "Hair_03")
DYNAMIC = CHAIN[1:]
START, END = 4, 16
POSE_TOLERANCE = 2e-4


def _curves(arm):
    animation = arm.animation_data
    action = animation.action
    return action.layers[0].strips[0].channelbag(animation.action_slot).fcurves


def _keys(arm):
    return {
        (curve.data_path, curve.array_index): tuple(
            (tuple(key.co), tuple(key.handle_left), tuple(key.handle_right), key.interpolation)
            for key in curve.keyframe_points
        )
        for curve in _curves(arm)
    }


def _animation_snapshot(arm):
    return (
        sorted(action.as_pointer() for action in bpy.data.actions),
        arm.animation_data.action.as_pointer(),
        _keys(arm),
    )


def _pose(scene, arm, frame):
    scene.frame_set(frame)
    evaluated = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
    matrices = np.array([list(evaluated.pose.bones[name].matrix) for name in DYNAMIC])
    assert np.isfinite(matrices).all(), frame
    return matrices


def _assert_pose(scene, arm, frame, expected):
    np.testing.assert_allclose(
        _pose(scene, arm, frame), expected, atol=POSE_TOLERANCE, rtol=0,
        err_msg=f"Evaluated bone pose differs at frame {frame}",
    )


def _assert_write_rejected(arm, original):
    try:
        result = bpy.ops.rbs.bake_to_frames()
    except RuntimeError as exc:
        # Blender raises when an operator reports an error to its Python caller.
        assert str(exc).startswith("Error:"), str(exc)
    else:
        assert result == {"CANCELLED"}, result
    assert _animation_snapshot(arm) == original


def _assert_cache(info, backend="XPBD_GPU", *, playing=True, on_target=True):
    assert isinstance(info, dict), info
    assert (info["frame_start"], info["frame_end"]) == (START, END), info
    assert info["backend"] == backend, info
    assert info["is_gpu"] is (backend == "XPBD_GPU"), info
    assert info["on_target"] is on_target, info
    assert info["playing"] is playing, info
    if info["is_gpu"]:
        assert isinstance(info["bones"], tuple), info
        assert set(DYNAMIC) <= set(info["bones"]) <= set(CHAIN), info


def _build_chain():
    arm, mesh = bridge._build_test_rig()
    scene = bpy.context.scene
    settings = scene.rbs_settings
    bridge._select_pose_bones(arm, CHAIN)
    assert bpy.ops.rbs.build_chain() == {"FINISHED"}
    settings.bake_frame_start = START
    settings.bake_frame_end = END
    settings.bake_preroll_frames = 0
    return scene, settings, arm, mesh


def _assert_no_action(arm):
    assert arm.animation_data is None or arm.animation_data.action is None
    assert not bpy.data.actions


def _temporary_pose_state(arm):
    return {
        bone.name: (
            np.array(bone.matrix_basis),
            tuple((constraint.name, constraint.mute) for constraint in bone.constraints),
        )
        for bone in arm.pose.bones
    }


def _assert_temporary_pose_state(arm, expected):
    actual = _temporary_pose_state(arm)
    assert actual.keys() == expected.keys()
    for name, (matrix, constraints) in expected.items():
        np.testing.assert_allclose(actual[name][0], matrix, atol=POSE_TOLERANCE, rtol=0, err_msg=name)
        assert actual[name][1] == constraints, name


def _test_unanimated_round_trip(cache_info, gpu_cache_info):
    scene, settings, arm, _ = _build_chain()
    arm.pose.bones[DYNAMIC[0]].rotation_euler.x = 0.17
    original = _temporary_pose_state(arm)
    _assert_no_action(arm)
    settings.solver_backend = "XPBD_GPU"
    assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
    _assert_cache(cache_info(bpy.context))
    _assert_no_action(arm)
    frames = (END, START, START + 1, END)
    preview = {frame: _pose(scene, arm, frame) for frame in frames}
    _assert_no_action(arm)
    settings.solver_backend = "BULLET_CPU"
    _assert_cache(cache_info(bpy.context))
    assert bpy.ops.rbs.bake_cache() == {"CANCELLED"}

    with TemporaryDirectory(prefix="rbs-gpu-cache-") as directory:
        path = str(Path(directory) / "cache.blend")
        arm_name = arm.name
        assert bpy.ops.wm.save_as_mainfile(filepath=path) == {"FINISHED"}
        _assert_no_action(arm)
        assert bpy.ops.wm.open_mainfile(filepath=path) == {"FINISHED"}
        scene = bpy.context.scene
        settings = scene.rbs_settings
        arm = bpy.data.objects[arm_name]
        _assert_no_action(arm)
        assert settings.solver_backend == "BULLET_CPU"
        _assert_cache(cache_info(bpy.context))
        assert gpu_cache_info(bpy.context) is not None
        assert not scene.rigidbody_world.point_cache.is_baked
        for frame in frames:
            _assert_pose(scene, arm, frame, preview[frame])
            _assert_no_action(arm)
        settings.solver_backend = "XPBD_GPU"
        _assert_cache(cache_info(bpy.context))
        _assert_pose(scene, arm, END, preview[END])
        settings.solver_backend = "BULLET_CPU"
        assert bpy.ops.rbs.delete_bake() == {"FINISHED"}
        assert cache_info(bpy.context) is None
        assert gpu_cache_info(bpy.context) is None
        _assert_temporary_pose_state(arm, original)
        _assert_no_action(arm)
        assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
        _assert_cache(cache_info(bpy.context), "BULLET_CPU")
        assert gpu_cache_info(bpy.context) is None
        assert bpy.ops.rbs.delete_bake() == {"FINISHED"}


def _test_animated_cache(cache_info, gpu_cache_info):
    scene, settings, arm, mesh = _build_chain()

    # Animate the anchor in multiple directions so that replaying a frozen
    # position, or sampling the cache at the key-writing stride, is observable.
    head = arm.pose.bones["Head"]
    for frame, location in ((1, (0, 0, 0)), (8, (0.18, 0, 0)), (19, (-0.08, 0.05, 0))):
        head.location = location
        head.keyframe_insert("location", frame=frame)
    mesh.location.z = 0.05
    mesh.keyframe_insert("location", frame=1)

    original = _animation_snapshot(arm)
    settings.frames_bake_step = 3
    scene.frame_set(2)
    settings.solver_backend = "XPBD_GPU"

    assert cache_info(bpy.context) is None
    _assert_write_rejected(arm, original)
    assert cache_info(bpy.context) is None

    assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
    _assert_cache(cache_info(bpy.context))
    assert _animation_snapshot(arm) == original

    preview = {frame: _pose(scene, arm, frame) for frame in range(START, END + 1)}
    assert np.max(np.abs(preview[START + 1] - preview[START])) > POSE_TOLERANCE
    for frame in (END, START + 1, 12, START, 9, END, START + 1):
        _assert_pose(scene, arm, frame, preview[frame])
    assert _animation_snapshot(arm) == original

    # The scene has a cache, but it belongs to the original armature.
    bpy.ops.object.mode_set(mode="OBJECT")
    other = bpy.data.objects.new("OtherArmature", arm.data.copy())
    scene.collection.objects.link(other)
    bpy.context.view_layer.objects.active = other
    _assert_cache(cache_info(bpy.context), on_target=False)
    assert gpu_cache_info(bpy.context) is None
    assert bpy.ops.rbs.bake_cache() == {"CANCELLED"}
    bpy.context.view_layer.objects.active = arm
    _assert_cache(cache_info(bpy.context))

    assert bpy.ops.rbs.delete_bake() == {"FINISHED"}
    assert cache_info(bpy.context) is None
    _assert_write_rejected(arm, original)

    settings.frames_bake_step = 1
    assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
    _assert_cache(cache_info(bpy.context))
    for frame in range(START, END + 1):
        _assert_pose(scene, arm, frame, preview[frame])
    settings.solver_backend = "BULLET_CPU"
    _assert_cache(cache_info(bpy.context))
    assert gpu_cache_info(bpy.context) is not None
    assert bpy.ops.rbs.bake_cache() == {"CANCELLED"}
    assert not scene.rigidbody_world.point_cache.is_baked
    for frame in (END, START + 1, START, END):
        _assert_pose(scene, arm, frame, preview[frame])
    assert _animation_snapshot(arm) == original

    # Write at a different stride from the setting used during cache generation.
    settings.bake_frame_end = END - 1
    _assert_write_rejected(arm, original)
    _assert_cache(cache_info(bpy.context))
    settings.bake_frame_end = END
    settings.frames_bake_step = 5
    write_frames = (START, START + 5, START + 10, END)
    write_preview = {frame: _pose(scene, arm, frame) for frame in write_frames}
    assert _animation_snapshot(arm) == original
    assert bpy.ops.rbs.bake_to_frames() == {"FINISHED"}
    _assert_cache(cache_info(bpy.context), playing=False)

    written = _keys(arm)
    for channel, keys in original[2].items():
        assert written[channel] == keys, f"Changed existing animation on {channel}"
    for name in DYNAMIC:
        prefix = arm.pose.bones[name].path_from_id() + ".rotation_"
        rotation_curves = [keys for (path, _), keys in written.items() if path.startswith(prefix)]
        assert rotation_curves, f"No rotation keys were written for {name}"
        for keys in rotation_curves:
            assert tuple(key[0][0] for key in keys) == tuple(write_frames), (name, keys)

    # Compare the ordinary animation after cache playback has been disabled.
    for frame in reversed(write_frames):
        _assert_pose(scene, arm, frame, write_preview[frame])
    settings.solver_backend = "XPBD_GPU"
    assert bpy.ops.rbs.delete_frames_bake() == {"FINISHED"}
    info = cache_info(bpy.context)
    _assert_cache(info)
    assert info["playing"] is True, info
    assert _keys(arm) == original[2]
    _assert_pose(scene, arm, END, write_preview[END])

    assert bpy.ops.rbs.bake_to_frames() == {"FINISHED"}
    rewritten = _animation_snapshot(arm)
    settings.solver_backend = "BULLET_CPU"
    assert bpy.ops.rbs.delete_bake() == {"FINISHED"}
    assert cache_info(bpy.context) is None
    assert _animation_snapshot(arm) == rewritten


def _test_bullet_shared_cache(cache_info, gpu_solver):
    scene, settings, arm, _ = _build_chain()
    head = arm.pose.bones["Head"]
    for frame, x in ((1, 0.0), (8, 0.3), (19, -0.1)):
        head.location.x = x
        head.keyframe_insert("location", frame=frame)
    original = _animation_snapshot(arm)
    settings.solver_backend = "BULLET_CPU"
    assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
    _assert_cache(cache_info(bpy.context), "BULLET_CPU")
    assert _animation_snapshot(arm) == original
    frames = (END, START, START + 1, END)
    preview = {frame: _pose(scene, arm, frame) for frame in frames}
    assert np.max(np.abs(preview[START] - preview[END])) > POSE_TOLERANCE

    for backend in ("XPBD_GPU", "BULLET_CPU", "XPBD_GPU"):
        settings.solver_backend = backend
        assert gpu_solver._ACTIVE_SESSION is None
        assert bpy.ops.rbs.bake_cache() == {"CANCELLED"}
        _assert_cache(cache_info(bpy.context), "BULLET_CPU")
        assert scene.rigidbody_world.point_cache.is_baked
        assert gpu_solver.gpu_bake_cache_info(bpy.context) is None
        for frame in frames:
            _assert_pose(scene, arm, frame, preview[frame])
        assert _animation_snapshot(arm) == original

    with TemporaryDirectory(prefix="rbs-bullet-cache-") as directory:
        path = str(Path(directory) / "cache.blend")
        arm_name = arm.name
        assert bpy.ops.wm.save_as_mainfile(filepath=path) == {"FINISHED"}
        assert bpy.ops.wm.open_mainfile(filepath=path) == {"FINISHED"}
        scene = bpy.context.scene
        settings = scene.rbs_settings
        arm = bpy.data.objects[arm_name]
        assert settings.solver_backend == "XPBD_GPU"
        assert gpu_solver._ACTIVE_SESSION is None
        _assert_cache(cache_info(bpy.context), "BULLET_CPU")
        assert scene.rigidbody_world.point_cache.is_baked
        assert gpu_solver.gpu_bake_cache_info(bpy.context) is None
        for frame in frames:
            _assert_pose(scene, arm, frame, preview[frame])
        assert _keys(arm) == original[2]

    assert bpy.ops.rbs.bake_to_frames() == {"FINISHED"}
    written = _animation_snapshot(arm)
    assert written[2] != original[2]
    assert all(written[2][channel] == keys for channel, keys in original[2].items())
    assert bpy.ops.rbs.delete_bake() == {"FINISHED"}
    assert cache_info(bpy.context) is None
    assert not scene.rigidbody_world.point_cache.is_baked
    assert _animation_snapshot(arm) == written
    for frame in frames:
        _assert_pose(scene, arm, frame, preview[frame])
    assert bpy.ops.rbs.delete_frames_bake() == {"FINISHED"}
    assert _keys(arm) == original[2]
    assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
    _assert_cache(cache_info(bpy.context))
    assert not scene.rigidbody_world.point_cache.is_baked
    assert bpy.ops.rbs.delete_bake() == {"FINISHED"}


def _test_new_action_round_trip(cache_info, gpu_cache_info):
    scene, settings, arm, _ = _build_chain()
    euler_bone, axis_bone = (arm.pose.bones[name] for name in DYNAMIC)
    euler_bone.rotation_mode = "XYZ"
    euler_bone.rotation_euler.y = 0.25
    for frame, x in ((1, 0.12), (END, -0.18)):
        euler_bone.rotation_euler.x = x
        assert euler_bone.keyframe_insert("rotation_euler", index=0, frame=frame)
    axis_bone.rotation_mode = "AXIS_ANGLE"
    axis_bone.rotation_axis_angle = (0.42, 0.0, 1.0, 0.0)

    action = arm.animation_data.action
    action_name = action.name
    assert not action.use_fake_user
    original = _animation_snapshot(arm)
    assert set(original[2]) == {(euler_bone.path_from_id("rotation_euler"), 0)}

    # Use a fractional time outside the cached interval so the original pose
    # can be evaluated without cache playback overriding it.
    frame, subframe = START - 2, 0.375
    scene.tool_settings.use_keyframe_insert_auto = True
    scene.frame_set(frame, subframe=subframe)
    original_pose = _temporary_pose_state(arm)

    def assert_scene_time():
        assert (scene.frame_current, scene.frame_subframe) == (frame, subframe)
        assert scene.tool_settings.use_keyframe_insert_auto

    settings.solver_backend = "XPBD_GPU"
    assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
    assert_scene_time()
    _assert_cache(cache_info(bpy.context))
    assert _animation_snapshot(arm) == original
    assert not action.use_fake_user

    settings.solver_backend = "BULLET_CPU"
    settings.frames_bake_new_action = True
    assert bpy.ops.rbs.bake_to_frames() == {"FINISHED"}
    assert_scene_time()
    _assert_cache(cache_info(bpy.context), playing=False)
    written_action = arm.animation_data.action
    assert written_action != action
    written_name = written_action.name
    written_keys = _keys(arm)
    for rotation_path in (
        euler_bone.path_from_id("rotation_euler"),
        axis_bone.path_from_id("rotation_axis_angle"),
    ):
        assert any(
            path == rotation_path and {START, END} <= {key[0][0] for key in keys}
            for (path, _), keys in written_keys.items()
        ), rotation_path

    with TemporaryDirectory(prefix="rbs-new-action-") as directory:
        path = str(Path(directory) / "cache.blend")
        arm_name = arm.name
        assert bpy.ops.wm.save_as_mainfile(filepath=path) == {"FINISHED"}
        assert bpy.ops.wm.open_mainfile(filepath=path) == {"FINISHED"}
        scene = bpy.context.scene
        arm = bpy.data.objects[arm_name]
        assert_scene_time()
        assert scene.rbs_settings.solver_backend == "BULLET_CPU"
        assert arm.animation_data.action == bpy.data.actions[written_name]
        assert _keys(arm) == written_keys
        original_action = bpy.data.actions[action_name]
        _assert_cache(cache_info(bpy.context), playing=False)

        # Switching actions should never redirect deletion to the source animation.
        arm.animation_data.action = original_action
        assert bpy.ops.rbs.delete_frames_bake() == {"CANCELLED"}
        assert _keys(arm) == original[2]
        arm.animation_data.action = bpy.data.actions[written_name]
        arm.animation_data.action.name = "Renamed simulation"
        assert bpy.ops.rbs.delete_frames_bake() == {"FINISHED"}
        assert arm.animation_data.action == original_action
        assert _keys(arm) == original[2]
        _assert_cache(cache_info(bpy.context))
        assert bpy.ops.rbs.delete_bake() == {"FINISHED"}
        assert cache_info(bpy.context) is None
        assert gpu_cache_info(bpy.context) is None
        assert_scene_time()
        assert arm.animation_data.action == original_action
        assert not original_action.use_fake_user
        assert _keys(arm) == original[2]
        _assert_temporary_pose_state(arm, original_pose)
        euler_bone, axis_bone = (arm.pose.bones[name] for name in DYNAMIC)
        assert euler_bone.rotation_mode == "XYZ"
        assert axis_bone.rotation_mode == "AXIS_ANGLE"
        np.testing.assert_allclose(
            (euler_bone.rotation_euler.y, axis_bone.rotation_axis_angle[0]),
            (0.25, 0.42), atol=POSE_TOLERANCE, rtol=0,
        )


def _test_cancelled_jobs(cache_info, gpu_solver, frames):
    scene, settings, arm, _ = _build_chain()
    for name in CHAIN:
        bone = arm.pose.bones[name]
        bone.rotation_mode = "XYZ"
        for frame, x in ((-1, -0.2), (START, 0.3), (10, 0.5), (END + 1, -0.71)):
            bone.rotation_euler.x = x
            bone.keyframe_insert("rotation_euler", index=0, frame=frame)
    scene.frame_set(6, subframe=0.25)
    original = _animation_snapshot(arm)
    settings.solver_backend = "XPBD_GPU"
    with patch.object(gpu_solver, "_compute_driver_bone_poses", side_effect=ValueError("test abort")):
        assert bpy.ops.rbs.bake_cache() == {"CANCELLED"}
    assert cache_info(bpy.context) is None
    assert _animation_snapshot(arm) == original
    assert (scene.frame_current, scene.frame_subframe) == (6, 0.25)
    assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
    settings.solver_backend = "BULLET_CPU"
    preview = _pose(scene, arm, 9)
    # Run two UI timer ticks in background Blender. Only the scheduler is mocked.
    for new_action in (False, True):
        settings.frames_bake_new_action = new_action
        proxy = SimpleNamespace(**vars(bpy))
        proxy.app = SimpleNamespace(background=False, timers=Mock())
        with patch.object(frames, "bpy", proxy):
            assert bpy.ops.rbs.bake_to_frames() == {"FINISHED"}
            assert settings.frames_bake_running and not cache_info(bpy.context)["playing"]
            for _ in range(2):
                assert frames._frames_bake_timer() is not None
            assert _animation_snapshot(arm) != original
            assert bpy.ops.rbs.stop_frames_bake() == {"FINISHED"}
        assert not settings.frames_bake_running and not frames._FRAMES_JOB
        _assert_cache(cache_info(bpy.context))
        assert _animation_snapshot(arm) == original
        _assert_pose(scene, arm, 9, preview)
    assert bpy.ops.rbs.delete_bake() == {"FINISHED"}


def _test_short_ranges(cache_info, gpu_solver):
    for start, end in ((-8, 4), (7, 7)):
        scene, settings, arm, _ = _build_chain()
        settings.bake_frame_start, settings.bake_frame_end = start, end
        settings.frames_bake_step = 8
        settings.frames_bake_rotation_only = True
        scene.frame_set(start - 2, subframe=0.125)
        parked = scene.frame_current_final
        settings.solver_backend = "XPBD_GPU"
        assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
        assert scene.frame_current_final == parked
        _assert_no_action(arm)
        with patch.object(gpu_solver, "create_xpbd_solver", side_effect=AssertionError("Unexpected re-solve")):
            settings.solver_backend = "BULLET_CPU"
            assert bpy.ops.rbs.bake_to_frames() == {"FINISHED"}
            assert scene.frame_current_final == parked
            keys = _keys(arm)
            assert keys
            for (path, _index), points in keys.items():
                assert "rotation" in path
                assert {p[0][0] for p in points} == set(range(start, end + 1, 8)) | {end}
            assert bpy.ops.rbs.delete_frames_bake() == {"FINISHED"}
            _assert_no_action(arm)
            assert bpy.ops.rbs.delete_bake() == {"FINISHED"}
            assert cache_info(bpy.context) is None and scene.frame_current_final == parked


def _test_shared_shortcut_and_selection(cache_info):
    from test_blender_e2e import _create_chain_armature, _select_pose_bones

    for source, other in (("XPBD_GPU", "BULLET_CPU"), ("BULLET_CPU", "XPBD_GPU")):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        settings = bpy.context.scene.rbs_settings
        arm, (left, right) = _create_chain_armature(
            "TwoChains", [("Left", 3, -0.2, 0.15), ("Right", 3, 0.2, 0.15)]
        )
        _select_pose_bones(arm, [left[0], right[0]], left[0])
        assert bpy.ops.rbs.build_chain() == {"FINISHED"}
        settings.solver_backend = source
        settings.bake_frame_start, settings.bake_frame_end = 1, 8
        settings.frames_bake_step = 3
        assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
        _assert_no_action(arm)
        settings.solver_backend = other
        settings.frames_bake_scope = "SELECTED_CHAINS"
        _select_pose_bones(arm, [right[1]], right[1])
        assert bpy.ops.rbs.bake_cache_and_frames() == {"FINISHED"}
        assert cache_info(bpy.context)["backend"] == source
        keys = _keys(arm)
        assert keys and all("Right_" in path for path, _ in keys)
        assert any("Right_2" in path for path, _ in keys)
        for points in keys.values():
            assert tuple(p[0][0] for p in points) == (1, 4, 7, 8)
        assert bpy.ops.rbs.delete_frames_bake() == {"FINISHED"}
        assert bpy.ops.rbs.delete_bake() == {"FINISHED"}
        _assert_no_action(arm)

        # Only the explicitly requested shortcut starts both steps.
        settings.solver_backend = source
        settings.frames_bake_scope = "ACTIVE_ARMATURE"
        assert bpy.ops.rbs.bake_cache_and_frames() == {"FINISHED"}
        assert cache_info(bpy.context)["backend"] == source
        paths = {path for path, _ in _keys(arm)}
        assert any("Left_2" in p for p in paths) and any("Right_2" in p for p in paths)
        assert bpy.ops.rbs.delete_bake() == {"FINISHED"}
        assert len(bpy.data.actions) == 1
        assert bpy.ops.rbs.delete_frames_bake() == {"FINISHED"}
        settings.solver_backend = "BULLET_CPU"


def main():
    addon = bridge._load_addon()
    from RigidBodySimulation.modules import bake, frames, gpu_solver

    try:
        _test_animated_cache(bake.bake_cache_info, gpu_solver.gpu_bake_cache_info)
        _test_unanimated_round_trip(bake.bake_cache_info, gpu_solver.gpu_bake_cache_info)
        _test_bullet_shared_cache(bake.bake_cache_info, gpu_solver)
        _test_new_action_round_trip(bake.bake_cache_info, gpu_solver.gpu_bake_cache_info)
        _test_cancelled_jobs(bake.bake_cache_info, gpu_solver, frames)
        _test_short_ranges(bake.bake_cache_info, gpu_solver)
        _test_shared_shortcut_and_selection(bake.bake_cache_info)
    finally:
        addon.unregister()
    print("GPU_BAKE_CACHE_E2E_OK", bpy.app.version_string)


if __name__ == "__main__":
    main()
