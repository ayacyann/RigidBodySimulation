"""Regression tests for sequential, independent shot caches and writes in Blender 5.2."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_chain_recovery_e2e import OTHER, _rig, _driver_list  # noqa: E402
from test_gpu_bake_cache_e2e import _keys, CHAIN, bridge  # noqa: E402
from test_bake_panel_e2e import Layout  # noqa: E402
from types import SimpleNamespace  # noqa: E402


def _interval(arm, start, end):
    result = {}
    for key, points in _keys(arm).items():
        rows = tuple(p for p in points if start <= p[0][0] <= end)
        if rows:
            result[key] = rows
    return result


def _head(arm):
    return {key: points for key, points in _keys(arm).items() if '["Head"]' in key[0]}


def _buttons():
    from RigidBodySimulation.modules import panel

    layout = Layout()
    panel.AYARBS_PT_bake.draw(SimpleNamespace(layout=layout), bpy.context)
    return {name: available for kind, name, _, _, available in layout.widgets if kind == "operator"}


def _inputs(arm):
    # Two hard cuts. The earlier shot should never supply the warm-up pose.
    head = arm.pose.bones["Head"]
    for f, x in ((0, 0.0), (8, 0.34), (9, -2.4), (16, -2.1), (17, 1.3), (25, 1.8), (40, 0.0)):
        head.location.x = x
        head.keyframe_insert("location", frame=f)
        head.rotation_quaternion.z = x * 0.1
        head.keyframe_insert("rotation_quaternion", frame=f)
    for n in CHAIN:
        bone = arm.pose.bones[n]
        for frame in (9, 11, 16):
            bone.rotation_quaternion.x = 0.02 * frame
            bone.keyframe_insert("rotation_quaternion", frame=frame)
    bpy.context.scene.frame_set(0)


def _test_backend(backend, new_action):
    from RigidBodySimulation.modules import bake, core, frames, gpu_solver, segments

    scene, arm, st = _rig()
    from test_segment_detection_e2e import camera_cuts
    scene.frame_end = 25
    camera_cuts(scene, (1, 9, 17))
    scene["RBS分段烘焙"] = "[[1,8],[9,16],[17,25]]"
    _inputs(arm)
    st.frames_bake_new_action = new_action
    st.frames_bake_rotation_only = True
    st.bake_preroll_frames = 4
    st.solver_backend = backend
    initial = _keys(arm)
    head = _head(arm)
    source_name = arm.animation_data.action.name
    assert segments.requested(st) == (0, 8)
    assert bpy.ops.rbs.bake_cache_and_frames() == {"FINISHED"}
    assert segments.written_ranges(scene, arm) == ((0, 8),)
    assert segments.navigation(scene, arm) == ((0, 8), (9, 16), (17, 25))
    assert _head(arm) == head
    assert not _buttons()["rbs.bake_cache_and_frames"]
    first = _interval(arm, 0, 8)
    written = arm.animation_data.action
    assert (written.name != source_name) == new_action
    old_rows = core._read_scene_json_list(scene, segments.BONES)
    assert len(old_rows) == 3
    first_mutes = core._read_scene_json_list(scene, segments.MUTED)
    st.bake_frame_start, st.bake_frame_end = 8, 16
    for op in ("bake_cache", "bake_to_frames", "bake_cache_and_frames", "delete_rigid_chain_frames", "delete_frames_bake"):
        assert getattr(bpy.ops.rbs, op)() == {"CANCELLED"}, op
    assert bake.has_bake(scene)
    assert _interval(arm, 0, 8) == first
    assert not _buttons()["rbs.bake_cache"]
    st.bake_frame_start = 9
    assert _buttons()["rbs.bake_cache"] and _buttons()["rbs.bake_cache_and_frames"]
    assert not _buttons()["rbs.delete_frames_bake"]
    # The old, committed cache can be replaced but a different action cannot.
    ad = arm.animation_data
    ad.action = written.copy()
    wrong = ad.action
    assert bpy.ops.rbs.bake_cache() == {"CANCELLED"}
    assert bake.has_bake(scene) and ad.action == wrong
    ad.action = written
    bpy.data.actions.remove(wrong)
    scene.frame_set(9)
    before_second = _keys(arm)
    assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
    info = bake.bake_cache_info(bpy.context)
    assert info["playing"] and (info["frame_start"], info["frame_end"]) == (9, 16)
    assert _buttons()["rbs.bake_to_frames"]
    assert _keys(arm) == before_second
    scene.frame_set(4)
    assert all(c.mute for c in _driver_list(arm))
    scene.frame_set(9)
    if backend == "BULLET_CPU":
        assert scene.rigidbody_world.point_cache.frame_start == 5
        assert not any(c.mute for c in _driver_list(arm))
    # Simulate an interrupted write immediately after the first bone.
    real_step = frames._write_frames_step

    def interrupt(state):
        if state["write_index"] > 0:
            raise RuntimeError("test interrupted write")
        return real_step(state)

    with patch.object(frames, "_write_frames_step", side_effect=interrupt):
        try:
            assert bpy.ops.rbs.bake_to_frames() == {"CANCELLED"}
        except RuntimeError as exc:
            assert "test interrupted write" in str(exc), exc
    assert arm.animation_data.action == written
    assert not st.frames_bake_running and bake.bake_cache_info(bpy.context)["playing"]
    assert core._read_scene_json_list(scene, segments.BONES) == old_rows
    assert core._read_scene_json_list(scene, segments.MUTED) == first_mutes
    assert _keys(arm) == before_second
    assert bpy.ops.rbs.bake_to_frames() == {"FINISHED"}
    assert arm.animation_data.action == written
    assert segments.written_ranges(scene, arm) == ((0, 8), (9, 16))
    assert _interval(arm, 0, 8) == first and _head(arm) == head
    second = _interval(arm, 9, 16)
    assert first and second
    assert all(c.mute for c in _driver_list(arm))
    assert bpy.ops.rbs.bake_segment(direction="NEXT") == {"FINISHED"}
    assert not bake.has_bake(scene) and segments.requested(st) == (17, 25)
    assert scene.frame_current == 17
    with TemporaryDirectory(prefix="rbs-segments-") as directory:
        # Save while the next, unwritten range is selected.
        file = str(Path(directory) / "shots.blend")
        name, action_name = arm.name, written.name
        assert bpy.ops.wm.save_as_mainfile(filepath=file) == {"FINISHED"}
        assert bpy.ops.wm.open_mainfile(filepath=file) == {"FINISHED"}
        scene = bpy.context.scene
        arm, st = bpy.data.objects[name], scene.rbs_settings
        assert arm.animation_data.action.name == action_name
        assert segments.requested(st) == (17, 25)
        assert segments.written_ranges(scene, arm) == ((0, 8), (9, 16))
        assert _interval(arm, 0, 8) == first and _interval(arm, 9, 16) == second
        assert bpy.ops.rbs.bake_cache_and_frames() == {"FINISHED"}
        assert segments.written_ranges(scene, arm) == ((0, 8), (9, 16), (17, 25))
        third = _interval(arm, 17, 25)
        assert bpy.ops.rbs.bake_segment(direction="PREVIOUS") == {"FINISHED"}
        assert segments.requested(st) == (9, 16)
        assert bpy.ops.rbs.delete_rigid_chain_frames() == {"FINISHED"}
        assert segments.written_ranges(scene, arm) == ((0, 8), (17, 25))
        assert _head(arm) == head
        assert _interval(arm, 0, 8) == first and _interval(arm, 17, 25) == third
        if backend == "XPBD_GPU":
            assert st.gpu_preview_active
            assert bpy.ops.rbs.gpu_reset_state() == {"FINISHED"}
        else:
            assert not any(c.mute for c in _driver_list(arm))
            assert bpy.ops.rbs.reset_body_positions() == {"FINISHED"}
        scene.frame_set(4)
        assert all(c.mute for c in _driver_list(arm))
        for n in CHAIN:
            path = arm.pose.bones[n].path_from_id("rotation_quaternion")
            expected = [next(p[0][1] for p in first[path, i] if p[0][0] == 4) for i in range(4)]
            np.testing.assert_allclose(arm.pose.bones[n].rotation_quaternion, expected, atol=1e-5)
        scene.frame_set(9)
        assert bpy.ops.rbs.bake_cache_and_frames() == {"FINISHED"}
        assert _interval(arm, 0, 8) == first and _interval(arm, 17, 25) == third
        assert bpy.ops.rbs.delete_frames_bake() == {"FINISHED"}
        assert segments.written_ranges(scene, arm) == ((0, 8), (17, 25))
        assert bake.has_bake(scene)
        assert bpy.ops.rbs.delete_bake() == {"FINISHED"}
        gpu_solver.stop_gpu_preview()
        for pair in ((0, 8), (17, 25)):
            st.bake_frame_start, st.bake_frame_end = pair
            scene.frame_set(pair[0])
            assert bpy.ops.rbs.delete_rigid_chain_frames() == {"FINISHED"}
            gpu_solver.stop_gpu_preview()
        assert not segments.written_ranges(scene, arm)
        assert segments.BULLET_OUTPUT not in st
        assert not core._read_scene_json_list(scene, segments.MUTED)
        assert not any(c.mute for c in _driver_list(arm))
        assert arm.animation_data.action.name == source_name
        assert _head(arm) == head
        if new_action:
            assert _keys(arm) == initial
    print("SEGMENTS_ROUNDTRIP_OK", backend, new_action, flush=True)


def _cross_backend_and_reopen(second):
    from RigidBodySimulation.modules import bake, gpu_solver, segments

    scene, arm, st = _rig()
    _inputs(arm)
    st.solver_backend = "XPBD_GPU" if second == "BULLET_CPU" else "BULLET_CPU"
    st.frames_bake_step = 3
    st.bake_preroll_frames = 3
    scene.frame_set(0)
    assert bpy.ops.rbs.bake_cache_and_frames() == {"FINISHED"}
    first = _interval(arm, 0, 8)
    head = _head(arm)
    assert bpy.ops.rbs.bake_segment(direction="NEXT") == {"FINISHED"}
    assert segments.requested(st) == (9, 17)
    st.bake_frame_end = 16
    st.solver_backend = second
    assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
    scene.frame_set(11)
    name = arm.name
    with TemporaryDirectory(prefix="rbs-cache-segment-") as folder:
        path = str(Path(folder) / "preview.blend")
        assert bpy.ops.wm.save_as_mainfile(filepath=path) == {"FINISHED"}
        assert bpy.ops.wm.open_mainfile(filepath=path) == {"FINISHED"}
        scene = bpy.context.scene
        arm, st = bpy.data.objects[name], scene.rbs_settings
        info = bake.bake_cache_info(bpy.context)
        print("SEGMENT_REOPEN_CACHE", second, segments.requested(st), bool(info), flush=True)
        assert segments.requested(st) == (9, 16)
        assert _interval(arm, 0, 8) == first and _head(arm) == head
        if not info:
            # Native Bullet cache files can be absent when saved in memory.
            assert second == "BULLET_CPU"
            assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
            info = bake.bake_cache_info(bpy.context)
        assert info["playing"] and info["frame_start"] == 9 and info["frame_end"] == 16
        assert bpy.ops.rbs.bake_to_frames() == {"FINISHED"}
        assert segments.written_ranges(scene, arm) == ((0, 8), (9, 16))
        assert _interval(arm, 0, 8) == first and _head(arm) == head
        for name in CHAIN:
            key = (arm.pose.bones[name].path_from_id("rotation_quaternion"), 0)
            assert {p[0][0] for p in _interval(arm, 9, 16)[key]} == {9, 12, 15, 16}
        assert bpy.ops.rbs.bake_segment(direction="PREVIOUS") == {"FINISHED"}
        keep = _interval(arm, 9, 16)
        assert bpy.ops.rbs.delete_rigid_chain_frames() == {"FINISHED"}
        assert segments.written_ranges(scene, arm) == ((9, 16),)
        gpu_solver.stop_gpu_preview()
        assert _interval(arm, 9, 16) == keep and _head(arm) == head
    print("SEGMENT_MIXED_OK", second, flush=True)


def _input_independence():
    from RigidBodySimulation.modules import segments, frames, gpu_cache, gpu_solver

    scene, arm, st = _rig()
    _inputs(arm)
    st.solver_backend = "XPBD_GPU"
    st.bake_preroll_frames = 5
    assert bpy.ops.rbs.bake_cache_and_frames() == {"FINISHED"}
    st.bake_frame_start, st.bake_frame_end = 9, 16
    scene.frame_set(9)
    n_actions = len(bpy.data.actions)
    assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
    prior = {name: samples.copy() for name, samples in gpu_cache.get_bake(scene, arm).samples.items()}
    assert bpy.ops.rbs.delete_bake() == {"FINISHED"}
    gpu_solver.stop_gpu_preview()
    # Simulate an edit on the previous shot. Neither its tail nor its velocities
    # should be inherited during the next warm-up.
    for _, curve in frames._frames_curve_collections(arm):
        if '["Hair_' in curve.data_path:
            for point in curve.keyframe_points:
                if point.co.x <= 8:
                    point.co.y = 0.5
    edited = _keys(arm)
    assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
    for name, samples in gpu_cache.get_bake(scene, arm).samples.items():
        np.testing.assert_allclose(samples, prior[name], atol=2e-4, rtol=1e-5)
    assert len(bpy.data.actions) == n_actions
    assert _keys(arm) == edited
    assert segments.written_ranges(scene, arm) == ((0, 8),)
    assert bpy.ops.rbs.delete_bake() == {"FINISHED"}
    gpu_solver.stop_gpu_preview()
    print("SEGMENT_INDEPENDENT_WARMUP_OK", flush=True)


def _selected_shots(backend):
    """Hair and ribbon shots can have independent targets in one Action."""
    from RigidBodySimulation.modules import frames, gpu_solver, segments

    scene, arm, st = _rig(two=True)
    _inputs(arm)
    st.solver_backend = backend
    st.frames_bake_scope = "SELECTED_CHAINS"
    st.bake_preroll_frames = 3
    initial = _keys(arm)
    head = _head(arm)
    bridge._select_pose_bones(arm, [CHAIN[1]])
    assert bpy.ops.rbs.bake_cache_and_frames() == {"FINISHED"}
    assert set(frames._window_records(scene, arm, (0, 8))) == set(CHAIN)
    assert bpy.ops.rbs.bake_segment(direction="NEXT") == {"FINISHED"}
    st.bake_frame_end = 16
    first = _keys(arm)
    assert all(not any(n in k[0] for n in OTHER) for k in first)
    bridge._select_pose_bones(arm, [OTHER[-1]])
    assert bpy.ops.rbs.bake_cache_and_frames() == {"FINISHED"}
    assert segments.written_ranges(scene, arm) == ((0, 8), (9, 16))
    assert set(frames._window_records(scene, arm, (9, 16))) == set(OTHER)
    combined = _keys(arm)
    assert len(combined) > len(first) and _head(arm) == head
    assert all(combined[k] == v for k, v in first.items())
    bridge._select_pose_bones(arm, [CHAIN[0]])
    assert bpy.ops.rbs.delete_rigid_chain_frames() == {"FINISHED"}
    gpu_solver.stop_gpu_preview()
    assert _keys(arm) == first and segments.written_ranges(scene, arm) == ((0, 8),)
    assert bpy.ops.rbs.bake_segment(direction="PREVIOUS") == {"FINISHED"}
    assert bpy.ops.rbs.delete_rigid_chain_frames() == {"FINISHED"}
    gpu_solver.stop_gpu_preview()
    assert _keys(arm) == initial
    print("SEGMENT_SELECTED_TARGETS_OK", backend, flush=True)


def _unkeyed_tail(backend):
    """An appended segment must not change how an otherwise empty later shot looks."""
    from RigidBodySimulation.modules import frames, segments

    scene, arm, st = _rig()
    _inputs(arm)
    st.solver_backend = backend
    st.bake_preroll_frames = 2
    assert bpy.ops.rbs.bake_cache_and_frames() == {"FINISHED"}
    assert bpy.ops.rbs.bake_segment(direction="NEXT") == {"FINISHED"}
    st.bake_frame_end = 16
    assert bpy.ops.rbs.bake_cache_and_frames() == {"FINISHED"}
    assert bpy.ops.rbs.bake_segment(direction="NEXT") == {"FINISHED"}
    st.bake_frame_end = 25

    def read(frame):
        scene.frame_set(frame)
        ev = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
        return np.array([tuple(ev.pose.bones[n].rotation_quaternion) for n in CHAIN])

    # Set a known non-identity end pose so the check works for a stationary solver too.
    for n in CHAIN:
        pb = arm.pose.bones[n]
        pb.rotation_quaternion = (0.8, 0.0, 0.6, 0.0)
        pb.keyframe_insert("rotation_quaternion", frame=16)
    held = read(32)
    assert bpy.ops.rbs.bake_cache_and_frames() == {"FINISHED"}
    assert len(segments._empty_tails(scene.get(segments.BONES))[arm.name]) == len(CHAIN)
    assert not _interval(arm, 26, 39)
    assert np.max(np.abs(read(25) - held)) > 0.1
    np.testing.assert_allclose(read(32), held, atol=1e-5)
    assert bpy.ops.rbs.delete_bake() == {"FINISHED"}
    np.testing.assert_allclose(read(32), held, atol=1e-5)
    old = _keys(arm)
    with TemporaryDirectory(prefix="rbs-segment-tail-") as directory:
        name, file = arm.name, str(Path(directory) / "empty.blend")
        assert bpy.ops.wm.save_as_mainfile(filepath=file) == {"FINISHED"}
        assert bpy.ops.wm.open_mainfile(filepath=file) == {"FINISHED"}
        scene, arm = bpy.context.scene, bpy.data.objects[name]
        st = scene.rbs_settings
        read(21)
        np.testing.assert_allclose(read(32), held, atol=1e-5)
        assert old == _keys(arm)
        st.bake_frame_start, st.bake_frame_end = 26, 31
        assert bpy.ops.rbs.bake_cache_and_frames() == {"FINISHED"}
        np.testing.assert_allclose(read(32), held, atol=1e-5)
        assert bpy.ops.rbs.delete_frames_bake() == {"FINISHED"}
        assert bpy.ops.rbs.delete_bake() == {"FINISHED"}
        np.testing.assert_allclose(read(32), held, atol=1e-5)
        pb = arm.pose.bones[CHAIN[-1]]
        pb.rotation_quaternion = (0.6, 0.8, 0.0, 0.0)
        pb.keyframe_insert("rotation_quaternion", frame=33)
        read(19)
        np.testing.assert_allclose(read(33)[-1], (0.6, 0.8, 0.0, 0.0), atol=1e-5)
        assert not any(fc.modifiers for _, fc in frames._frames_curve_collections(arm))
    print("SEGMENT_UNKEYED_FUTURE_OK", backend, flush=True)


def main():
    addon = bridge._load_addon()
    try:
        for backend in ("XPBD_GPU", "BULLET_CPU"):
            for new_action in (False, True):
                _test_backend(backend, new_action)
            _cross_backend_and_reopen(backend)
            _unkeyed_tail(backend)
            _selected_shots(backend)
        _input_independence()
        print("SEGMENTS_E2E_OK", bpy.app.version_string, flush=True)
    finally:
        addon.unregister()


if __name__ == "__main__":
    main()
