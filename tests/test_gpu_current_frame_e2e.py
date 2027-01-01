"""Run with blender -b --factory-startup --python-exit-code 1 -P tests/test_gpu_current_frame_e2e.py."""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_unity_bridge_e2e as bridge  # noqa: E402


def _animate(arm):
    scene = bpy.context.scene
    parent = bpy.data.objects.new("AnimatedParent", None)
    scene.collection.objects.link(parent)
    arm.parent = parent
    head = arm.pose.bones["Head"]
    tip = arm.pose.bones["Hair_03"]
    for frame, x, angle in ((1, 0, 0), (25, 4, 0), (26, 4, 0), (45, -2, 0.32)):
        parent.location = (0, x / 3, 0)
        parent.keyframe_insert("location", frame=frame)
        arm.location = (x, x / 2, -x / 2)
        arm.rotation_euler = (x / 10, 0, x / 5)
        arm.keyframe_insert("location", frame=frame)
        arm.keyframe_insert("rotation_euler", frame=frame)
        head.location = (0, x / 20, 0)
        head.rotation_quaternion = Quaternion((0, 0, 1), x / 9)
        head.keyframe_insert("location", frame=frame)
        head.keyframe_insert("rotation_quaternion", frame=frame)
        tip.rotation_quaternion = Quaternion((1, 0, 0), angle)
        tip.keyframe_insert("rotation_quaternion", frame=frame)
    scene.frame_set(2)  # Allow Bullet's one-shot creation flags to expire.


def _check(session, arm, frame, initial=True):
    assert session and session.last_frame == bpy.context.scene.frame_current == frame
    ev = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
    pos, rot = session.solver.read_poses()
    errors = []
    for i, name in enumerate(("Hair_01", "Hair_02", "Hair_03")):
        pb = ev.pose.bones[name]
        expected = ev.matrix_world @ (pb.tail if i == 0 else (pb.head + pb.tail) * 0.5)
        errors.append((Vector(pos[i]) - expected).length)
        q = (ev.matrix_world @ pb.matrix).to_quaternion()
        assert abs(np.dot(rot[i], (q.x, q.y, q.z, q.w))) > 0.99999, name
    head = ev.pose.bones["Head"]
    expected = ev.matrix_world @ head.matrix @ Vector((0.03, head.length / 2, 0))
    errors.append((Vector(session.cols[0, :3]) - expected).length)
    assert max(errors) < 2e-5, (frame, errors)
    if initial:
        state = session.solver.read_state().reshape((-1, 6, 4))
        np.testing.assert_array_equal(state[:, 0, :3], state[:, 2, :3])
        np.testing.assert_array_equal(state[:, 1], state[:, 3])
        assert not np.any(state[:, 4:6, :3])
        np.testing.assert_array_equal(session.cols[0, :3], session.cols[2, :3])
        np.testing.assert_array_equal(session.cols[1], session.cols[3])
    print(f"frame={frame} initial={initial} max_position_error={max(errors):.8g}")
    return pos.copy()


def _check_detached_proxies(gs, arm, scene):
    settings = scene.rbs_settings
    scene.frame_set(1)
    bridge._select_pose_bones(arm, ["Hair_03"])
    assert bpy.ops.rbs.add_colliders() == {"FINISHED"}
    bridge._select_pose_bones(arm, ["Head", "Hair_02"])
    settings.distance_limit_match_mode = "SELECTED_PAIR"
    assert bpy.ops.rbs.add_distance_limit() == {"FINISHED"}
    scene.frame_set(25)
    settings.solver_backend = "XPBD_GPU"
    session = gs._ACTIVE_SESSION
    ev = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
    pos, _ = session.solver.read_poses()
    i = next(i for i, b in enumerate(session.payload["bodies"])
             if bpy.data.objects[b["name"]].get("rbs_kind") == "DISTANCE_ANCHOR")
    head = ev.pose.bones["Head"]
    np.testing.assert_allclose(pos[i], ev.matrix_world @ ((head.head + head.tail) / 2), atol=2e-5)
    j = next(i for i, c in enumerate(session.payload["colliders"]) if c["followMode"] == "STATIC_SIMULATED_BONE")
    assert all(entry[0] != j for entry in session.cache["col_entries"])
    tip = ev.pose.bones["Hair_03"]
    np.testing.assert_allclose(session.cols[6 * j, :3], ev.matrix_world @ ((tip.head + tip.tail) / 2), atol=2e-5)


def main():
    bridge._load_addon()
    from RigidBodySimulation.modules import gpu_cache, gpu_solver as gs

    arm, _ = bridge._build_test_rig()
    scene = bpy.context.scene
    scene.gravity = (0, 0, 0)
    settings = scene.rbs_settings
    settings.chain_radius = 0.015
    bridge._select_pose_bones(arm, ["Hair_01", "Hair_02", "Hair_03"])
    assert bpy.ops.rbs.build_chain() == {"FINISHED"}
    bridge._select_pose_bones(arm, ["Head"])
    settings.collider_shape = "CAPSULE"
    settings.collider_radius = 0.025
    assert bpy.ops.rbs.add_colliders() == {"FINISHED"}
    collider = next(obj for obj in scene.objects if obj.get("rbs_kind") == "COLLIDER")
    collider.location.x += 0.03  # Preserve manual bone-local edits.
    _animate(arm)
    try:
        scene.frame_set(25)
        settings.solver_backend = "XPBD_GPU"
        session = gs._ACTIVE_SESSION
        start = _check(session, arm, 25)
        if gs._ensure_gpu_context():
            assert isinstance(session.solver, gs.BlenderGpuXpbdSolver)
        assert gs.hot_reload_active_gpu_params(bpy.context, arm) is session
        scene.frame_set(26)
        after = _check(session, arm, 26, initial=False)
        np.testing.assert_allclose(after, start, atol=2e-5, rtol=0)
        scene.frame_set(45)
        assert bpy.ops.rbs.gpu_reset_state() == {"FINISHED"}
        _check(session, arm, 45)
        settings.solver_backend = "BULLET_CPU"
        scene.frame_set(14)
        settings.solver_backend = "XPBD_GPU"
        _check(gs._ACTIVE_SESSION, arm, 14)
        # Bake starts at a different transform from the parked timeline.
        settings.bake_frame_start = 25
        settings.bake_frame_end = 26
        settings.bake_preroll_frames = 0
        settings.frames_bake_step = 1
        settings.frames_bake_new_action = True
        original_action = arm.animation_data.action
        path = arm.pose.bones["Hair_02"].path_from_id() + ".rotation_quaternion"
        assert gs._get_action_fcurves(original_action, arm).find(path) is None
        assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
        info = gs.gpu_bake_cache_info(bpy.context)
        assert (info["frame_start"], info["frame_end"]) == (25, 26)
        assert isinstance(info["bones"], tuple)
        assert {"Hair_02", "Hair_03"} <= set(info["bones"]) <= {"Hair_01", "Hair_02", "Hair_03"}, info
        assert scene.frame_current == 14
        assert arm.animation_data.action == original_action
        assert gs._get_action_fcurves(original_action, arm).find(path) is None
        assert gpu_cache.is_playing(scene)
        scene.frame_set(25)
        preview = {name: arm.pose.bones[name].rotation_quaternion.copy() for name in info["bones"]}
        assert bpy.ops.rbs.bake_to_frames() == {"FINISHED"}
        assert not gpu_cache.is_playing(scene)
        assert arm.animation_data.action != original_action
        curves = gs._get_action_fcurves(arm.animation_data.action, arm)
        for channel in range(4):
            assert tuple(key.co.x for key in curves.find(path, index=channel).keyframe_points) == (25, 26)
        scene.frame_set(25)
        for name in ("Hair_01", "Hair_02", "Hair_03"):
            assert abs(arm.pose.bones[name].rotation_quaternion.w) > 0.99999, name
        for name, rotation in preview.items():
            np.testing.assert_allclose(arm.pose.bones[name].rotation_quaternion, rotation, atol=2e-5, rtol=0)
        assert bpy.ops.rbs.delete_frames_bake() == {"FINISHED"}
        assert arm.animation_data.action == original_action
        assert gpu_cache.is_playing(scene)
        assert bpy.ops.rbs.delete_bake() == {"FINISHED"}
        assert gs.gpu_bake_cache_info(bpy.context) is None
        settings.solver_backend = "BULLET_CPU"
        _check_detached_proxies(gs, arm, scene)
        print("GPU_CURRENT_FRAME_OK", bpy.app.version_string, gs._ACTIVE_SESSION.solver.backend_name)
    finally:
        settings.solver_backend = "BULLET_CPU"


if __name__ == "__main__":
    main()
