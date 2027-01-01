"""Run in Blender 5.2 background mode with factory startup."""

import sys
from pathlib import Path
from unittest.mock import patch

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_gpu_bake_cache_e2e as fixtures


def main():
    assert bpy.app.version[:2] == (5, 2)
    addon = fixtures.bridge._load_addon()
    from RigidBodySimulation.modules import bake, gpu_solver

    try:
        scene, settings, arm, _ = fixtures._build_chain()
        settings.solver_backend = "XPBD_GPU"
        settings.bake_preroll_frames = 2
        scene.frame_set(8, subframe=0.25)
        signature = bake.bake_estimate_signature(bpy.context)
        live = gpu_solver.start_xpbd_preview(bpy.context, armature=arm)
        assert live is not None and live.solver.backend_name == "XPBD_GPU"
        world_enabled = scene.rigidbody_world.enabled
        pose = fixtures._temporary_pose_state(arm)

        create = gpu_solver.create_xpbd_solver
        backends = []

        def record_solver(*args, **kwargs):
            solver = create(*args, **kwargs)
            backends.append(solver.backend_name)
            return solver

        with (patch.object(gpu_solver, "create_xpbd_solver", side_effect=record_solver),
              patch.object(bake, "_bake_rigidbody_cache", side_effect=AssertionError("Bullet probe"))):
            assert bpy.ops.rbs.estimate_bake() == {"FINISHED"}
        assert backends == ["XPBD_GPU"], backends
        assert settings.bake_frame_seconds > 0
        assert settings.bake_estimate_signature == signature
        assert (scene.frame_current, scene.frame_subframe) == (8, 0.25)
        assert gpu_solver._ACTIVE_SESSION is live
        assert scene.rigidbody_world.enabled == world_enabled
        fixtures._assert_temporary_pose_state(arm, pose)
        fixtures._assert_no_action(arm)
        assert not bake.has_bake(scene)
        settings.bake_preroll_frames += 1
        assert bake.bake_estimate_signature(bpy.context) != signature
        settings.bake_preroll_frames -= 1

        with patch.object(gpu_solver, "_compute_driver_bone_poses", side_effect=RuntimeError("probe abort")):
            try:
                result = bpy.ops.rbs.estimate_bake()
            except RuntimeError as exc:
                assert "probe abort" in str(exc)
            else:
                assert result == {"CANCELLED"}
        assert gpu_solver._ACTIVE_SESSION is live
        assert (scene.frame_current, scene.frame_subframe) == (8, 0.25)
        assert scene.rigidbody_world.enabled == world_enabled
        assert not bake.has_bake(scene)
        fixtures._assert_temporary_pose_state(arm, pose)

        assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
        fixtures._assert_cache(bake.bake_cache_info(bpy.context))
        assert not bpy.ops.rbs.estimate_bake.poll()
        settings.solver_backend = "BULLET_CPU"
        assert not bpy.ops.rbs.estimate_bake.poll()
        assert bpy.ops.rbs.delete_bake() == {"FINISHED"}
        assert bake.bake_estimate_signature(bpy.context) != signature
        assert bpy.ops.rbs.estimate_bake() == {"FINISHED"}
        assert settings.bake_frame_seconds > 0
        assert (scene.frame_current, scene.frame_subframe) == (8, 0.25)
        pc = scene.rigidbody_world.point_cache
        assert (pc.frame_start, pc.frame_end) == (fixtures.START, fixtures.END)
        assert settings.bake_estimate_signature == bake.bake_estimate_signature(bpy.context)
        assert not bake.has_bake(scene)
        fixtures._assert_no_action(arm)
        assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
        assert not bpy.ops.rbs.estimate_bake.poll()
        settings.solver_backend = "XPBD_GPU"
        assert not bpy.ops.rbs.estimate_bake.poll()
        assert bake.bake_cache_info(bpy.context)["backend"] == "BULLET_CPU"
    finally:
        addon.unregister()
    print("BAKE_ESTIMATE_E2E_OK", bpy.app.version_string)


if __name__ == "__main__":
    main()
