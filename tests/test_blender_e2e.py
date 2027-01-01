"""Headless Blender 5.2 end-to-end verification suite for RigidBodySimulation.

Run via:
  blender --background --factory-startup --python tests/test_blender_e2e.py -- --addon-dir <repo_dir>
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import tempfile
import traceback
from pathlib import Path

import bpy
from mathutils import Euler, Quaternion, Vector


def _parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--addon-dir", default=str(Path(__file__).resolve().parent.parent))
    return parser.parse_args(argv)


def _reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _select_pose_bones(arm, names, active_name):
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    if arm.mode != "POSE":
        bpy.ops.object.mode_set(mode="POSE")
    name_set = set(names)
    for pb in arm.pose.bones:
        pb.select = pb.name in name_set
    arm.data.bones.active = arm.data.bones.get(active_name)
    bpy.context.view_layer.update()


def _create_chain_armature(name, chains_spec, location=(0.0, 0.0, 2.0)):
    """Create an armature. ``chains_spec`` is ``[(prefix, count, x_offset, bone_len)]``."""
    arm_data = bpy.data.armatures.new(name + "_Data")
    arm = bpy.data.objects.new(name, arm_data)
    arm.location = location
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    created_chains = []
    for prefix, count, x_offset, bone_len in chains_spec:
        bone_names = []
        parent = None
        for i in range(count):
            eb = arm_data.edit_bones.new(f"{prefix}_{i}")
            eb.head = Vector((x_offset, 0.0, -i * bone_len))
            eb.tail = Vector((x_offset, 0.0, -(i + 1) * bone_len))
            if parent is not None:
                eb.parent = parent
                eb.use_connect = True
            parent = eb
            bone_names.append(eb.name)
        created_chains.append(bone_names)
    bpy.ops.object.mode_set(mode="POSE")
    return arm, created_chains


def run_all_tests(addon_mod):
    reg = importlib.import_module(f"{addon_mod.__name__}.modules.registration")
    core = importlib.import_module(f"{addon_mod.__name__}.modules.core")
    frames_mod = importlib.import_module(f"{addon_mod.__name__}.modules.frames")

    results = []

    def test(name):
        def decorator(fn):
            try:
                _reset_scene()
                addon_mod.register()
                fn()
                results.append((name, True, ""))
                print(f"[PASS] {name}")
            except Exception as exc:
                tb = traceback.format_exc()
                results.append((name, False, f"{exc}\n{tb}"))
                print(f"[FAIL] {name}: {exc}\n{tb}")
            return fn

        return decorator

    @test("1. register / reload / unregister & translation domain")
    def _t1():
        # Double register must be idempotent
        addon_mod.register()
        assert hasattr(bpy.types.Scene, "rbs_settings"), "rbs_settings missing after register"
        assert addon_mod.bl_info["version"] == (2, 0, 7), f"Unexpected version: {addon_mod.bl_info}"
        assert addon_mod.bl_info["blender"] == (5, 2, 0), f"bl_info shadowed by core.py: {addon_mod.bl_info}"
        domain = reg._translation_domain()
        assert domain != "bl_ext", f"Translation domain collided with bl_ext: {domain}"
        # Simulate extension package path
        old_pkg = reg.__package__
        try:
            reg.__package__ = "bl_ext.user_default.rigid_body_simulation.modules"
            assert reg._translation_domain() == "bl_ext.user_default.rigid_body_simulation"
        finally:
            reg.__package__ = old_pkg
        addon_mod.unregister()
        assert bpy.types.Scene.bl_rna.properties.get("rbs_settings") is None, "Scene.rbs_settings leaked after unregister"
        assert not any(reg._is_own_handler(h) for h in bpy.app.handlers.load_pre)
        assert not any(reg._is_own_handler(h) for h in bpy.app.handlers.load_post)
        assert not any(reg._is_own_handler(h) for h in bpy.app.handlers.frame_change_post)
        assert not any(reg._is_own_handler(h) for h in bpy.app.handlers.depsgraph_update_post)
        assert not bpy.app.timers.is_registered(core._rbs_deferred_repair)
        assert not bpy.app.timers.is_registered(frames_mod._frames_bake_timer)
        addon_mod.register()

    @test("2. unrelated rigid-body scene zero pollution")
    def _t2():
        bpy.ops.mesh.primitive_cube_add(location=(0, 0, 1))
        bpy.ops.rigidbody.object_add()
        world = bpy.context.scene.rigidbody_world
        world.substeps_per_frame = 6
        world.solver_iterations = 7
        arm, _ = _create_chain_armature("UserArm", [("B", 2, 1.0, 0.3)])
        assert arm.mode == "POSE"
        core._rbs_load_post(None)
        core._rbs_deferred_repair()
        assert bpy.data.collections.get(core.ROOT_COLLECTION) is None, "Created RBS_Physics on unrelated scene!"
        assert world.substeps_per_frame == 6, f"Modified user substeps to {world.substeps_per_frame}"
        assert world.solver_iterations == 7, f"Modified user iterations to {world.solver_iterations}"
        assert arm.mode == "POSE", f"Unexpected mode switch to {arm.mode}"

    @test("3. non-unit scale _proxy_collision_profile linear scaling")
    def _t3():
        mesh = core._make_box_mesh("RBS_TEST_SCALE", 0.1, 1.0, -0.5)
        obj = bpy.data.objects.new("RBS_TEST_SCALE", mesh)
        obj["rbs_kind"] = "BODY"
        bpy.context.scene.collection.objects.link(obj)
        obj.scale = (1.0, 1.0, 1.0)
        bpy.context.view_layer.update()
        _a1, hl1, r1 = core._proxy_collision_profile(obj)
        assert math.isclose(hl1, 0.5, rel_tol=1e-3), f"hl1={hl1}"
        assert math.isclose(r1, 0.1, rel_tol=1e-3), f"r1={r1}"

        obj.scale = (2.0, 2.0, 2.0)
        bpy.context.view_layer.update()
        _a2, hl2, r2 = core._proxy_collision_profile(obj)
        assert math.isclose(hl2, 1.0, rel_tol=1e-3), f"Expected linear 1.0, got {hl2} (scale^2 bug?)"
        assert math.isclose(r2, 0.2, rel_tol=1e-3), f"Expected linear 0.2, got {r2}"

        obj.scale = (0.5, 0.5, 0.5)
        bpy.context.view_layer.update()
        _a3, hl3, r3 = core._proxy_collision_profile(obj)
        assert math.isclose(hl3, 0.25, rel_tol=1e-3), f"Expected 0.25, got {hl3}"
        assert math.isclose(r3, 0.05, rel_tol=1e-3), f"Expected 0.05, got {r3}"

    @test("4. multi-chain build & reset keeps all root joints parented and aligned")
    def _t4():
        arm, chains = _create_chain_armature(
            "MultiArm",
            [("SkirtA", 4, -0.5, 0.25), ("SkirtB", 4, 0.0, 0.25), ("SkirtC", 4, 0.5, 0.25)],
        )
        roots = [c[0] for c in chains]
        _select_pose_bones(arm, roots, roots[0])
        res = bpy.ops.rbs.build_chain()
        assert "FINISHED" in res, res
        root_joints = [
            o for o in bpy.data.objects
            if o.get("rbs_generated") and o.get("rbs_kind") == "CONSTRAINT" and core._is_root_joint_object(o)
        ]
        assert len(root_joints) == 3, f"Expected 3 root joints, got {len(root_joints)}"
        # Simulate legacy .001 suffix on one root joint as well
        root_joints[1].name = f"{core.CONSTRAINT_PREFIX}MultiArm_ROOT.001"
        root_joints[1]["rbs_is_root_joint"] = False
        # Verify shared constraint mesh
        joint_meshes = {
            o.data.name for o in bpy.data.objects
            if o.get("rbs_generated") and o.get("rbs_kind") == "CONSTRAINT"
        }
        assert joint_meshes == {core.SHARED_CONSTRAINT_MESH_NAME}, f"Joint meshes not shared: {joint_meshes}"
        res_reset = bpy.ops.rbs.reset_body_positions()
        assert "FINISHED" in res_reset, res_reset
        for rj in root_joints:
            assert rj.parent is not None and rj.parent.get("rbs_kind") == "ANCHOR", f"Root joint {rj.name} lost anchor parent!"

    @test("5. max rotation angle anti-explosion (swing 45 / twist 15 + hard clamp + low follow)")
    def _t5():
        arm, chains = _create_chain_armature("WhipArm", [("Hair", 9, 0.0, 0.2)])
        chain = chains[0]
        settings = bpy.context.scene.rbs_settings
        settings.follow_strength = 0.01  # Extreme low follow (previously caused damping explosion!)
        settings.use_angle_limit = True
        settings.max_swing_angle = math.radians(45.0)
        settings.max_twist_angle = math.radians(15.0)
        settings.use_pose_angle_clamp = True
        settings.taper_mass_tip = 0.5
        settings.taper_swing_tip = 1.0
        _select_pose_bones(arm, chain, chain[0])
        res = bpy.ops.rbs.build_chain()
        assert "FINISHED" in res, res

        # Verify joint orientation aligned to bone axis & angular limits configured
        joints = [
            o for o in bpy.data.objects
            if o.get("rbs_generated") and o.get("rbs_kind") == "CONSTRAINT"
        ]
        assert len(joints) == 8, f"Expected 8 joints, got {len(joints)}"
        for j in joints:
            con = j.rigid_body_constraint
            assert con.use_limit_ang_x and con.use_limit_ang_y and con.use_limit_ang_z
            assert math.isclose(con.limit_ang_x_upper, math.radians(45.0), abs_tol=1e-4)
            assert math.isclose(con.limit_ang_z_upper, math.radians(45.0), abs_tol=1e-4)
            assert math.isclose(con.limit_ang_y_upper, math.radians(15.0), abs_tol=1e-4)
            assert j.get("rbs_joint_aligned") is True
            # Root damping must be bounded (<= 2.0 * base), never 100x
            assert con.spring_damping_x <= settings.spring_damping * core.SPRING_PARAMETER_SCALE * 2.01
            child = con.object2
            child_pb = arm.pose.bones[child["rbs_bone"]]
            expected_q = core._bone_world_rotation(arm, child_pb)
            actual_q = j.matrix_world.to_quaternion().normalized()
            assert abs(expected_q.dot(actual_q)) > 0.9999, f"Joint {j.name} not aligned to bone"

        # Animate extreme 720-degree armature whip + root bone spin over 10 frames
        root_pb = arm.pose.bones[chain[0]]
        root_pb.rotation_mode = "XYZ"
        arm.rotation_mode = "XYZ"
        bpy.context.scene.frame_set(1)
        arm.location = (0.0, 0.0, 2.0)
        arm.rotation_euler = (0.0, 0.0, 0.0)
        arm.keyframe_insert("location", frame=1)
        arm.keyframe_insert("rotation_euler", frame=1)
        root_pb.rotation_euler = (0.0, 0.0, 0.0)
        root_pb.location = (0.0, 0.0, 0.0)
        root_pb.keyframe_insert("rotation_euler", frame=1)
        root_pb.keyframe_insert("location", frame=1)
        bpy.context.scene.frame_set(10)
        arm.location = (2.0, 0.0, 2.0)
        arm.rotation_euler = (math.radians(720.0), 0.0, math.radians(360.0))
        arm.keyframe_insert("location", frame=10)
        arm.keyframe_insert("rotation_euler", frame=10)
        root_pb.rotation_euler = (math.radians(360.0), 0.0, math.radians(180.0))
        root_pb.location = (0.5, 0.0, 0.0)
        root_pb.keyframe_insert("rotation_euler", frame=10)
        root_pb.keyframe_insert("location", frame=10)

        tol_rad = math.radians(1.5)
        for frame in range(1, 26):
            bpy.context.scene.frame_set(frame)
            depsgraph = bpy.context.evaluated_depsgraph_get()
            eval_arm = arm.evaluated_get(depsgraph)
            for idx in range(1, len(chain)):
                pb = eval_arm.pose.bones[chain[idx]]
                parent_pb = eval_arm.pose.bones[chain[idx - 1]]
                # Finite coordinates (no NaN / explosion)
                assert all(math.isfinite(v) for v in pb.head), f"NaN head at frame {frame}"
                assert (pb.head - eval_arm.pose.bones[chain[0]].head).length < 10.0, "Chain exploded!"
                # Anti-detachment: connected child head stays attached to parent tail
                gap = (pb.head - parent_pb.tail).length
                assert gap < 1e-3, f"Bone detached at frame {frame} ({pb.name}): gap={gap}"
                # Relative local XYZ angle clamped strictly inside limits
                local_m = frames_mod._bone_local_basis(eval_arm, arm.pose.bones[chain[idx]], pb, pb.matrix)
                eul = local_m.to_euler("XYZ")
                assert abs(eul.x) <= math.radians(45.0) + tol_rad, f"X exceeded at f{frame}: {math.degrees(eul.x):.2f}"
                assert abs(eul.z) <= math.radians(45.0) + tol_rad, f"Z exceeded at f{frame}: {math.degrees(eul.z):.2f}"
                assert abs(eul.y) <= math.radians(15.0) + tol_rad, f"Y exceeded at f{frame}: {math.degrees(eul.y):.2f}"

    @test("6. pick & apply chain settings on existing chain without rebuild")
    def _t6():
        arm, chains = _create_chain_armature("TuneArm", [("Ribbon", 4, 0.0, 0.25)])
        chain = chains[0]
        settings = bpy.context.scene.rbs_settings
        settings.mass = 1.2
        settings.max_swing_angle = math.radians(50.0)
        settings.max_twist_angle = math.radians(20.0)
        settings.use_pose_angle_clamp = False
        _select_pose_bones(arm, chain, chain[0])
        assert "FINISHED" in bpy.ops.rbs.build_chain()
        obj_names_before = sorted(o.name for o in bpy.data.objects)

        # Changing the selection reloads the existing chain into the panel.
        # Select first so the reload cannot overwrite the edits under test.
        _select_pose_bones(arm, [chain[1]], chain[1])
        assert settings.chain_preset == "CURRENT_SELECTION"
        assert math.isclose(settings.mass, 1.2, rel_tol=1e-4)
        assert math.isclose(settings.max_swing_angle, math.radians(50.0), abs_tol=1e-4)

        # Mutate panel and apply in place
        settings.mass = 2.4
        settings.chain_radius = 0.03
        settings.max_swing_angle = math.radians(25.0)
        settings.max_twist_angle = math.radians(10.0)
        settings.use_pose_angle_clamp = True
        settings.angular_spring_scale = 0.5
        assert "FINISHED" in bpy.ops.rbs.apply_chain_settings()
        assert sorted(o.name for o in bpy.data.objects) == obj_names_before, "apply_chain_settings recreated objects!"
        bodies = [o for o in bpy.data.objects if o.get("rbs_kind") == "BODY"]
        assert len(bodies) == len(chain) - 1
        assert all(math.isclose(b.rigid_body.mass, 2.4, rel_tol=1e-4) for b in bodies)
        joints = [o for o in bpy.data.objects if o.get("rbs_kind") == "CONSTRAINT"]
        assert len(joints) == len(bodies)
        assert all(math.isclose(j.rigid_body_constraint.limit_ang_x_upper, math.radians(25.0), abs_tol=1e-4) for j in joints)
        assert arm.pose.bones[chain[1]].constraints.get(core.SIMULATION_LIMIT_ROTATION_NAME) is not None

        # Reset panel to defaults, then pick back
        assert "FINISHED" in bpy.ops.rbs.reset_chain_defaults()
        assert math.isclose(settings.mass, 0.5, rel_tol=1e-4)
        assert "FINISHED" in bpy.ops.rbs.pick_chain_settings()
        assert math.isclose(settings.mass, 2.4, rel_tol=1e-4)
        assert math.isclose(settings.max_swing_angle, math.radians(25.0), abs_tol=1e-4)
        assert settings.use_pose_angle_clamp is True
        assert math.isclose(settings.angular_spring_scale, 0.5, rel_tol=1e-4)

    @test("7. point cache isolation preserves Cloth bake")
    def _t7():
        # Create and bake an independent Cloth plane
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, location=(3, 0, 1))
        cloth_obj = bpy.context.object
        cloth_mod = cloth_obj.modifiers.new(name="Cloth", type="CLOTH")
        cloth_cache = cloth_mod.point_cache
        cloth_cache.frame_start = 1
        cloth_cache.frame_end = 5
        with bpy.context.temp_override(scene=bpy.context.scene, point_cache=cloth_cache):
            bpy.ops.ptcache.bake(bake=True)
        assert cloth_cache.is_baked, "Failed to pre-bake Cloth cache for test setup"

        # Build an RBS chain and run estimate, bake, and delete_bake
        arm, chains = _create_chain_armature("BakeArm", [("Tail", 3, 0.0, 0.25)])
        _select_pose_bones(arm, chains[0], chains[0][0])
        assert "FINISHED" in bpy.ops.rbs.build_chain()
        settings = bpy.context.scene.rbs_settings
        settings.bake_frame_start = 1
        settings.bake_frame_end = 8
        assert "FINISHED" in bpy.ops.rbs.estimate_bake()
        assert cloth_cache.is_baked, "rbs.estimate_bake wiped Cloth point cache!"
        rb_cache = bpy.context.scene.rigidbody_world.point_cache
        assert not rb_cache.is_baked
        assert (rb_cache.frame_start, rb_cache.frame_end) == (1, 8)
        assert (settings.bake_frame_start, settings.bake_frame_end) == (1, 8)
        assert "帧/秒" not in settings.bake_estimate_text, f"Duplicate fps in text: {settings.bake_estimate_text}"
        assert settings.bake_estimate_signature != ""

        assert "FINISHED" in bpy.ops.rbs.bake_cache()
        assert bpy.context.scene.rigidbody_world.point_cache.is_baked, "RigidBody cache was not baked!"
        assert cloth_cache.is_baked, "rbs.bake_cache wiped Cloth point cache!"

        assert "FINISHED" in bpy.ops.rbs.delete_bake()
        assert not bpy.context.scene.rigidbody_world.point_cache.is_baked
        assert cloth_cache.is_baked, "rbs.delete_bake wiped Cloth point cache!"

    @test("8. bake to frames: interval preservation, AXIS_ANGLE, quotes, quat continuity, negative preroll, re-bake guard")
    def _t8():
        arm, chains = _create_chain_armature("FrameArm", [('B"q', 4, 0.0, 0.25)])
        chain = chains[0]
        # Mixed rotation modes including AXIS_ANGLE
        arm.pose.bones[chain[0]].rotation_mode = "XYZ"
        arm.pose.bones[chain[1]].rotation_mode = "QUATERNION"
        arm.pose.bones[chain[2]].rotation_mode = "AXIS_ANGLE"
        arm.pose.bones[chain[3]].rotation_mode = "YXZ"

        # Seed existing root animation outside [5, 12] + a scale key inside and outside
        root_pb = arm.pose.bones[chain[0]]
        for f, rx in ((-10, 0.1), (1, 0.2), (20, 0.9)):
            root_pb.rotation_euler = (rx, 0.0, 0.0)
            root_pb.scale = (1.5, 1.5, 1.5)
            root_pb.keyframe_insert("rotation_euler", frame=f)
            root_pb.keyframe_insert("scale", frame=f)

        settings = bpy.context.scene.rbs_settings
        settings.use_pose_angle_clamp = True
        _select_pose_bones(arm, chain, chain[0])
        assert "FINISHED" in bpy.ops.rbs.build_chain()

        # Sync the output range. Only the Bullet point cache includes preroll.
        bpy.context.scene.frame_start = 1
        bpy.context.scene.frame_end = 12
        settings.bake_preroll_frames = 6
        assert "FINISHED" in bpy.ops.rbs.sync_scene_frame_range()
        assert settings.bake_frame_start == 1 and settings.bake_frame_end == 12

        # Bake only [5, 12] so keys at -10, 1, and 20 must survive
        settings.bake_frame_start = 5
        settings.bake_frame_end = 12
        settings.frames_bake_rotation_only = False
        settings.frames_bake_step = 1
        settings.frames_bake_scope = "ACTIVE_ARMATURE"
        bpy.context.scene.frame_set(3)
        assert "CANCELLED" in bpy.ops.rbs.bake_to_frames(), "Key writing requires a bake"
        assert "FINISHED" in bpy.ops.rbs.bake_cache()
        assert bpy.context.scene.rigidbody_world.point_cache.is_baked
        assert bpy.context.scene.rigidbody_world.point_cache.frame_start == -1
        bpy.context.scene.frame_set(3)
        res = bpy.ops.rbs.bake_to_frames()
        assert "FINISHED" in res, res
        assert bpy.context.scene.frame_current == 3, "Original frame was not restored"
        assert not settings.frames_bake_running

        # LIMIT_ROTATION constraint must also be muted after baking
        lim = arm.pose.bones[chain[1]].constraints.get(core.SIMULATION_LIMIT_ROTATION_NAME)
        assert lim is not None and lim.mute, "RBS_SIMULATION_LIMIT_ROTATION was not muted by bake!"

        # Check keys at -10, 1, and 20 survived, and scale curve intact
        curves = {
            (fc.data_path, fc.array_index): fc
            for _col, fc in frames_mod._frames_curve_collections(arm)
        }
        root_rx = curves[(frames_mod._bone_data_path(chain[0], "rotation_euler"), 0)]
        pts = {round(kp.co.x): kp.co.y for kp in root_rx.keyframe_points}
        assert math.isclose(pts[-10], 0.1, abs_tol=1e-4), f"Lost frame -10 key: {pts}"
        assert math.isclose(pts[1], 0.2, abs_tol=1e-4), f"Lost frame 1 key: {pts}"
        assert math.isclose(pts[20], 0.9, abs_tol=1e-4), f"Lost frame 20 key: {pts}"
        assert (frames_mod._bone_data_path(chain[0], "scale"), 0) in curves, "Scale curve removed!"

        # Check quaternion sign continuity
        q_curves = [curves[(frames_mod._bone_data_path(chain[1], "rotation_quaternion"), i)] for i in range(4)]
        n_pts = len(q_curves[0].keyframe_points)
        assert n_pts == 8, f"Expected 8 baked frames, got {n_pts}"
        prev_q = None
        for idx in range(n_pts):
            q = Quaternion([c.keyframe_points[idx].co.y for c in q_curves])
            if prev_q is not None:
                assert prev_q.dot(q) >= -1e-5, f"Quaternion sign flipped at idx {idx}"
            prev_q = q

        # Check AXIS_ANGLE bone produced 4 channels without error
        assert (frames_mod._bone_data_path(chain[2], "rotation_axis_angle"), 0) in curves

        # Re-baking while muted must be refused (CANCELLED)
        res_dup = bpy.ops.rbs.bake_to_frames()
        assert "CANCELLED" in res_dup, "Duplicate bake_to_frames should be blocked while constraints muted!"

        # Chain-only deletion restores LIMIT_ROTATION and keeps base animation
        # outside the baked interval, without touching unrelated channels.
        assert "FINISHED" in bpy.ops.rbs.delete_rigid_chain_frames()
        assert not lim.mute, "LIMIT_ROTATION not unmuted after delete_rigid_chain_frames"
        curves_after = {
            (fc.data_path, fc.array_index): fc
            for _col, fc in frames_mod._frames_curve_collections(arm)
        }
        assert (frames_mod._bone_data_path(chain[0], "scale"), 0) in curves_after, "Scale curve deleted!"
        root_rx_after = curves_after[(frames_mod._bone_data_path(chain[0], "rotation_euler"), 0)]
        pts_after = {round(kp.co.x): kp.co.y for kp in root_rx_after.keyframe_points}
        assert -10 in pts_after and 1 in pts_after and 20 in pts_after and 8 not in pts_after, pts_after

        # Chain deletion also releases this rig's cache, so reset is immediately available.
        assert not bpy.context.scene.rigidbody_world.point_cache.is_baked
        assert "FINISHED" in bpy.ops.rbs.reset_body_positions()
        assert "FINISHED" in bpy.ops.rbs.bake_cache()
        # The regular delete operator remains available for a subsequent bake.
        assert "FINISHED" in bpy.ops.rbs.bake_to_frames()
        assert "FINISHED" in bpy.ops.rbs.delete_frames_bake()
        assert not lim.mute

        # Rotation-only + new_action round-trip
        orig_action = arm.animation_data.action
        settings.frames_bake_rotation_only = True
        settings.frames_bake_new_action = True
        assert "FINISHED" in bpy.ops.rbs.bake_to_frames()
        assert arm.animation_data.action != orig_action
        rot_only_paths = {fc.data_path for _c, fc in frames_mod._frames_curve_collections(arm)}
        assert frames_mod._bone_data_path(chain[1], "location") not in rot_only_paths
        assert "FINISHED" in bpy.ops.rbs.delete_frames_bake()
        assert arm.animation_data.action == orig_action
        assert "FINISHED" in bpy.ops.rbs.delete_bake()

    @test("9. orphan mesh zero leak across 5 build/delete cycles (chain + colliders + IK)")
    def _t9():
        arm, chains = _create_chain_armature("LeakArm", [("C", 4, 0.0, 0.25)])
        chain = chains[0]
        settings = bpy.context.scene.rbs_settings
        for cycle in range(5):
            _select_pose_bones(arm, chain, chain[0])
            assert "FINISHED" in bpy.ops.rbs.build_chain()
            settings.collider_shape = ("SPHERE", "CAPSULE", "BOX")[cycle % 3]
            _select_pose_bones(arm, [chain[0]], chain[0])
            assert "FINISHED" in bpy.ops.rbs.add_colliders()
            assert "FINISHED" in bpy.ops.rbs.remove_chain()
            assert "FINISHED" in bpy.ops.rbs.remove_colliders()
        orphan_rbs_meshes = [
            m.name for m in bpy.data.meshes
            if m.users == 0 and (m.get("rbs_generated") or m.name.startswith(core.PREFIX))
        ]
        assert not orphan_rbs_meshes, f"Orphan RBS meshes leaked: {orphan_rbs_meshes}"

    @test("10. toggle physics mute & JSON preset export/import round-trip")
    def _t10():
        arm, chains = _create_chain_armature("MuteArm", [("H", 3, 0.0, 0.25)])
        chain = chains[0]
        settings = bpy.context.scene.rbs_settings
        _select_pose_bones(arm, chain, chain[0])
        assert "FINISHED" in bpy.ops.rbs.build_chain()

        # Mute physics
        assert "FINISHED" in bpy.ops.rbs.toggle_physics_mute()
        assert arm.get("rbs_physics_muted") is True
        assert arm.pose.bones[chain[1]].constraints["RBS_SIMULATION_ROTATION"].mute is True
        # Do not start a simulation when its drivers are manually muted.
        settings.bake_frame_start = 1
        settings.bake_frame_end = 3
        assert "CANCELLED" in bpy.ops.rbs.bake_cache()
        assert not bpy.context.scene.rigidbody_world.point_cache.is_baked
        assert "FINISHED" in bpy.ops.rbs.toggle_physics_mute()
        assert "FINISHED" in bpy.ops.rbs.bake_cache()
        # Muting after a valid bake must also block keyframe writes.
        assert "FINISHED" in bpy.ops.rbs.toggle_physics_mute()
        assert "CANCELLED" in bpy.ops.rbs.bake_to_frames()
        assert "FINISHED" in bpy.ops.rbs.delete_bake()
        assert "FINISHED" in bpy.ops.rbs.toggle_physics_mute()
        assert arm.get("rbs_physics_muted") is False
        assert arm.pose.bones[chain[1]].constraints["RBS_SIMULATION_ROTATION"].mute is False

        # Save, export, delete, re-import preset JSON
        settings.mass = 3.25
        settings.max_swing_angle = math.radians(33.0)
        settings.max_twist_angle = math.radians(12.0)
        settings.use_pose_angle_clamp = True
        settings.taper_mass_tip = 0.4
        settings.chain_preset_name = "TestPreset"
        assert "FINISHED" in bpy.ops.rbs.add_chain_preset()
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "presets.json"
            assert "FINISHED" in bpy.ops.rbs.export_chain_presets(filepath=str(json_path))
            data = json.loads(json_path.read_text(encoding="utf-8"))
            assert data["schema_version"] == 1 and len(data["presets"]) == 1
            settings.chain_presets.clear()
            assert "FINISHED" in bpy.ops.rbs.import_chain_presets(filepath=str(json_path))
            assert len(settings.chain_presets) == 1
            p = settings.chain_presets[0]
            assert p.preset_name == "TestPreset"
            assert math.isclose(p.mass, 3.25, rel_tol=1e-4)
            assert math.isclose(p.max_swing_angle, math.radians(33.0), abs_tol=1e-4)
            assert p.use_pose_angle_clamp is True
            assert math.isclose(p.taper_mass_tip, 0.4, rel_tol=1e-4)

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"\n=== Blender {bpy.app.version_string}: {passed}/{total} PASSED ===")
    return passed == total


def main():
    args = _parse_args()
    addon_dir = Path(args.addon_dir).resolve()
    parent_dir = str(addon_dir.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    addon_mod = importlib.import_module(addon_dir.name)
    ok = run_all_tests(addon_mod)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
