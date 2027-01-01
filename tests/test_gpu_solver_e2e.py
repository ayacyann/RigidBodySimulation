"""Headless Blender 5.2 accuracy, parity & performance suite for gpu_solver.py.

On Blender 5.2 LTS (with ``gpu.init()``), compiles and runs ALL 6 GLSL RGBA32F
compute shaders on the real GPU and verifies:
  1. Free-fall analytical accuracy: z(t) = z0 - 0.5 * g * t^2 (< 1.5% error)
  2. Real GPU Compute vs NumPy CPU numerical parity on an RBS hair chain + capsule
  3. Capsule collider anti-tunneling & resting contact stability
  4. Multi-point Box-Ground contact stability (flat box settles level without NaN)
  5. 1,000 dynamic bodies x 10 substeps (Balanced) real GPU frame time benchmark
  6. GPU cache playback, then explicit PoseBone quaternion keyframe writing
  7. ``XPBD_GPU`` direct ``xpbdParams`` passthrough inside exported ``.rbsb``

"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Vector

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tests"))
import test_unity_bridge_e2e as bridge_e2e  # noqa: E402


def _make_single_body_problem(shape_type, shape_params, z0=2.0, mass=1.0, lin_damp=0.0, ang_damp=0.0, rot_xyzw=(0, 0, 0, 1), col_spec=None):
    from RigidBodySimulation.modules import gpu_solver as gs

    state = np.zeros((6, 4), dtype=np.float32)
    static = np.zeros((4, 4), dtype=np.float32)
    kin = np.zeros((4, 4), dtype=np.float32)
    state[0] = (0.0, 0.0, z0, 1.0 / mass)
    state[1] = rot_xyzw
    state[2] = (0.0, 0.0, z0, 0.0)
    state[3] = rot_xyzw
    state[4] = (0.0, 0.0, 0.0, lin_damp)
    state[5] = (0.0, 0.0, 0.0, ang_damp)

    if shape_type == gs.SHAPE_SPHERE:
        inv_i = gs.compute_sphere_inv_inertia(mass, shape_params[0])
    elif shape_type == gs.SHAPE_CAPSULE:
        inv_i = gs.compute_capsule_inv_inertia_y(mass, shape_params[0], shape_params[1] * 2.0, 0.25)
    else:
        inv_i = gs.compute_box_inv_inertia(mass, shape_params[0], shape_params[1], shape_params[2], 0.25)

    static[0] = (inv_i[0], inv_i[1], inv_i[2], 0.0)
    static[1] = shape_params
    static[2] = (float(shape_type), float(1 << 19), float(1 << 19), -1.0)
    static[3] = (0.6, 0.0, 0.0, -1.0)

    if col_spec is None:
        cols = np.zeros((6, 4), dtype=np.float32)
        nc = 0
    else:
        cols = col_spec
        nc = 1

    return gs.XpbdProblemData(
        body_count=1,
        collider_count=nc,
        joint_count=0,
        body_state=state,
        body_static=static,
        kin_target=kin,
        colliders=cols,
        joints=np.zeros((7, 4), dtype=np.float32),
        joint_batches=[],
        gravity=(0.0, 0.0, -9.81),
    )


def main():
    mod = bridge_e2e._load_addon()
    from RigidBodySimulation.modules import gpu_solver as gs
    from RigidBodySimulation.modules import unity_bridge as ub

    has_gpu = gs._ensure_gpu_context()
    assert bpy.app.version[:2] == (5, 2)
    assert has_gpu, "Expected native GPU compute support via gpu.init() on Blender 5.2"

    # 1. Free-fall accuracy check: t = 0.5 s => z = 5.0 - 0.5 * 9.81 * 0.25 = 3.77375 m
    p_ff = _make_single_body_problem(gs.SHAPE_SPHERE, (0.05, 0.0, 0.0, 0.0), z0=5.0)
    solver = gs.create_xpbd_solver(p_ff, prefer_gpu=True)
    for _ in range(30):
        solver.step(1.0 / 60.0, substeps=10, constraint_iters=1, joint_damping=False)
    pos_ff, _ = solver.read_poses()
    z_expected = 5.0 - 0.5 * 9.81 * (0.5 ** 2)
    ff_err = abs(float(pos_ff[0, 2]) - z_expected)
    assert ff_err < 0.02, f"Free-fall error too high ({solver.backend_name}): got {pos_ff[0, 2]:.5f}, expected {z_expected:.5f}"
    solver.dispose()

    # 2. Capsule collider anti-tunneling (small r=0.015 sphere dropped onto vertical capsule at z=0)
    col_cap = np.zeros((6, 4), dtype=np.float32)
    s = math.sqrt(0.5)
    # Rotate capsule local +Y to world +Z (+90 deg around +X => xyzw = (s, 0, 0, s))
    col_cap[0] = (0.0, 0.0, 0.0, float(gs.SHAPE_CAPSULE))
    col_cap[1] = (s, 0.0, 0.0, s)
    col_cap[2] = (0.0, 0.0, 0.0, 0.0005)
    col_cap[3] = (s, 0.0, 0.0, s)
    col_cap[4] = (0.10, 0.15, 0.0, 0.0)  # top hemisphere surface at z = 0.15 + 0.10 = 0.25
    col_cap[5] = (0.7, 0.0, float(1 << 19), 0.0)
    p_cap = _make_single_body_problem(gs.SHAPE_SPHERE, (0.015, 0.0, 0.0, 0.0), z0=0.45, lin_damp=0.2, col_spec=col_cap)
    s_cap = gs.create_xpbd_solver(p_cap, prefer_gpu=True)
    for _ in range(45):
        s_cap.step(1.0 / 60.0, substeps=10)
    pos_cap, _ = s_cap.read_poses()
    expected_rest_z = 0.15 + 0.10 + 0.015
    assert pos_cap[0, 2] >= expected_rest_z - 0.003, f"Sphere tunneled into capsule: z={pos_cap[0, 2]:.5f} < {expected_rest_z:.5f}"
    assert pos_cap[0, 2] <= expected_rest_z + 0.02, f"Sphere bounced away weirdly: z={pos_cap[0, 2]:.5f}"
    s_cap.dispose()

    # 3. Multi-point Box-Ground flat resting stability
    p_box = _make_single_body_problem(gs.SHAPE_BOX, (0.08, 0.12, 0.02, 0.0), z0=0.15, lin_damp=0.4, ang_damp=0.5)
    s_box = gs.create_xpbd_solver(p_box, prefer_gpu=True)
    for _ in range(40):
        s_box.step(1.0 / 60.0, substeps=10, box_manifold=True, ground_enabled=True, ground_z=0.0)
    pos_b, rot_b = s_box.read_poses()
    assert np.all(np.isfinite(pos_b)) and np.all(np.isfinite(rot_b))
    assert abs(float(pos_b[0, 2]) - 0.02) < 0.005, f"Flat box did not rest at z=0.02: got {pos_b[0, 2]:.5f}"
    # Verify box stayed level (world local +Z close to (0,0,1))
    z_ax = gs._q_rot(rot_b[0], np.array([0.0, 0.0, 1.0], np.float32))
    assert z_ax[2] > 0.99, f"Flat box tipped unexpectedly: z_axis={z_ax}"
    s_box.dispose()

    # 4. Build real RBS hair chain + Head capsule, test GPU vs NumPy parity!
    arm, _ = bridge_e2e._build_test_rig()
    settings = bpy.context.scene.rbs_settings
    settings.chain_radius = 0.015
    settings.mass = 0.4
    settings.spring_stiffness = 15.0
    settings.spring_damping = 8.0
    settings.use_angle_limit = True
    settings.max_swing_angle = math.radians(40.0)
    settings.max_twist_angle = math.radians(12.0)
    bridge_e2e._select_pose_bones(arm, ["Hair_01", "Hair_02", "Hair_03"])
    assert bpy.ops.rbs.build_chain() == {"FINISHED"}

    settings.collider_shape = "CAPSULE"
    settings.collider_radius = 0.09
    bridge_e2e._select_pose_bones(arm, ["Head"])
    assert bpy.ops.rbs.add_colliders() == {"FINISHED"}

    payload, _ = ub.collect_armature_rbsb(bpy.context, arm, pose_source="INITIAL")
    prob = gs.build_problem_from_rbsb(payload)
    # Realistic whip: frame 0 moves root anchor +12 cm, frames 1..9 hold steady so chain swings & settles
    kin_whip = prob.kin_target.reshape((prob.body_count, 4, 4)).copy()
    kin_whip[0, 2, 0] += 0.12
    kin_hold = kin_whip.copy()
    kin_hold[0, 0] = kin_hold[0, 2]
    kin_hold[0, 1] = kin_hold[0, 3]
    kin_whip = kin_whip.reshape((-1, 4))
    kin_hold = kin_hold.reshape((-1, 4))

    np_solver = gs.NumpyXpbdSolver(prob)
    np_solver.update_kinematics(kin_whip)
    np_solver.step(1.0 / 30.0, substeps=10, joint_damping=True, gyroscopic=True)
    np_pos_f0, _ = np_solver.read_poses()
    np_solver.update_kinematics(kin_hold)
    for _ in range(9):
        np_solver.step(1.0 / 30.0, substeps=10, joint_damping=True, gyroscopic=True)
    np_pos, np_rot = np_solver.read_poses()
    assert np.all(np.isfinite(np_pos)) and np.all(np.isfinite(np_rot))

    parity_msg = "skipped(no_gpu_headless)"
    bench_msg = "skipped(no_gpu_headless)"
    if has_gpu:
        gpu_solver = gs.BlenderGpuXpbdSolver(prob)
        gpu_solver.update_kinematics(kin_whip)
        gpu_solver.step(1.0 / 30.0, substeps=10, joint_damping=True, gyroscopic=True)
        g_pos_f0, _ = gpu_solver.read_poses()
        f0_diff = float(np.max(np.abs(g_pos_f0 - np_pos_f0)))
        assert f0_diff < 1e-4, f"GPU vs NumPy frame-0 parity diverged: {f0_diff:.6f}"
        gpu_solver.update_kinematics(kin_hold)
        for _ in range(9):
            gpu_solver.step(1.0 / 30.0, substeps=10, joint_damping=True, gyroscopic=True)
        g_pos, g_rot = gpu_solver.read_poses()
        max_pos_diff = float(np.max(np.abs(g_pos - np_pos)))
        assert max_pos_diff < 3e-3, f"GPU vs NumPy 100-substep parity diverged: max_pos_diff={max_pos_diff:.6f}"
        parity_msg = f"f0={f0_diff:.2e}m,100sub={max_pos_diff:.2e}m"
        gpu_solver.dispose()

        # 5. Real GPU speed benchmark: 1,000 dynamic bodies x 10 substeps (Balanced)
        n_bench = 1000
        b_state = np.zeros((n_bench * 6, 4), dtype=np.float32)
        b_static = np.zeros((n_bench * 4, 4), dtype=np.float32)
        b_kin = np.zeros((n_bench * 4, 4), dtype=np.float32)
        for i in range(n_bench):
            b_state[i * 6 + 0] = ((i % 40) * 0.05, (i // 40) * 0.05, 1.0, 2.0)
            b_state[i * 6 + 1] = (0.0, 0.0, 0.0, 1.0)
            b_state[i * 6 + 4] = (0.0, 0.0, 0.0, 0.5)
            b_state[i * 6 + 5] = (0.0, 0.0, 0.0, 0.5)
            b_static[i * 4 + 0] = (100.0, 100.0, 100.0, 0.0005)
            b_static[i * 4 + 1] = (0.015, 0.04, 0.015, 0.0)
            b_static[i * 4 + 2] = (0.0, float(1 << 19), float(1 << 19), -1.0)
            b_static[i * 4 + 3] = (0.6, 0.0, 0.0, -1.0)
        b_prob = gs.XpbdProblemData(
            body_count=n_bench, collider_count=1, joint_count=0,
            body_state=b_state, body_static=b_static, kin_target=b_kin,
            colliders=col_cap, joints=np.zeros((7, 4), dtype=np.float32),
            joint_batches=[], gravity=(0.0, 0.0, -9.81),
        )
        bs = gs.BlenderGpuXpbdSolver(b_prob)
        bs.step(1.0 / 60.0, substeps=10, ground_enabled=True, ground_z=0.0)  # warmup
        bs.read_poses()
        t0 = time.perf_counter()
        frames_run = 20
        for _ in range(frames_run):
            bs.step(1.0 / 60.0, substeps=10, ground_enabled=True, ground_z=0.0)
        bp_out, _ = bs.read_poses()
        ms_per_frame = (time.perf_counter() - t0) * 1000.0 / frames_run
        assert np.all(np.isfinite(bp_out))
        bench_msg = f"1000B_x10sub={ms_per_frame:.2f}ms/frame"
        bs.dispose()

    # 6. XPBD_GPU direct parameter passthrough in .rbsb export
    settings.solver_backend = "XPBD_GPU"
    settings.gpu_quality_preset = "ACCURACY"
    settings.gpu_ang_stiff_scale = 0.0125
    with tempfile.TemporaryDirectory() as tmp:
        settings.unity_export_dir = tmp
        settings.unity_base_name = "XpbdRig"
        assert bpy.ops.rbs.export_unity_physics_only() == {"FINISHED"}
        doc = json.loads((Path(tmp) / "XpbdRig.rbsb").read_text(encoding="utf-8"))
        ws = doc["worldSettings"]
        assert ws["solverBackend"] == "XPBD_GPU"
        assert ws["substepsPerFrame"] == 16
        assert ws["xpbdParams"]["enabled"] is True
        assert abs(ws["xpbdParams"]["angStiffnessScale"] - 0.0125) < 1e-6

    # 7. GPU cache preview and key writing + quaternion hemisphere & adjacent-frame smoothness
    from RigidBodySimulation.modules import gpu_cache

    settings.gpu_quality_preset = "BALANCED"
    settings.bake_frame_start = 1
    settings.bake_frame_end = 15
    settings.bake_preroll_frames = 2
    settings.frames_bake_step = 1
    pb_head = arm.pose.bones["Head"]
    pb_head.rotation_mode = "QUATERNION"
    for f_k, ang_d in ((1, 0.0), (8, 22.0), (15, -18.0)):
        bpy.context.scene.frame_set(f_k)
        pb_head.rotation_quaternion = Euler((0.0, math.radians(ang_d), 0.0)).to_quaternion()
        pb_head.keyframe_insert("rotation_quaternion", frame=f_k)
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.objects.active = arm
    rbw = bpy.context.scene.rigidbody_world
    if rbw is not None:
        assert bool(rbw.enabled) is False, "Expected Bullet paused while live XPBD preview was active from step 6"
    assert bpy.ops.rbs.gpu_bake_to_frames() == {"CANCELLED"}
    path = arm.pose.bones["Hair_02"].path_from_id() + ".rotation_quaternion"
    original_action = arm.animation_data.action
    assert gs._get_action_fcurves(original_action, arm).find(path) is None
    assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
    info = gs.gpu_bake_cache_info(bpy.context)
    assert (info["frame_start"], info["frame_end"]) == (1, 15)
    assert isinstance(info["bones"], tuple)
    assert {"Hair_02", "Hair_03"} <= set(info["bones"]) <= {"Hair_01", "Hair_02", "Hair_03"}, info
    assert gpu_cache.is_playing(bpy.context.scene)
    assert gs._ACTIVE_SESSION is None
    assert arm.animation_data.action == original_action
    assert gs._get_action_fcurves(original_action, arm).find(path) is None
    preview = []
    for frame in range(1, 16):
        bpy.context.scene.frame_set(frame)
        preview.append(arm.pose.bones["Hair_02"].rotation_quaternion.copy())
    assert bpy.ops.rbs.bake_to_frames() == {"FINISHED"}
    assert not gpu_cache.is_playing(bpy.context.scene)
    if rbw is not None:
        assert bool(rbw.enabled) is True, "rigidbody_world.enabled not restored to True after XPBD bake stopped preview"
    action = arm.animation_data.action
    assert action is not None
    fcurves = gs._get_action_fcurves(action, arm)
    fc_ch = [fcurves.find('pose.bones["Hair_02"].rotation_quaternion', index=c) for c in range(4)]
    assert all(f is not None and len(f.keyframe_points) == 15 for f in fc_ch), "Expected 15 baked quaternion keyframes"
    prev_q = None
    max_baked_drot = 0.0
    for ki in range(15):
        assert all(f.keyframe_points[ki].co.x == ki + 1 for f in fc_ch)
        qv = np.array([float(fc_ch[c].keyframe_points[ki].co[1]) for c in range(4)], dtype=np.float64)
        qv /= max(float(np.linalg.norm(qv)), 1e-12)
        np.testing.assert_allclose(qv, preview[ki], atol=2e-5, rtol=0)
        if prev_q is not None:
            raw_dot = float(np.dot(qv, prev_q))
            assert raw_dot >= -1e-4, f"Baked quaternion sign flip at key {ki}: dot={raw_dot:.4f}"
            drot = math.degrees(2.0 * math.acos(min(1.0, abs(raw_dot))))
            max_baked_drot = max(max_baked_drot, drot)
        prev_q = qv
    assert max_baked_drot < 18.0, f"Baked F-Curve jumped excessively: {max_baked_drot:.2f} deg/frame"
    assert bpy.ops.rbs.delete_frames_bake() == {"FINISHED"}
    assert gpu_cache.is_playing(bpy.context.scene)
    assert bpy.ops.rbs.delete_bake() == {"FINISHED"}
    assert gs.gpu_bake_cache_info(bpy.context) is None
    settings.solver_backend = "BULLET_CPU"

    # 8. Inter-frame displacement, rotation & acceleration continuity (anti-jump regression suite)
    def _measure_chain_continuity(arm_obj, bone_names, frames):
        prev_t, prev_r, prev_dr = {}, {}, {}
        max_dt, max_dr, max_ddr = 0.0, 0.0, 0.0
        for f_cur in frames:
            bpy.context.scene.frame_set(f_cur)
            ae = arm_obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
            for bn in bone_names:
                pb_e = ae.pose.bones[bn]
                tw = ae.matrix_world @ pb_e.tail
                rw = (ae.matrix_world @ pb_e.matrix).to_quaternion().normalized()
                assert all(math.isfinite(c) for c in tw) and all(math.isfinite(c) for c in rw)
                if bn in prev_t:
                    dt_m = float((tw - prev_t[bn]).length)
                    dr_d = math.degrees(2.0 * math.acos(min(1.0, abs(rw.dot(prev_r[bn])))))
                    ddr_d = abs(dr_d - prev_dr.get(bn, dr_d))
                    max_dt = max(max_dt, dt_m)
                    max_dr = max(max_dr, dr_d)
                    max_ddr = max(max_ddr, ddr_d)
                    prev_dr[bn] = dr_d
                prev_t[bn] = tw.copy()
                prev_r[bn] = rw.copy()
        return max_dt, max_dr, max_ddr

    def _build_5bone_hair():
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc = bpy.context.scene
        sc.render.fps = 30
        sc.frame_start = 1
        sc.frame_end = 150
        ad = bpy.data.armatures.new("HairArm")
        ao = bpy.data.objects.new("HairArm", ad)
        sc.collection.objects.link(ao)
        bpy.context.view_layer.objects.active = ao
        ao.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        eb = ad.edit_bones
        hd = eb.new("Head")
        hd.head = Vector((0.0, 0.0, 1.4))
        hd.tail = Vector((0.0, 0.0, 1.65))
        par = hd
        bnames = []
        for idx in range(5):
            bn = eb.new(f"Hair_{idx + 1:02d}")
            bn.head = Vector((0.0, 0.12, 1.55 - idx * 0.12))
            bn.tail = Vector((0.0, 0.12, 1.43 - idx * 0.12))
            bn.parent = par
            bn.use_connect = idx > 0
            par = bn
            bnames.append(bn.name)
        bpy.ops.object.mode_set(mode="POSE")
        bridge_e2e._select_pose_bones(ao, bnames)
        assert bpy.ops.rbs.build_chain() == {"FINISHED"}
        sc.rbs_settings.collider_shape = "CAPSULE"
        sc.rbs_settings.collider_radius = 0.09
        bridge_e2e._select_pose_bones(ao, ["Head"])
        assert bpy.ops.rbs.add_colliders() == {"FINISHED"}
        return sc, ao, bnames

    # 8a. Rest static continuity + live backend switching + Bullet auto-pause + auto-hide proxies + zero-readback overlay
    sc_s, arm_s, hnames = _build_5bone_hair()
    rs = sc_s.rbs_settings
    assert sc_s.rigidbody_world is not None and sc_s.rigidbody_world.enabled is True
    body_proxies = [
        o for o in bpy.data.objects
        if o.get("rbs_generated") and o.get("rbs_armature") == arm_s.name and o.get("rbs_kind") == "BODY"
    ]
    assert body_proxies and all(not o.hide_viewport for o in body_proxies), "Expected visible Bullet proxies before GPU start"
    assert rs.gpu_auto_hide_proxies is True
    # Live dropdown switch to XPBD_GPU automatically starts preview, pauses Bullet & hides frozen white proxies
    rs.solver_backend = "XPBD_GPU"
    assert rs.gpu_preview_active is True, "Switching solver_backend did not start live XPBD preview"
    assert sc_s.rigidbody_world.enabled is False, "Bullet rigidbody_world was NOT paused during XPBD preview"
    assert all(o.hide_viewport for o in body_proxies), "Expected frozen Bullet proxies auto-hidden during GPU preview"
    assert rs.bodies_visible is True, "Auto-hiding must not overwrite user's bodies_visible preference"
    # Unchecking gpu_auto_hide_proxies mid-preview restores proxy visibility immediately
    rs.gpu_auto_hide_proxies = False
    assert all(not o.hide_viewport for o in body_proxies), "Unchecking gpu_auto_hide_proxies did not restore proxies"
    rs.gpu_auto_hide_proxies = True
    assert all(o.hide_viewport for o in body_proxies), "Re-enabling gpu_auto_hide_proxies did not re-hide proxies"
    dt_rest, dr_rest, _ = _measure_chain_continuity(arm_s, hnames[1:], range(1, 13))
    assert dt_rest < 0.002 and dr_rest < 1.0, f"Static rest chain jittered: dt={dt_rest:.4f}m dr={dr_rest:.2f}deg"
    assert rs.gpu_perf_summary, "Expected non-empty gpu_perf_summary after stepping"

    # Zero-readback overlay & dirty texture upload check on GPU
    ses_s = gs._ACTIVE_SESSION
    if has_gpu:
        assert isinstance(ses_s.solver, gs.BlenderGpuXpbdSolver)
        assert gs._compile_overlay_shader() is not None, "Zero-readback overlay GLSL shader failed to compile"
        rs.gpu_preview_mode = "GPU_OVERLAY_ONLY"
        rb_before = ses_s.readback_count
        up_before = ses_s.solver.upload_count
        for f_cur in range(13, 18):
            sc_s.frame_set(f_cur)
        assert ses_s.readback_count == rb_before, f"Expected 0 GPU readbacks in GPU_OVERLAY_ONLY, got {ses_s.readback_count - rb_before}"
        assert ses_s.solver.upload_count == up_before, f"Expected 0 redundant texture uploads on static frames, got {ses_s.solver.upload_count - up_before}"
        assert "零回读" in rs.gpu_perf_summary
        rs.gpu_preview_mode = "LIVE_ARMATURE"

    # Verify only BULLET_CPU and XPBD_GPU are exposed in solver_backend enum (no slow XPBD_CPU)
    enum_ids = [item.identifier for item in rs.bl_rna.properties["solver_backend"].enum_items]
    assert enum_ids == ["BULLET_CPU", "XPBD_GPU"], f"Unexpected solver_backend enum items: {enum_ids}"

    # Live parameter tweak while XPBD_GPU preview is active + verify no jump/crash
    rs.gpu_ang_stiff_scale = 0.0001
    sc_s.frame_set(18)
    assert np.all(np.isfinite(gs._ACTIVE_SESSION.last_pos))

    # Exercise async single-pass playback pipeline (dispatch in post, readback+write in pre)
    ses_s._force_async_pipeline = True
    dt_ap, dr_ap, _ = _measure_chain_continuity(arm_s, hnames[1:], range(18, 26))
    assert ses_s.async_flush_count >= 6, f"Expected >= 6 single-pass pre-frame flushes, got {ses_s.async_flush_count}"
    assert "单遍" in rs.gpu_perf_summary, f"Expected single-pass perf tag, got: {rs.gpu_perf_summary}"
    assert dt_ap < 0.01 and dr_ap < 4.0, f"Single-pass pipeline jittered on static rig: dt={dt_ap:.4f} dr={dr_ap:.2f}"
    # Backward jump clears pending async pose cleanly
    sc_s.frame_set(1)
    assert ses_s._pending_async_pose is False
    ses_s._force_async_pipeline = False

    # Switch back to BULLET_CPU restores Bullet world, proxy visibility, constraints & bone poses
    rs.solver_backend = "BULLET_CPU"
    assert rs.gpu_preview_active is False and gs._ACTIVE_SESSION is None
    assert sc_s.rigidbody_world.enabled is True, "Bullet rigidbody_world was NOT restored on switch to BULLET_CPU"
    assert all(not o.hide_viewport for o in body_proxies), "Bullet proxies were NOT restored on switch back to BULLET_CPU"
    # Verify v1.3.1 panel registration (7 cohesive child panels, no retired ghost panels)
    for pid in (
        "AYARBS_PT_panel", "AYARBS_PT_solver", "AYARBS_PT_chain", "AYARBS_PT_colliders",
        "AYARBS_PT_rig_tools", "AYARBS_PT_bake", "AYARBS_PT_unity_bridge", "AYARBS_PT_remove_all",
    ):
        assert hasattr(bpy.types, pid), f"Expected panel {pid} registered"
    for retired in ("AYARBS_PT_damped_follow", "AYARBS_PT_ik", "AYARBS_PT_rotation_transfer", "AYARBS_PT_gpu_solver"):
        assert not hasattr(bpy.types, retired), f"Retired panel {retired} should not be registered"
    for bn in hnames[1:]:
        pb_chk = arm_s.pose.bones[bn]
        assert abs(pb_chk.rotation_quaternion.w) > 0.9999, f"Bone {bn} pose not restored on stop"

    # 8b. Non-rest mid-timeline start (frame 100 moved + rotated 45 deg, catches anchor double-offset bug!)
    sc_n, arm_n, hn = _build_5bone_hair()
    sc_n.frame_set(100)
    ph_n = arm_n.pose.bones["Head"]
    ph_n.location = Vector((0.5, -0.3, 0.0))
    ph_n.rotation_mode = "QUATERNION"
    ph_n.rotation_quaternion = Euler((0.0, 0.0, math.radians(45.0))).to_quaternion()
    ph_n.keyframe_insert("location", frame=100)
    ph_n.keyframe_insert("rotation_quaternion", frame=100)
    sc_n.frame_set(100)
    bpy.context.view_layer.update()
    sc_n.rbs_settings.solver_backend = "XPBD_GPU"
    ses_n = gs._ACTIVE_SESSION
    anchor_dist = float(np.linalg.norm(ses_n.last_pos[1] - ses_n.last_pos[0]))
    assert abs(anchor_dist - 0.06) < 0.002, f"Non-rest frame-100 anchor offset corrupted: dist={anchor_dist:.4f}m (expected 0.06m)"
    dt_nr0, dr_nr0, _ = _measure_chain_continuity(arm_n, hn[1:], (100, 101))
    assert dt_nr0 < 0.008 and dr_nr0 < 3.0, f"Non-rest frame-100->101 startup teleport: dt={dt_nr0:.4f}m dr={dr_nr0:.2f}deg"
    dt_nr, dr_nr, ddr_nr = _measure_chain_continuity(arm_n, hn[1:], range(101, 114))
    assert dt_nr < 0.035 and dr_nr < 12.0 and ddr_nr < 7.0, (
        f"Non-rest start jumped: dt={dt_nr:.4f}m dr={dr_nr:.2f}deg ddr={ddr_nr:.2f}deg"
    )
    sc_n.rbs_settings.solver_backend = "BULLET_CPU"

    # 8c. Slanted 6-bone skirt + MMD 0.08 scale invariance + timeline loop + frame drop + overlap
    def _run_skirt(arm_scale=1.0, overlap=False):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc_k = bpy.context.scene
        sc_k.render.fps = 30
        sc_k.frame_start = 1
        sc_k.frame_end = 60
        ad_k = bpy.data.armatures.new("SkirtArm")
        ao_k = bpy.data.objects.new("SkirtArm", ad_k)
        sc_k.collection.objects.link(ao_k)
        ao_k.scale = Vector((arm_scale, arm_scale, arm_scale))
        bpy.context.view_layer.objects.active = ao_k
        ao_k.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        eb_k = ad_k.edit_bones
        hip = eb_k.new("Hip")
        hip.head = Vector((0.0, 0.0, 1.0)) / arm_scale
        hip.tail = Vector((0.0, 0.0, 0.6)) / arm_scale
        par = hip
        snames = []
        for idx in range(6):
            bn = eb_k.new(f"Skirt_{idx + 1:02d}")
            bn.head = Vector((0.10 + idx * 0.06, 0.0, 0.95 - idx * 0.08)) / arm_scale
            bn.tail = Vector((0.16 + idx * 0.06, 0.0, 0.87 - idx * 0.08)) / arm_scale
            bn.parent = par
            bn.use_connect = idx > 0
            par = bn
            snames.append(bn.name)
        bpy.ops.object.mode_set(mode="POSE")
        bridge_e2e._select_pose_bones(ao_k, snames)
        assert bpy.ops.rbs.build_chain() == {"FINISHED"}
        if overlap:
            sc_k.rbs_settings.collider_shape = "CAPSULE"
            sc_k.rbs_settings.collider_radius = 0.22
            bridge_e2e._select_pose_bones(ao_k, ["Hip"])
            assert bpy.ops.rbs.add_colliders() == {"FINISHED"}
        ph = ao_k.pose.bones["Hip"]
        ph.rotation_mode = "QUATERNION"
        for fk, rz, rx, dy in ((1, 0, 0, 0.0), (10, 35, 15, 0.12), (20, -35, -15, -0.12), (30, 0, 0, 0.0)):
            sc_k.frame_set(fk)
            ph.location = Vector((0.0, dy / arm_scale, 0.0))
            ph.rotation_quaternion = Euler((math.radians(rx), 0.0, math.radians(rz))).to_quaternion()
            ph.keyframe_insert("location", frame=fk)
            ph.keyframe_insert("rotation_quaternion", frame=fk)
        sc_k.frame_set(1)
        bpy.context.view_layer.update()
        sc_k.rbs_settings.solver_backend = "XPBD_GPU"
        dt_m, dr_m, ddr_m = _measure_chain_continuity(ao_k, snames[1:], range(1, 31))
        # Timeline loop wrap 30 -> 1 -> 2 -> 3 must snap cleanly with zero catapult
        dt_lp, dr_lp, _ = _measure_chain_continuity(ao_k, snames[1:], (1, 2, 3))
        # Frame-drop stepping across old df=5/6/7 border: check per-frame normalized rate AND ensure NO snap-to-rest!
        drop_seq = (3, 5, 7, 13, 18, 25)
        prev_ft, prev_fr, prev_f = {}, {}, None
        max_dt_pf, max_dr_pf = 0.0, 0.0
        min_angle_from_rest_on_big_drop = 999.0
        for fc_d in drop_seq:
            sc_k.frame_set(fc_d)
            ae_d = ao_k.evaluated_get(bpy.context.evaluated_depsgraph_get())
            if prev_f is not None:
                df_d = max(fc_d - prev_f, 1)
                for bn in snames[1:]:
                    pb_e = ae_d.pose.bones[bn]
                    tw = ae_d.matrix_world @ pb_e.tail
                    rw = (ae_d.matrix_world @ pb_e.matrix).to_quaternion().normalized()
                    max_dt_pf = max(max_dt_pf, float((tw - prev_ft[bn]).length) / df_d)
                    dr_d = math.degrees(2.0 * math.acos(min(1.0, abs(rw.dot(prev_fr[bn])))))
                    max_dr_pf = max(max_dr_pf, dr_d / df_d)
                if df_d >= 6:
                    chain_max_rest = max(
                        math.degrees(2.0 * math.acos(min(1.0, abs(ao_k.pose.bones[bn].rotation_quaternion.normalized().w))))
                        for bn in snames[1:]
                    )
                    min_angle_from_rest_on_big_drop = min(min_angle_from_rest_on_big_drop, chain_max_rest)
            for bn in snames[1:]:
                pb_e = ae_d.pose.bones[bn]
                prev_ft[bn] = (ae_d.matrix_world @ pb_e.tail).copy()
                prev_fr[bn] = (ae_d.matrix_world @ pb_e.matrix).to_quaternion().normalized()
            prev_f = fc_d
        sc_k.rbs_settings.solver_backend = "BULLET_CPU"
        return dt_m, dr_m, ddr_m, dt_lp, dr_lp, max_dt_pf, max_dr_pf, min_angle_from_rest_on_big_drop

    dt_sk1, dr_sk1, ddr_sk1, dt_lp, dr_lp, dt_fd_pf, dr_fd_pf, rest_ang_fd = _run_skirt(1.0, False)
    dt_skm, dr_skm, ddr_skm, _, _, _, _, _ = _run_skirt(0.08, False)
    dt_ov, dr_ov, ddr_ov, _, _, _, _, _ = _run_skirt(1.0, True)
    assert dr_sk1 < 48.0 and ddr_sk1 < 22.0 and dt_sk1 < 0.24, f"Skirt whip spike: dt={dt_sk1:.3f} dr={dr_sk1:.1f} ddr={ddr_sk1:.1f}"
    assert abs(dr_sk1 - dr_skm) < 5.0 and abs(dt_sk1 - dt_skm) < 0.015, (
        f"MMD 0.08 scale invariance broken: 1.0=({dt_sk1:.4f},{dr_sk1:.1f}) vs 0.08=({dt_skm:.4f},{dr_skm:.1f})"
    )
    assert dr_lp < 12.0 and dt_lp < 0.04, f"Timeline loop wrap jumped: dt={dt_lp:.3f} dr={dr_lp:.1f}"
    assert dr_fd_pf < 35.0 and dt_fd_pf < 0.15, f"Drop-frame per-frame rate spiked: dt/f={dt_fd_pf:.3f} dr/f={dr_fd_pf:.1f}"
    assert rest_ang_fd > 2.0, f"Drop-frame df>=6 snapped back to rest pose (flicker regression): rest_ang={rest_ang_fd:.2f}deg"
    assert dr_ov < 55.0 and ddr_ov < 30.0 and dt_ov < 0.28, f"Collider overlap exploded: dt={dt_ov:.3f} dr={dr_ov:.1f} ddr={ddr_ov:.1f}"

    # 8d. Automatic ROOT_FOLLOW & explicit DAMPED_TRACK_ONLY root bone follow
    sc_df, arm_df, hdf = _build_5bone_hair()
    payload_df, _ = ub.collect_armature_rbsb(bpy.context, arm_df, include_vanilla=True, pose_source="INITIAL")
    bn_df = {i: b["name"] for i, b in enumerate(payload_df["skeleton"]["bones"])}
    root_drv_auto = next((d for d in payload_df["boneDrivers"] if bn_df.get(d["boneIndex"]) == "Hair_01"), None)
    assert root_drv_auto is not None and root_drv_auto["mode"] == "DAMPED_TRACK_ONLY", (
        f"build_chain root Hair_01 missing DAMPED_TRACK_ONLY driver: {root_drv_auto}"
    )
    sc_df.rbs_settings.solver_backend = "XPBD_GPU"
    anc0 = gs._ACTIVE_SESSION.last_pos[0].copy()
    dt_df, dr_df, _ = _measure_chain_continuity(arm_df, hdf, range(1, 13))
    anc_drift = float(np.linalg.norm(gs._ACTIVE_SESSION.last_pos[0] - anc0))
    assert dr_df < 1.5 and dt_df < 0.003 and anc_drift < 0.002, (
        f"Auto DAMPED_TRACK_ONLY feedback loop detected: dr={dr_df:.2f} dt={dt_df:.4f} anc_drift={anc_drift:.4f}"
    )
    sc_df.rbs_settings.solver_backend = "BULLET_CPU"

    # Bent-forward pose: root bone Hair_01 must visibly droop & follow_strength hot-reload must be monotonic
    sc_db, arm_db, hdb = _build_5bone_hair()
    ph_db = arm_db.pose.bones["Head"]
    ph_db.rotation_mode = "QUATERNION"
    ph_db.rotation_quaternion = Euler((math.radians(90.0), 0.0, 0.0)).to_quaternion()
    bpy.context.view_layer.update()
    bridge_e2e._select_pose_bones(arm_db, ["Hair_01"])
    sc_db.rbs_settings.linear_damping = 0.40
    sc_db.rbs_settings.angular_damping = 0.45
    sc_db.rbs_settings.spring_stiffness = 12.0
    sc_db.rbs_settings.spring_damping = 8.0
    sc_db.rbs_settings.angular_spring_scale = 0.005
    sc_db.rbs_settings.max_swing_angle = math.radians(85.0)
    sc_db.rbs_settings.follow_strength = 0.45
    assert bpy.ops.rbs.apply_chain_settings() == {"FINISHED"}
    sc_db.rbs_settings.solver_backend = "XPBD_GPU"
    for _ in range(45):
        gs._ACTIVE_SESSION.step_once(sc_db, 1.0 / 30.0)
    q45 = arm_db.pose.bones["Hair_01"].rotation_quaternion.normalized()
    ang_45 = math.degrees(2.0 * math.acos(min(1.0, abs(q45.w))))
    sc_db.rbs_settings.follow_strength = 0.85
    assert bpy.ops.rbs.apply_chain_settings() == {"FINISHED"}
    q85 = arm_db.pose.bones["Hair_01"].rotation_quaternion.normalized()
    ang_85 = math.degrees(2.0 * math.acos(min(1.0, abs(q85.w))))
    assert ang_45 > 1.2, f"Root bone Hair_01 did not droop with follow=0.45: {ang_45:.2f}deg"
    assert ang_85 > ang_45 * 1.4, f"follow_strength hot-reload not monotonic: ang_45={ang_45:.2f} ang_85={ang_85:.2f}"
    sc_db.rbs_settings.solver_backend = "BULLET_CPU"

    # Explicit create_damped_follow() static stability check
    sc_df2, arm_df2, hdf2 = _build_5bone_hair()
    bridge_e2e._select_pose_bones(arm_df2, ["Hair_01"])
    assert bpy.ops.rbs.create_damped_follow() == {"FINISHED"}
    sc_df2.rbs_settings.solver_backend = "XPBD_GPU"
    anc0_2 = gs._ACTIVE_SESSION.last_pos[0].copy()
    dt_df2, dr_df2, _ = _measure_chain_continuity(arm_df2, hdf2, range(1, 13))
    anc_drift2 = float(np.linalg.norm(gs._ACTIVE_SESSION.last_pos[0] - anc0_2))
    assert dr_df2 < 1.5 and dt_df2 < 0.003 and anc_drift2 < 0.002, (
        f"DAMPED_TRACK_ONLY feedback loop detected: dr={dr_df2:.2f} dt={dt_df2:.4f} anc_drift={anc_drift2:.4f}"
    )
    sc_df2.rbs_settings.solver_backend = "BULLET_CPU"

    # 8e. Constant/static F-Curves on driven bones auto-mute to unlock single-pass GPU playback, then restore cleanly
    sc_fc, arm_fc, hfc = _build_5bone_hair()
    for bn in hfc[1:]:
        pb_fc = arm_fc.pose.bones[bn]
        pb_fc.rotation_mode = "QUATERNION"
        pb_fc.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb_fc.keyframe_insert("rotation_quaternion", frame=1)
        pb_fc.keyframe_insert("rotation_quaternion", frame=15)
    sc_fc.frame_set(1)
    sc_fc.rbs_settings.solver_backend = "XPBD_GPU"
    ses_fc = gs._ACTIVE_SESSION
    assert ses_fc.has_keyed_driven_bones is False, "Constant F-Curves should NOT disable single-pass playback!"
    assert len(ses_fc.muted_fcurves) >= 16, f"Expected >=16 muted constant F-Curves, got {len(ses_fc.muted_fcurves)}"
    sc_fc.rbs_settings.solver_backend = "BULLET_CPU"
    fcs_restored = gs._get_action_fcurves(arm_fc.animation_data.action, arm_fc)
    for dp_r, idx_r, _orig_r in [(f'pose.bones["{bn}"].rotation_quaternion', c, False) for bn in hfc[1:] for c in range(4)]:
        fc_r = fcs_restored.find(dp_r, index=idx_r)
        assert fc_r is not None and fc_r.mute is False, f"F-Curve not restored after GPU preview stop: {dp_r}[{idx_r}]"

    # Truly animated curve on a driven bone MUST stay unmuted and keep has_keyed_driven_bones=True
    pb_an = arm_fc.pose.bones[hfc[1]]
    sc_fc.frame_set(10)
    pb_an.rotation_quaternion = Euler((math.radians(30.0), 0.0, 0.0)).to_quaternion()
    pb_an.keyframe_insert("rotation_quaternion", frame=10)
    sc_fc.frame_set(1)
    sc_fc.rbs_settings.solver_backend = "XPBD_GPU"
    assert gs._ACTIVE_SESSION.has_keyed_driven_bones is True, "Truly animated driven bone curve must disable single-pass!"
    sc_fc.rbs_settings.solver_backend = "BULLET_CPU"

    # 9. Two-bone distance limit: Bullet CPU + XPBD GPU parity + live preview hot-update + bake + DISTANCE_ANCHOR
    def _build_two_skirt_chains(arm_scale=1.0):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sc_d = bpy.context.scene
        sc_d.render.fps = 30
        sc_d.frame_start = 1
        sc_d.frame_end = 40
        ad_d = bpy.data.armatures.new("DistArm")
        ao_d = bpy.data.objects.new("DistArm", ad_d)
        sc_d.collection.objects.link(ao_d)
        ao_d.scale = Vector((arm_scale, arm_scale, arm_scale))
        bpy.context.view_layer.objects.active = ao_d
        ao_d.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        eb_d = ad_d.edit_bones
        hip_d = eb_d.new("Hip")
        hip_d.head = Vector((0.0, 0.0, 1.5)) / arm_scale
        hip_d.tail = Vector((0.0, 0.0, 1.2)) / arm_scale
        chain_names = []
        for side, sx in (("L", -0.10), ("R", 0.10)):
            root_b = eb_d.new(f"Root_{side}")
            root_b.head = Vector((sx, 0.0, 1.2)) / arm_scale
            root_b.tail = Vector((sx, 0.0, 1.0)) / arm_scale
            root_b.parent = hip_d
            root_b.use_connect = False
            par = root_b
            names_s = [root_b.name]
            for seg in range(3):
                bn = eb_d.new(f"Strand_{side}_{seg + 1}")
                bn.head = Vector((sx, 0.0, 1.0 - seg * 0.2)) / arm_scale
                bn.tail = Vector((sx, 0.0, 0.8 - seg * 0.2)) / arm_scale
                bn.parent = par
                bn.use_connect = True
                par = bn
                names_s.append(bn.name)
            chain_names.append(names_s)
        bpy.ops.object.mode_set(mode="POSE")
        for names_s in chain_names:
            bridge_e2e._select_pose_bones(ao_d, names_s)
            assert bpy.ops.rbs.build_chain() == {"FINISHED"}
        # Animate roots pulling apart from 0.20m to 0.70m (> 3x initial distance!)
        for side, sign in (("L", -1.0), ("R", 1.0)):
            pr = ao_d.pose.bones[f"Root_{side}"]
            pr.location = Vector((0.0, 0.0, 0.0))
            pr.keyframe_insert("location", frame=1)
            pr.location = Vector((sign * 0.25 / arm_scale, 0.0, 0.0))
            pr.keyframe_insert("location", frame=25)
        sc_d.frame_set(1)
        bpy.context.view_layer.update()
        return sc_d, ao_d, chain_names

    # 9a. Selecting TWO CHAIN ROOTS (Root_L, Root_R) in CHAIN_NUMBER mode auto-pairs all 3 child segments!
    sc_d, ao_d, _ = _build_two_skirt_chains(1.0)
    sc_d.rbs_settings.distance_limit_multiplier = 1.2
    sc_d.rbs_settings.distance_limit_match_mode = "CHAIN_NUMBER"
    bridge_e2e._select_pose_bones(ao_d, ["Root_L", "Root_R"])
    assert bpy.ops.rbs.add_distance_limit() == {"FINISHED"}
    from RigidBodySimulation.modules import core as core_mod
    dlims = core_mod._armature_distance_limits_cached(ao_d)
    assert len(dlims) == 3, f"Expected 3 auto-matched distance limits from roots, got {len(dlims)}"

    # Reversed selection update in SELECTED_PAIR mode must update in-place without duplicating entries and keep original d0
    d0_orig = dlims[0][4]
    sc_d.rbs_settings.distance_limit_match_mode = "SELECTED_PAIR"
    sc_d.rbs_settings.distance_limit_multiplier = 1.2
    bridge_e2e._select_pose_bones(ao_d, ["Strand_R_1", "Strand_L_1"])
    assert bpy.ops.rbs.add_distance_limit() == {"FINISHED"}
    dlims_after = core_mod._armature_distance_limits_cached(ao_d)
    assert len(dlims_after) == 3 and abs(dlims_after[0][4] - d0_orig) < 1e-5

    # Validate .rbsb payload has zero errors and zero leaked DISTANCE_LINK bodies
    dl_payload, dl_issues = ub.collect_armature_rbsb(bpy.context, ao_d, include_vanilla=True, pose_source="INITIAL")
    dl_errors = [i for i in dl_issues if i["level"] == "ERROR"]
    assert not dl_errors, f"Distance-limit .rbsb errors: {dl_errors}"
    assert not any("DIST_LINK" in b["name"] for b in dl_payload["bodies"]), "DISTANCE_LINK leaked into .rbsb bodies!"
    assert len(dl_payload["auxiliaryConstraints"]["distanceLimits"]) == 3

    # Real GPU vs NumPy parity on the RBS chain + distance limits
    dl_prob = gs.build_problem_from_rbsb(dl_payload)
    s_np = gs.NumpyXpbdSolver(dl_prob)
    s_gp = gs.create_xpbd_solver(dl_prob, prefer_gpu=True)
    for _ in range(10):
        s_np.step(1.0 / 30.0, substeps=10)
        s_gp.step(1.0 / 30.0, substeps=10)
    p_np, _ = s_np.read_poses()
    p_gp, _ = s_gp.read_poses()
    dl_parity_err = float(np.max(np.abs(p_np - p_gp)))
    assert dl_parity_err < 1e-3, f"Distance-limit GPU/NumPy parity mismatch: {dl_parity_err:.6f}"
    s_np.dispose()
    s_gp.dispose()

    # Check Bullet CPU max separation between Strand_L_3 and Strand_R_3 midpoints
    d_max_expect = d0_orig * 1.2
    b_l3 = bpy.data.objects["RBS_BODY_DistArm_Strand_L_3"]
    b_r3 = bpy.data.objects["RBS_BODY_DistArm_Strand_R_3"]
    sc_d.rbs_settings.solver_backend = "BULLET_CPU"
    max_bullet_dist = 0.0
    for f in range(1, 31):
        sc_d.frame_set(f)
        dg_d = bpy.context.evaluated_depsgraph_get()
        p1 = b_l3.evaluated_get(dg_d).matrix_world.translation
        p2 = b_r3.evaluated_get(dg_d).matrix_world.translation
        max_bullet_dist = max(max_bullet_dist, float((p1 - p2).length))
    assert max_bullet_dist <= d_max_expect * 1.04, (
        f"Bullet CPU exceeded distance limit: {max_bullet_dist:.4f} > {d_max_expect:.4f}"
    )

    # Check XPBD GPU live preview + hot-update on multiplier change
    sc_d.frame_set(1)
    bpy.ops.rbs.reset_body_positions()
    sc_d.rbs_settings.solver_backend = "XPBD_GPU"
    assert gs._ACTIVE_SESSION is not None and len(gs._ACTIVE_SESSION.overlay_dist_body_ids) == 6
    max_gpu_dist = 0.0
    body_id_l3 = next(b["id"] for b in gs._ACTIVE_SESSION.payload["bodies"] if b["name"] == b_l3.name)
    body_id_r3 = next(b["id"] for b in gs._ACTIVE_SESSION.payload["bodies"] if b["name"] == b_r3.name)
    for f in range(1, 31):
        sc_d.frame_set(f)
        pos_s = gs._ACTIVE_SESSION.last_pos
        max_gpu_dist = max(max_gpu_dist, float(np.linalg.norm(pos_s[body_id_l3] - pos_s[body_id_r3])))
    assert max_gpu_dist <= d_max_expect * 1.04, (
        f"XPBD GPU exceeded distance limit: {max_gpu_dist:.4f} > {d_max_expect:.4f}"
    )

    # Hot-update distance limit while XPBD_GPU is live: tighten Strand_L_3 <-> Strand_R_3 to 1.0x
    sc_d.frame_set(1)
    sc_d.rbs_settings.distance_limit_multiplier = 1.0
    bridge_e2e._select_pose_bones(ao_d, ["Strand_L_3", "Strand_R_3"])
    assert bpy.ops.rbs.add_distance_limit() == {"FINISHED"}
    max_gpu_tight = 0.0
    for f in range(1, 31):
        sc_d.frame_set(f)
        pos_s = gs._ACTIVE_SESSION.last_pos
        max_gpu_tight = max(max_gpu_tight, float(np.linalg.norm(pos_s[body_id_l3] - pos_s[body_id_r3])))
    assert max_gpu_tight <= d0_orig * 1.04, (
        f"Live GPU hot-update failed to tighten to 1.0x: {max_gpu_tight:.4f} > {d0_orig:.4f}"
    )
    sc_d.rbs_settings.solver_backend = "BULLET_CPU"

    # 9b. BODY <-> unsimulated bone (DISTANCE_ANCHOR) + GPU bake + remove
    sc_u, ao_u, _ = _build_two_skirt_chains(1.0)
    sc_u.rbs_settings.distance_limit_multiplier = 1.15
    sc_u.rbs_settings.distance_limit_match_mode = "SELECTED_PAIR"
    bridge_e2e._select_pose_bones(ao_u, ["Strand_L_2", "Hip"])
    assert bpy.ops.rbs.add_distance_limit() == {"FINISHED"}
    settings_u = sc_u.rbs_settings
    settings_u.solver_backend = "XPBD_GPU"
    settings_u.bake_frame_start = 1
    settings_u.bake_frame_end = 10
    settings_u.bake_preroll_frames = 0
    settings_u.frames_bake_step = 1
    assert bpy.ops.rbs.bake_cache() == {"FINISHED"}
    info_u = gs.gpu_bake_cache_info(bpy.context)
    assert (info_u["frame_start"], info_u["frame_end"]) == (1, 10)
    assert isinstance(info_u["bones"], tuple) and "Strand_L_2" in info_u["bones"]
    assert gpu_cache.is_playing(sc_u)
    assert bpy.ops.rbs.bake_to_frames() == {"FINISHED"}
    assert not gpu_cache.is_playing(sc_u)
    action_u = ao_u.animation_data.action
    curves_u = gs._get_action_fcurves(action_u, ao_u)
    for name in info_u["bones"]:
        path_u = ao_u.pose.bones[name].path_from_id() + ".rotation_quaternion"
        for channel in range(4):
            curve = curves_u.find(path_u, index=channel)
            assert curve is not None
            assert tuple(key.co.x for key in curve.keyframe_points) == tuple(range(1, 11))
    assert bpy.ops.rbs.delete_frames_bake() == {"FINISHED"}
    assert bpy.ops.rbs.delete_bake() == {"FINISHED"}
    assert gs.gpu_bake_cache_info(bpy.context) is None
    settings_u.solver_backend = "BULLET_CPU"
    bridge_e2e._select_pose_bones(ao_u, ["Strand_L_2", "Hip"])
    assert bpy.ops.rbs.remove_distance_limit_selected() == {"FINISHED"}
    assert len(core_mod._armature_distance_limits_cached(ao_u)) == 0

    # 9c. Multi-chain 4-root skirt ring (scrambled selection) with CHAIN_NUMBER + close_loop & symmetric remove
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc_r = bpy.context.scene
    ad_r = bpy.data.armatures.new("RingArm")
    ao_r = bpy.data.objects.new("RingArm", ad_r)
    sc_r.collection.objects.link(ao_r)
    bpy.context.view_layer.objects.active = ao_r
    ao_r.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb_r = ad_r.edit_bones
    hip_r = eb_r.new("Hip")
    hip_r.head = Vector((0.0, 0.0, 1.5))
    hip_r.tail = Vector((0.0, 0.0, 1.2))
    ring_roots = []
    ring_chains = []
    for ci in range(4):
        ang = ci * (math.pi * 0.5)
        rx, ry = 0.2 * math.cos(ang), 0.2 * math.sin(ang)
        rb = eb_r.new(f"Ring_{ci + 1}")
        rb.head = Vector((rx, ry, 1.2))
        rb.tail = Vector((rx, ry, 1.0))
        rb.parent = hip_r
        rb.use_connect = False
        par = rb
        ns = [rb.name]
        for seg in range(2):
            bn = eb_r.new(f"Ring_{ci + 1}_{seg + 1}")
            bn.head = Vector((rx, ry, 1.0 - seg * 0.2))
            bn.tail = Vector((rx, ry, 0.8 - seg * 0.2))
            bn.parent = par
            bn.use_connect = True
            par = bn
            ns.append(bn.name)
        ring_roots.append(rb.name)
        ring_chains.append(ns)
    bpy.ops.object.mode_set(mode="POSE")
    for ns in ring_chains:
        bridge_e2e._select_pose_bones(ao_r, ns)
        assert bpy.ops.rbs.build_chain() == {"FINISHED"}
    sc_r.rbs_settings.distance_limit_match_mode = "CHAIN_NUMBER"
    sc_r.rbs_settings.distance_limit_close_loop = True
    sc_r.rbs_settings.distance_limit_multiplier = 1.25
    # Select in scrambled order: Ring_3, Ring_1, Ring_4, Ring_2
    bridge_e2e._select_pose_bones(ao_r, ["Ring_3", "Ring_1", "Ring_4", "Ring_2"])
    assert bpy.ops.rbs.add_distance_limit() == {"FINISHED"}
    rlims = core_mod._armature_distance_limits_cached(ao_r)
    assert len(rlims) == 8, f"Expected 4 chain pairs x 2 segments = 8 limits, got {len(rlims)}"
    # Verify loop edge Ring_1_1 <-> Ring_4_1 exists
    r_pairs = {tuple(sorted((x[1], x[2]))) for x in rlims}
    assert ("Ring_1_1", "Ring_4_1") in r_pairs and ("Ring_1_2", "Ring_4_2") in r_pairs
    # Selecting 2 adjacent roots in CHAIN_NUMBER mode removes only the 2 limits between them
    bridge_e2e._select_pose_bones(ao_r, ["Ring_1", "Ring_2"])
    assert bpy.ops.rbs.remove_distance_limit_selected() == {"FINISHED"}
    assert len(core_mod._armature_distance_limits_cached(ao_r)) == 6

    # 9d. Offset-numbered chains: CHAIN_NUMBER pairs by digit (2 pairs), CHAIN_ORDER pairs by ordinal (2 pairs shifted)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc_o = bpy.context.scene
    ad_o = bpy.data.armatures.new("OffArm")
    ao_o = bpy.data.objects.new("OffArm", ad_o)
    sc_o.collection.objects.link(ao_o)
    bpy.context.view_layer.objects.active = ao_o
    ao_o.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb_o = ad_o.edit_bones
    hip_o = eb_o.new("Hip")
    hip_o.head = Vector((0.0, 0.0, 1.5))
    hip_o.tail = Vector((0.0, 0.0, 1.2))
    for prefix, x, segs in (("OffA", -0.1, (2, 3)), ("OffB", 0.1, (1, 2, 3))):
        rb = eb_o.new(f"Root_{prefix}")
        rb.head = Vector((x, 0.0, 1.2))
        rb.tail = Vector((x, 0.0, 1.0))
        rb.parent = hip_o
        rb.use_connect = False
        par = rb
        for i, sn in enumerate(segs):
            bn = eb_o.new(f"{prefix}_{sn}")
            bn.head = Vector((x, 0.0, 1.0 - i * 0.2))
            bn.tail = Vector((x, 0.0, 0.8 - i * 0.2))
            bn.parent = par
            bn.use_connect = True
            par = bn
    bpy.ops.object.mode_set(mode="POSE")
    bridge_e2e._select_pose_bones(ao_o, ["Root_OffA", "OffA_2", "OffA_3"])
    assert bpy.ops.rbs.build_chain() == {"FINISHED"}
    bridge_e2e._select_pose_bones(ao_o, ["Root_OffB", "OffB_1", "OffB_2", "OffB_3"])
    assert bpy.ops.rbs.build_chain() == {"FINISHED"}
    sc_o.rbs_settings.distance_limit_match_mode = "CHAIN_NUMBER"
    sc_o.rbs_settings.distance_limit_close_loop = False
    bridge_e2e._select_pose_bones(ao_o, ["Root_OffA", "Root_OffB"])
    assert bpy.ops.rbs.add_distance_limit() == {"FINISHED"}
    o_num = {tuple(sorted((x[1], x[2]))) for x in core_mod._armature_distance_limits_cached(ao_o)}
    assert o_num == {("OffA_2", "OffB_2"), ("OffA_3", "OffB_3")}, f"Unexpected CHAIN_NUMBER pairs: {o_num}"
    assert bpy.ops.rbs.remove_all_distance_limits() == {"FINISHED"}
    sc_o.rbs_settings.distance_limit_match_mode = "CHAIN_ORDER"
    bridge_e2e._select_pose_bones(ao_o, ["Root_OffA", "Root_OffB"])
    assert bpy.ops.rbs.add_distance_limit() == {"FINISHED"}
    o_ord = {tuple(sorted((x[1], x[2]))) for x in core_mod._armature_distance_limits_cached(ao_o)}
    assert o_ord == {("OffA_2", "OffB_1"), ("OffA_3", "OffB_2")}, f"Unexpected CHAIN_ORDER pairs: {o_ord}"

    # 9e. Spatial nearest-neighbor 8-chain elliptical skirt (non-numeric names, scrambled selection) + error cleanup
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc_e = bpy.context.scene
    ad_e = bpy.data.armatures.new("EllipseSkirt")
    ao_e = bpy.data.objects.new("EllipseSkirt", ad_e)
    sc_e.collection.objects.link(ao_e)
    bpy.context.view_layer.objects.active = ao_e
    ao_e.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb_e = ad_e.edit_bones
    hip_e = eb_e.new("Hip")
    hip_e.head = Vector((0.0, 0.0, 1.5))
    hip_e.tail = Vector((0.0, 0.0, 1.2))
    ell_names = ["Front", "FrontL", "SideL", "BackL", "Back", "BackR", "SideR", "FrontR"]
    ell_roots = []
    ell_chains = []
    for ci, ename in enumerate(ell_names):
        ang = ci * (math.pi / 4.0)
        rx, ry = 0.36 * math.cos(ang), 0.20 * math.sin(ang)
        rb = eb_e.new(f"Skirt_{ename}")
        rb.head = Vector((rx, ry, 1.2))
        rb.tail = Vector((rx, ry, 1.0))
        rb.parent = hip_e
        rb.use_connect = False
        par = rb
        ns = [rb.name]
        for seg in range(2):
            bn = eb_e.new(f"Skirt_{ename}_seg{seg + 1}")
            bn.head = Vector((rx, ry, 1.0 - seg * 0.2))
            bn.tail = Vector((rx, ry, 0.8 - seg * 0.2))
            bn.parent = par
            bn.use_connect = True
            par = bn
            ns.append(bn.name)
        ell_roots.append(rb.name)
        ell_chains.append(ns)
    bpy.ops.object.mode_set(mode="POSE")
    for ns in ell_chains:
        bridge_e2e._select_pose_bones(ao_e, ns)
        assert bpy.ops.rbs.build_chain() == {"FINISHED"}
    sc_e.rbs_settings.distance_limit_match_mode = "CHAIN_NEAREST"
    sc_e.rbs_settings.distance_limit_neighbor_count = 2
    sc_e.rbs_settings.distance_limit_multiplier = 1.2
    scrambled_roots = [ell_roots[i] for i in (5, 0, 7, 2, 4, 1, 6, 3)]
    bridge_e2e._select_pose_bones(ao_e, scrambled_roots)
    assert bpy.ops.rbs.add_distance_limit() == {"FINISHED"}
    elims = core_mod._armature_distance_limits_cached(ao_e)
    assert len(elims) == 16, f"Expected 8 adjacent ellipse edges x 2 segs = 16 limits, got {len(elims)}"
    expected_adj = {tuple(sorted((ell_names[i], ell_names[(i + 1) % 8]))) for i in range(8)}
    for _did, ba, bb, _m, _d0, _dm, _mm, _dmin in elims:
        ca_name = ba.split("_")[1]
        cb_name = bb.split("_")[1]
        assert tuple(sorted((ca_name, cb_name))) in expected_adj, f"Unexpected non-adjacent link: {ba} <-> {bb}"
    # Verify GPU live preview runs cleanly on the 8-chain elliptical skirt ring
    sc_e.rbs_settings.solver_backend = "XPBD_GPU"
    assert gs._ACTIVE_SESSION is not None and len(gs._ACTIVE_SESSION.overlay_dist_body_ids) == 32
    sc_e.frame_set(2)
    sc_e.frame_set(3)
    sc_e.rbs_settings.solver_backend = "BULLET_CPU"
    # Verify error-correction workflow: click-select pair, delete pair, re-add with new multiplier
    sample_ba, sample_bb = elims[0][1], elims[0][2]
    assert bpy.ops.rbs.select_distance_limit_bones(bone_a=sample_ba, bone_b=sample_bb) == {"FINISHED"}
    sel_after = set(core_mod._selected_bone_names(bpy.context, ao_e))
    assert sel_after == {sample_ba, sample_bb}, f"Expected exact pair selected, got {sel_after}"
    bridge_e2e._select_pose_bones(ao_e, ["Skirt_Front", "Skirt_FrontL"])
    assert bpy.ops.rbs.remove_distance_limit_selected() == {"FINISHED"}
    assert len(core_mod._armature_distance_limits_cached(ao_e)) == 14
    sc_e.rbs_settings.distance_limit_multiplier = 1.5
    bridge_e2e._select_pose_bones(ao_e, ["Skirt_Front", "Skirt_FrontL"])
    assert bpy.ops.rbs.add_distance_limit() == {"FINISHED"}
    elims_re = core_mod._armature_distance_limits_cached(ao_e)
    assert len(elims_re) == 16
    re_added = [e for e in elims_re if {e[1].split("_")[1], e[2].split("_")[1]} == {"Front", "FrontL"}]
    assert len(re_added) == 2 and all(abs(e[3] - 1.5) < 1e-4 for e in re_added)

    # 9d. Minimum distance limit (compression anti-overlap): Bullet CPU + XPBD GPU parity + live hot-update
    sc_c, ao_c, _ = _build_two_skirt_chains(1.0)
    # Override animation to push roots INWARD from 0.20m to 0.02m (0.1x initial distance!)
    for side, sign in (("L", 1.0), ("R", -1.0)):
        pr = ao_c.pose.bones[f"Root_{side}"]
        pr.animation_data_clear() if hasattr(pr, "animation_data_clear") else None
        pr.location = Vector((0.0, 0.0, 0.0))
        pr.keyframe_insert("location", frame=1)
        pr.location = Vector((sign * 0.09, 0.0, 0.0))
        pr.keyframe_insert("location", frame=25)
    sc_c.frame_set(1)
    bpy.context.view_layer.update()
    sc_c.rbs_settings.distance_limit_match_mode = "CHAIN_NUMBER"
    sc_c.rbs_settings.distance_limit_multiplier = 1.20
    sc_c.rbs_settings.distance_limit_min_multiplier = 0.50
    bridge_e2e._select_pose_bones(ao_c, ["Root_L", "Root_R"])
    assert bpy.ops.rbs.add_distance_limit() == {"FINISHED"}
    clims = core_mod._armature_distance_limits_cached(ao_c)
    assert len(clims) == 3
    d0_c = clims[0][4]
    dmin_expect = d0_c * 0.50
    assert abs(clims[0][6] - 0.50) < 1e-5 and abs(clims[0][7] - dmin_expect) < 1e-5

    c_payload, c_issues = ub.collect_armature_rbsb(bpy.context, ao_c, include_vanilla=True, pose_source="INITIAL")
    assert not [i for i in c_issues if i["level"] == "ERROR"]
    c_dl = c_payload["auxiliaryConstraints"]["distanceLimits"][0]
    assert abs(c_dl["minMultiplier"] - 0.50) < 1e-5 and abs(c_dl["minDistance"] - dmin_expect) < 1e-5
    assert c_dl.get("tailMinDistance", 0.0) > 0.0

    # Bullet CPU compression floor check
    bc_l3 = bpy.data.objects["RBS_BODY_DistArm_Strand_L_3"]
    bc_r3 = bpy.data.objects["RBS_BODY_DistArm_Strand_R_3"]
    sc_c.rbs_settings.solver_backend = "BULLET_CPU"
    min_bullet_dist = 999.0
    for f in range(1, 31):
        sc_c.frame_set(f)
        dg_c = bpy.context.evaluated_depsgraph_get()
        p1 = bc_l3.evaluated_get(dg_c).matrix_world.translation
        p2 = bc_r3.evaluated_get(dg_c).matrix_world.translation
        min_bullet_dist = min(min_bullet_dist, float((p1 - p2).length))
    assert min_bullet_dist >= dmin_expect * 0.94, (
        f"Bullet CPU violated min distance limit: {min_bullet_dist:.4f} < {dmin_expect:.4f}"
    )

    # XPBD GPU vs NumPy parity under active compression + live preview + hot-update 0.50 -> 0.80
    c_prob = gs.build_problem_from_rbsb(c_payload)
    # Drive bodies inward kinematically so min-distance impulse activates on both backends
    c_kin = c_prob.kin_target.reshape((c_prob.body_count, 4, 4)).copy()
    for i_b, b_rec in enumerate(c_payload["bodies"]):
        if b_rec["motionType"] != "DYNAMIC":
            c_kin[i_b, 2, 0] *= 0.1
    c_kin_flat = c_kin.reshape((-1, 4))
    sc_np = gs.NumpyXpbdSolver(c_prob)
    sc_gp = gs.create_xpbd_solver(c_prob, prefer_gpu=True)
    sc_np.update_kinematics(c_kin_flat)
    sc_gp.update_kinematics(c_kin_flat)
    for _ in range(15):
        sc_np.step(1.0 / 30.0, substeps=10)
        sc_gp.step(1.0 / 30.0, substeps=10)
    cp_np, _ = sc_np.read_poses()
    cp_gp, _ = sc_gp.read_poses()
    c_par_err = float(np.max(np.abs(cp_np - cp_gp)))
    assert c_par_err < 5e-3, f"Min-distance GPU/NumPy parity diverged: {c_par_err:.6f}"
    sc_np.dispose()
    sc_gp.dispose()

    sc_c.frame_set(1)
    bpy.ops.rbs.reset_body_positions()
    sc_c.rbs_settings.solver_backend = "XPBD_GPU"
    cid_l3 = next(b["id"] for b in gs._ACTIVE_SESSION.payload["bodies"] if b["name"] == bc_l3.name)
    cid_r3 = next(b["id"] for b in gs._ACTIVE_SESSION.payload["bodies"] if b["name"] == bc_r3.name)
    min_gpu_dist = 999.0
    for f in range(1, 31):
        sc_c.frame_set(f)
        pos_s = gs._ACTIVE_SESSION.last_pos
        min_gpu_dist = min(min_gpu_dist, float(np.linalg.norm(pos_s[cid_l3] - pos_s[cid_r3])))
    assert min_gpu_dist >= dmin_expect * 0.94, (
        f"XPBD GPU violated min distance limit: {min_gpu_dist:.4f} < {dmin_expect:.4f}"
    )

    sc_c.frame_set(1)
    sc_c.rbs_settings.distance_limit_match_mode = "SELECTED_PAIR"
    sc_c.rbs_settings.distance_limit_min_multiplier = 0.80
    bridge_e2e._select_pose_bones(ao_c, ["Strand_L_3", "Strand_R_3"])
    assert bpy.ops.rbs.add_distance_limit() == {"FINISHED"}
    min_gpu_wide = 999.0
    for f in range(1, 31):
        sc_c.frame_set(f)
        pos_s = gs._ACTIVE_SESSION.last_pos
        min_gpu_wide = min(min_gpu_wide, float(np.linalg.norm(pos_s[cid_l3] - pos_s[cid_r3])))
    assert min_gpu_wide >= d0_c * 0.80 * 0.94, (
        f"Live GPU hot-update failed to widen min limit to 0.80x: {min_gpu_wide:.4f} < {d0_c * 0.80:.4f}"
    )
    sc_c.rbs_settings.solver_backend = "BULLET_CPU"

    # 10. Dynamic body <-> dynamic body collision (GPU vs NumPy parity + layer filter)
    bb_payload = {
        "worldSettings": {"gravity": [0.0, 0.0, 0.0]},
        "bodies": [
            {
                "id": 0, "chainIndex": 0, "motionType": "DYNAMIC", "mass": 0.5,
                "shape": {"type": "BOX", "halfExtents": [0.02, 0.06, 0.02], "radius": 0.02, "margin": 0.0},
                "initialPosWorld": [0.0, 0.0, 1.0], "initialRotWorld": [1.0, 0.0, 0.0, 0.0],
                "linearDamping": 0.0, "angularDamping": 0.0,
                "collisionLayerMask": 1 << 19, "collisionCollideMask": 1 << 19,
            },
            {
                "id": 1, "chainIndex": 1, "motionType": "DYNAMIC", "mass": 0.5,
                "shape": {"type": "BOX", "halfExtents": [0.02, 0.06, 0.02], "radius": 0.02, "margin": 0.0},
                "initialPosWorld": [0.03, 0.0, 1.0], "initialRotWorld": [1.0, 0.0, 0.0, 0.0],
                "linearDamping": 0.0, "angularDamping": 0.0,
                "collisionLayerMask": 1 << 19, "collisionCollideMask": 1 << 19,
            },
        ],
        "colliders": [],
        "joints": [],
        "auxiliaryConstraints": {},
    }
    bb_prob = gs.build_problem_from_rbsb(bb_payload)
    assert bb_prob.has_body_collisions is True
    bb_np = gs.NumpyXpbdSolver(bb_prob)
    bb_gp = gs.create_xpbd_solver(bb_prob, prefer_gpu=True)
    for _ in range(6):
        bb_np.step(1.0 / 60.0, substeps=10, joint_damping=False)
        bb_gp.step(1.0 / 60.0, substeps=10, joint_damping=False)
    bb_pnp, _ = bb_np.read_poses()
    bb_pgp, _ = bb_gp.read_poses()
    bb_sep = float(bb_pgp[1, 0] - bb_pgp[0, 0])
    bb_par = float(np.max(np.abs(bb_pnp - bb_pgp)))
    assert bb_sep > 0.038, f"Dynamic bodies did not separate: {bb_sep:.4f}"
    assert bb_sep < 0.041, f"Overlap correction launched stationary bodies: {bb_sep:.4f}"
    assert bb_par < 1e-3, f"Body-body collision GPU/NumPy parity diverged: {bb_par:.6f}"
    bb_np.dispose()
    bb_gp.dispose()

    # 11. Smart Apply Mesh Modifiers (no-plugin shape-key protection + plugin detection)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc_m = bpy.context.scene
    ad_m = bpy.data.armatures.new("ModArm")
    ao_m = bpy.data.objects.new("ModArm", ad_m)
    sc_m.collection.objects.link(ao_m)
    bpy.context.view_layer.objects.active = ao_m
    ao_m.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bm = ad_m.edit_bones.new("Root")
    bm.head = Vector((0.0, 0.0, 0.0))
    bm.tail = Vector((0.0, 0.0, 1.0))
    bpy.ops.object.mode_set(mode="OBJECT")

    def _make_half_quad(name, with_sk=False):
        md = bpy.data.meshes.new(name)
        md.from_pydata([(0.1, 0.0, 0.0), (0.5, 0.0, 0.0), (0.5, 0.0, 0.5), (0.1, 0.0, 0.5)], [], [(0, 1, 2, 3)])
        mo = bpy.data.objects.new(name, md)
        sc_m.collection.objects.link(mo)
        mo.parent = ao_m
        mm = mo.modifiers.new("Mirror", "MIRROR")
        mm.use_axis[0] = True
        am = mo.modifiers.new("Armature", "ARMATURE")
        am.object = ao_m
        if with_sk:
            mo.shape_key_add(name="Basis", from_mix=False)
            sk_b = mo.shape_key_add(name="Blink", from_mix=False)
            sk_b.data[1].co.z += 0.2
        return mo

    mesh_nosk = _make_half_quad("NoSK", with_sk=False)
    mesh_sk = _make_half_quad("WithSK", with_sk=True)
    assert len(mesh_nosk.data.vertices) == 4 and len(mesh_sk.data.vertices) == 4
    bpy.context.view_layer.objects.active = ao_m
    assert bpy.ops.rbs.apply_mesh_modifiers(apply_no_sk_only_when_missing_plugin=True) == {"FINISHED"}
    assert len(mesh_nosk.data.vertices) == 8, "No-SK mesh MIRROR should be applied (4->8 verts)"
    assert [m.type for m in mesh_nosk.modifiers] == ["ARMATURE"], "ARMATURE modifier must be preserved on NoSK"
    assert len(mesh_sk.data.vertices) == 4, "SK mesh must be preserved untouched when plugin is missing"
    assert [m.type for m in mesh_sk.modifiers] == ["MIRROR", "ARMATURE"], "SK mesh modifiers must stay intact"
    assert len(mesh_sk.data.shape_keys.key_blocks) == 2, "Shape keys must stay intact"

    # 12. Full-addon UI icon + undefined-global audit + _draw_viewport_toolbar smoke test
    import ast
    import builtins
    import glob
    import importlib
    import os

    valid_icons = set(bpy.types.UILayout.bl_rna.functions["operator"].parameters["icon"].enum_items.keys())
    mod_dir = os.path.join(os.path.dirname(mod.__file__), "modules")
    builtin_names = set(dir(builtins))
    bad_icons = []
    undef_names = []

    def _collect_local_defs(node):
        names = set()
        for n in ast.walk(node):
            if isinstance(n, ast.arg):
                names.add(n.arg)
            elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
                names.add(n.id)
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if n is not node:
                    names.add(n.name)
            elif isinstance(n, ast.ExceptHandler) and n.name:
                names.add(n.name)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                for a in n.names:
                    names.add(a.asname or a.name.split(".")[0])
        return names

    for path in sorted(glob.glob(os.path.join(mod_dir, "*.py"))):
        mod_name = os.path.splitext(os.path.basename(path))[0]
        if mod_name == "__init__":
            continue
        submod = importlib.import_module(f"{mod.__name__}.modules.{mod_name}")
        mod_globals = set(vars(submod).keys()) | builtin_names
        with open(path, "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=path)

        for n in ast.walk(tree):
            if isinstance(n, ast.keyword) and n.arg == "icon":
                val = n.value
                candidates = []
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    candidates.append(val.value)
                elif isinstance(val, ast.IfExp):
                    for br in (val.body, val.orelse):
                        if isinstance(br, ast.Constant) and isinstance(br.value, str):
                            candidates.append(br.value)
                for c in candidates:
                    if c not in valid_icons:
                        bad_icons.append((mod_name, getattr(val, "lineno", 0), c))

        def _walk_scope(node, enclosing):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                local = enclosing | _collect_local_defs(node)
                for stmt in node.body:
                    _walk_scope(stmt, local)
                return
            if isinstance(node, ast.ClassDef):
                local = enclosing | {node.name}
                for stmt in node.body:
                    _walk_scope(stmt, local)
                return
            if isinstance(node, ast.Lambda):
                local = enclosing | {a.arg for a in node.args.args}
                _walk_scope(node.body, local)
                return
            if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                comp_local = set(enclosing)
                for g in node.generators:
                    _walk_scope(g.iter, comp_local)
                    for t in ast.walk(g.target):
                        if isinstance(t, ast.Name):
                            comp_local.add(t.id)
                    for cond in g.ifs:
                        _walk_scope(cond, comp_local)
                if isinstance(node, ast.DictComp):
                    _walk_scope(node.key, comp_local)
                    _walk_scope(node.value, comp_local)
                else:
                    _walk_scope(node.elt, comp_local)
                return
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if node.id not in enclosing and node.id not in mod_globals:
                    undef_names.append((mod_name, node.lineno, node.id))
                return
            for ch in ast.iter_child_nodes(node):
                _walk_scope(ch, enclosing)

        for stmt in tree.body:
            _walk_scope(stmt, set())

    assert bad_icons == [], f"Invalid UI icon names found: {sorted(set(bad_icons))}"
    assert undef_names == [], f"Undefined global names found: {sorted(set(undef_names))}"

    class _RecItem:
        pass

    class _RecLayout:
        def __init__(self, ops_log, props_log):
            self.ops_log = ops_log
            self.props_log = props_log
            self.enabled = True
            self.alert = False
            self.scale_x = 1.0
            self.alignment = "EXPAND"

        def _child(self):
            return _RecLayout(self.ops_log, self.props_log)

        def box(self, *a, **kw):
            return self._child()

        def column(self, *a, **kw):
            return self._child()

        def row(self, *a, **kw):
            return self._child()

        def split(self, *a, **kw):
            return self._child()

        def label(self, *a, **kw):
            return _RecItem()

        def separator(self, *a, **kw):
            return None

        def operator(self, op_id, *a, **kw):
            self.ops_log.append((op_id, self.enabled))
            return _RecItem()

        def prop(self, data, prop_name, *a, **kw):
            self.props_log.append((prop_name, self.enabled))
            return _RecItem()

    bpy.context.view_layer.update()
    panel_mod = importlib.import_module(f"{mod.__name__}.modules.panel")
    ops_log, props_log = [], []
    rec = _RecLayout(ops_log, props_log)
    panel_mod._draw_viewport_toolbar(rec, bpy.context, ao_m, sc_m.rbs_settings, False)
    emitted_ops = {op_id: en for op_id, en in ops_log}
    emitted_props = {p_name: en for p_name, en in props_log}
    for req_op in (
        "rbs.toggle_body_proxies",
        "rbs.toggle_colliders",
        "rbs.optimize_baked_preview",
        "rbs.apply_mesh_modifiers",
    ):
        assert req_op in emitted_ops, f"Toolbar missing operator {req_op}; got {ops_log}"
    assert "show_distance_limit_lines" in emitted_props, f"Toolbar missing lines toggle; got {props_log}"
    assert emitted_ops["rbs.apply_mesh_modifiers"] is True, "Apply Mods button must be enabled when MIRROR modifier exists"

    print(
        f"GPU_SOLVER_E2E_OK Blender={bpy.app.version_string} backend={('XPBD_GPU' if has_gpu else 'NUMPY_CPU')} "
        f"ff_err={ff_err:.5f}m parity=({parity_msg}) bench=({bench_msg}) baked_keys=15 "
        f"cont=(rest={dr_rest:.1f}d,f100={dr_nr:.1f}d,skirt={dr_sk1:.1f}d/mmd={dr_skm:.1f}d,ov={dr_ov:.1f}d,loop={dr_lp:.1f}d) "
        f"dist=(bullet={max_bullet_dist:.3f}/{d_max_expect:.3f}m,gpu={max_gpu_dist:.3f}/{d_max_expect:.3f}m,tight={max_gpu_tight:.3f}m,parity={dl_parity_err:.5f}) "
        f"mindist=(bullet={min_bullet_dist:.3f}/{dmin_expect:.3f}m,gpu={min_gpu_dist:.3f}/{dmin_expect:.3f}m,wide={min_gpu_wide:.3f}m,parity={c_par_err:.5f}) "
        f"bodycol=(sep={bb_sep:.4f}m,parity={bb_par:.5f})"
    )
    mod.unregister()


if __name__ == "__main__":
    main()
