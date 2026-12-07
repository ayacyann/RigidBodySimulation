"""Headless Blender 4.2 / 5.2 accuracy, parity & performance suite for gpu_solver.py.

On Blender 5.2 LTS (with ``gpu.init()``), compiles and runs ALL 6 GLSL RGBA32F
compute shaders on the real GPU and verifies:
  1. Free-fall analytical accuracy: z(t) = z0 - 0.5 * g * t^2 (< 1.5% error)
  2. Real GPU Compute vs NumPy CPU numerical parity on an RBS hair chain + capsule
  3. Capsule collider anti-tunneling & resting contact stability
  4. Multi-point Box-Ground contact stability (flat box settles level without NaN)
  5. 1,000 dynamic bodies x 10 substeps (Balanced) real GPU frame time benchmark
  6. Fast batch GPU Bake-to-Keyframes writing PoseBone quaternion F-Curves
  7. ``XPBD_GPU`` direct ``xpbdParams`` passthrough inside exported ``.rbsb``

On Blender 4.2 LTS ``--background`` (no ``gpu.init()``), automatically exercises
the identical NumPy fallback, legacy Action F-Curves, and ``.rbsb`` passthrough.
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
    is_52 = bpy.app.version >= (5, 0, 0)
    if is_52:
        assert has_gpu, "Expected native GPU compute support via gpu.init() on Blender 5.2+"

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

    # 7. Fast batch GPU Bake-to-Keyframes E2E + quaternion hemisphere & adjacent-frame smoothness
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
    assert bpy.ops.rbs.gpu_bake_to_frames() == {"FINISHED"}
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
        qv = np.array([float(fc_ch[c].keyframe_points[ki].co[1]) for c in range(4)], dtype=np.float64)
        qv /= max(float(np.linalg.norm(qv)), 1e-12)
        if prev_q is not None:
            raw_dot = float(np.dot(qv, prev_q))
            assert raw_dot >= -1e-4, f"Baked quaternion sign flip at key {ki}: dot={raw_dot:.4f}"
            drot = math.degrees(2.0 * math.acos(min(1.0, abs(raw_dot))))
            max_baked_drot = max(max_baked_drot, drot)
        prev_q = qv
    assert max_baked_drot < 18.0, f"Baked F-Curve jumped excessively: {max_baked_drot:.2f} deg/frame"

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

    # 8d. Explicit DAMPED_TRACK_ONLY root bone follow must not self-excite on static pose
    sc_df, arm_df, hdf = _build_5bone_hair()
    bridge_e2e._select_pose_bones(arm_df, ["Hair_01"])
    assert bpy.ops.rbs.create_damped_follow() == {"FINISHED"}
    sc_df.rbs_settings.solver_backend = "XPBD_GPU"
    anc0 = gs._ACTIVE_SESSION.last_pos[0].copy()
    dt_df, dr_df, _ = _measure_chain_continuity(arm_df, hdf, range(1, 13))
    anc_drift = float(np.linalg.norm(gs._ACTIVE_SESSION.last_pos[0] - anc0))
    assert dr_df < 1.5 and dt_df < 0.003 and anc_drift < 0.002, (
        f"DAMPED_TRACK_ONLY feedback loop detected: dr={dr_df:.2f} dt={dt_df:.4f} anc_drift={anc_drift:.4f}"
    )
    sc_df.rbs_settings.solver_backend = "BULLET_CPU"

    print(
        f"GPU_SOLVER_E2E_OK Blender={bpy.app.version_string} backend={('XPBD_GPU' if has_gpu else 'NUMPY_CPU')} "
        f"ff_err={ff_err:.5f}m parity=({parity_msg}) bench=({bench_msg}) baked_keys=15 "
        f"cont=(rest={dr_rest:.1f}d,f100={dr_nr:.1f}d,skirt={dr_sk1:.1f}d/mmd={dr_skm:.1f}d,ov={dr_ov:.1f}d,loop={dr_lp:.1f}d)"
    )
    mod.unregister()


if __name__ == "__main__":
    main()
