"""Pure-Python static invariants and release packaging tests (no Blender required)."""

from __future__ import annotations

import ast
import math
import sys
import tempfile
import tomllib
import unittest
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
MODULES_DIR = REPO_ROOT / "modules"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_release  # noqa: E402


class StaticInvariantTests(unittest.TestCase):
    def test_single_source_no_duplicate_version_dirs(self) -> None:
        self.assertFalse((REPO_ROOT / "4.2").exists(), "4.2 duplicate directory should be removed")
        self.assertFalse((REPO_ROOT / "5.2").exists(), "5.2 duplicate directory should be removed")

    def test_no_duplicate_bl_info_in_core(self) -> None:
        tree = ast.parse((MODULES_DIR / "core.py").read_text(encoding="utf-8"))
        assigns = [
            node for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "bl_info" for t in node.targets)
        ]
        self.assertEqual(assigns, [], "core.py must not shadow __init__.py bl_info")

    def test_no_global_ptcache_all_calls_in_bake(self) -> None:
        src = (MODULES_DIR / "bake.py").read_text(encoding="utf-8")
        self.assertNotIn("free_bake_all", src)
        self.assertNotIn("bake_all", src)

    def test_no_unreachable_code_after_return_in_modules(self) -> None:
        for py_file in sorted(MODULES_DIR.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                for attr in ("body", "orelse", "finalbody"):
                    stmts = getattr(node, attr, None)
                    if not isinstance(stmts, list):
                        continue
                    for idx, stmt in enumerate(stmts[:-1]):
                        if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                            self.fail(
                                f"Unreachable code in {py_file.name}:L{stmts[idx + 1].lineno}"
                            )

    def test_panel_exposes_previously_missing_operators(self) -> None:
        panel_src = (MODULES_DIR / "panel.py").read_text(encoding="utf-8")
        for op in (
            "rbs.remove_chain_selected",
            "rbs.reset_chain_defaults",
            "rbs.pick_chain_settings",
            "rbs.apply_chain_settings",
            "rbs.toggle_physics_mute",
            "rbs.export_chain_presets",
            "rbs.import_chain_presets",
            "rbs.sync_scene_frame_range",
            "rbs.validate_unity_bridge",
            "rbs.export_unity_bridge",
            "rbs.export_unity_physics_only",
            "rbs.unity_livelink_toggle",
            "rbs.unity_livelink_push_full",
            "rbs.unity_livelink_push_patch",
            "rbs.gpu_toggle_preview",
            "rbs.gpu_reset_state",
            "rbs.add_distance_limit",
            "rbs.remove_distance_limit_selected",
            "rbs.remove_distance_limit",
            "rbs.remove_all_distance_limits",
            "rbs.select_distance_limit_bones",
        ):
            self.assertIn(op, panel_src, f"Operator {op} missing from panel.py")

    def test_bake_panel_uses_shared_operator_entries(self) -> None:
        panel_src = (MODULES_DIR / "panel.py").read_text(encoding="utf-8")
        for operator in (
            "bake_cache", "delete_bake", "estimate_bake", "bake_to_frames",
            "delete_frames_bake", "delete_rigid_chain_frames", "delete_segment_chain_frames",
            "cleanup_chain_location_keys", "bake_cache_and_frames",
        ):
            self.assertEqual(panel_src.count(f'"rbs.{operator}"'), 1)
        for entry in ("rbs.gpu_bake_to_frames", "show_bullet_cache_in_gpu", "GPU 极速烘焙关键帧", "Bullet 缓存烘焙（备用）"):
            self.assertNotIn(entry, panel_src)
        for prop in ("frames_bake_scope", "frames_delete_scope", "frames_bake_step", "frames_bake_rotation_only", "frames_bake_new_action"):
            self.assertEqual(panel_src.count(f'"{prop}"'), 1)

        core_src = (MODULES_DIR / "core.py").read_text(encoding="utf-8")
        self.assertIn('("ALL_CHAINS",', core_src)
        self.assertNotIn('("ALL_ARMATURES",', core_src)

        frames_src = (MODULES_DIR / "frames.py").read_text(encoding="utf-8")
        registration_src = (MODULES_DIR / "registration.py").read_text(encoding="utf-8")
        self.assertIn('bl_idname = "rbs.delete_rigid_chain_frames"', frames_src)
        self.assertIn("AYARBS_OT_delete_rigid_chain_frames", registration_src)

    def test_shared_bake_panel_uses_the_cached_source_after_switches(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import Mock

        tree = ast.parse((MODULES_DIR / "panel.py").read_text(encoding="utf-8"))
        helpers = {"_draw_cache_box", "_draw_keyframe_bake_box"}
        tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in helpers]
        namespace = {"_ui_text": lambda context, zh, en: zh}
        exec(compile(tree, "panel.py", "exec"), namespace)
        settings = SimpleNamespace(
            frames_bake_running=False, bake_frame_seconds=0.0,
            show_frames_bake_options=False, frames_bake_status="",
        )
        context = SimpleNamespace(scene=SimpleNamespace(rigidbody_world=object()))
        for solver in ("BULLET_CPU", "XPBD_GPU"):
            settings.solver_backend = solver
            for source, label in (("BULLET_CPU", "Bullet"), ("XPBD_GPU", "XPBD")):
                data = dict(backend=source, playing=True, on_target=True, armature=None)
                for cache, matches, has_keys, expected in (
                    (None, False, False, False),
                    (data, False, False, False),
                    (dict(data, on_target=False), True, False, False),
                    (dict(data, playing=False), True, False, False),
                    (data, True, True, False),
                    (data, True, False, True),
                ):
                    with self.subTest(solver=solver, cache=cache, matches=matches, has_keys=has_keys):
                        parent = Mock()
                        namespace["_draw_cache_box"](parent, context, settings, cache, has_keys, False)
                        status = parent.box.return_value.label.call_args_list
                        self.assertEqual(len(status), 1)
                        if cache:
                            self.assertIn(label, status[0].kwargs["text"])
                        layout = Mock()
                        actions, chain_delete = Mock(), Mock()
                        layout.box.return_value.row.side_effect = (actions, chain_delete, Mock(), Mock())
                        write, delete = Mock(), Mock()
                        actions.row.side_effect = (write, delete)
                        namespace["_draw_keyframe_bake_box"](layout, context, settings, False, cache, has_keys, matches, True)
                        self.assertIs(write.enabled, expected)
                        self.assertIs(delete.enabled, has_keys)
                        self.assertEqual(delete.operator.call_args.args[0], "rbs.delete_frames_bake")
                        self.assertTrue(chain_delete.enabled)
                        self.assertEqual(chain_delete.operator.call_args.args[0], "rbs.delete_rigid_chain_frames")
                        self.assertIn("恢复物理", chain_delete.operator.call_args.kwargs["text"])

    def test_transient_properties_have_skip_save(self) -> None:
        src = (MODULES_DIR / "properties.py").read_text(encoding="utf-8")
        for prop in (
            "frames_bake_running",
            "frames_bake_progress",
            "frames_bake_status",
            "bake_estimate_signature",
            "unity_last_report_summary",
            "unity_last_report_errors",
            "unity_last_report_warnings",
            "unity_last_export_path",
            "unity_ll_active",
            "unity_ll_clients",
            "unity_ll_rev",
            "unity_ll_status",
            "gpu_preview_active",
            "gpu_active_backend",
            "gpu_perf_summary",
        ):
            idx = src.index(f"{prop}:")
            snippet = src[idx : idx + 260]
            self.assertIn("SKIP_SAVE", snippet, f"{prop} must specify SKIP_SAVE")

    def test_top_panel_exposes_live_solver_backend_selector(self) -> None:
        panel_src = (MODULES_DIR / "panel.py").read_text(encoding="utf-8")
        top_section = panel_src.split("class AYARBS_PT_panel")[1].split("class AYARBS_PT_solver")[0]
        self.assertIn('prop(settings, "solver_backend"', top_section)
        # Ensure solver_backend & reset_body_positions are never duplicated across panels
        self.assertEqual(panel_src.count('"solver_backend"'), 1, "solver_backend control should appear only once")
        self.assertEqual(panel_src.count('"rbs.reset_body_positions"'), 1, "reset_body_positions should not be duplicated")
        props_src = (MODULES_DIR / "properties.py").read_text(encoding="utf-8")
        self.assertNotIn("XPBD_CPU", props_src, "Slow XPBD (CPU) option must not be exposed in UI")

    def test_all_subpanel_labels_have_chinese_translations_and_unique_orders(self) -> None:
        tree = ast.parse((MODULES_DIR / "panel.py").read_text(encoding="utf-8"))
        core_src = (MODULES_DIR / "core.py").read_text(encoding="utf-8")
        orders = []
        for node in tree.body:
            if not isinstance(node, ast.ClassDef) or not node.name.startswith("AYARBS_PT_"):
                continue
            if node.name == "AYARBS_PT_panel":
                continue
            label = None
            order = None
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    if stmt.targets[0].id == "bl_label" and isinstance(stmt.value, ast.Constant):
                        label = stmt.value.value
                    elif stmt.targets[0].id == "bl_order" and isinstance(stmt.value, ast.Constant):
                        order = stmt.value.value
            self.assertIsNotNone(label, f"{node.name} missing bl_label")
            self.assertIsNotNone(order, f"{node.name} missing bl_order")
            self.assertIn(f'"{label}":', core_src, f"Sub-panel label '{label}' missing Chinese translation in core.py")
            orders.append(order)
        self.assertEqual(sorted(orders), list(range(len(orders))), f"bl_order must be contiguous 0..N-1, got {orders}")
        self.assertEqual(len(orders), 7, f"Expected 7 cohesive child panels, got {len(orders)}")

    def test_extension_translation_domain_never_bl_ext(self) -> None:
        src = (MODULES_DIR / "registration.py").read_text(encoding="utf-8")
        self.assertNotIn('__package__.split(".")[0]', src)
        self.assertIn("rsplit(\".\", 1)[0]", src)


class PureMathHelperTests(unittest.TestCase):
    def test_root_damping_factor_bounded_at_low_follow(self) -> None:
        def safe_factor(follow_strength: float) -> float:
            follow = max(min(float(follow_strength), 1.0), 0.05)
            return max(0.5, min(2.0, 1.0 / math.sqrt(follow)))

        for val in (0.0, 0.001, 0.01, 0.05, 0.25, 0.5, 1.0):
            factor = safe_factor(val)
            self.assertGreaterEqual(factor, 0.5)
            self.assertLessEqual(factor, 2.0)

    def test_build_release_verifies_one_blender_52_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            self.assertEqual(build_release.main(["--out-dir", str(out_dir), "--verify"]), 0)
            expected = out_dir / "RigidBodySimulation-2.0.7-Blender5.2-extension.zip"
            self.assertEqual(list(out_dir.glob("*.zip")), [expected])
            with zipfile.ZipFile(expected) as z:
                manifest = tomllib.loads(z.read("blender_manifest.toml").decode("utf-8"))
                self.assertEqual(manifest["version"], "2.0.7")
                self.assertEqual(manifest["blender_version_min"], "5.2.0")
                self.assertEqual(manifest["blender_version_max"], "5.3.0")
                for module in ("bake", "frames", "gpu_cache", "gpu_solver", "panel", "segments"):
                    self.assertIn(f"modules/{module}.py", z.namelist())
                self.assertIn("__init__.py", z.namelist())
                self.assertFalse(any(n.startswith(("images/", "tests/", "dist/")) for n in z.namelist()))
            first_build = expected.read_bytes()
            build_release.build(["5.2"], out_dir, verify=True)
            self.assertEqual(first_build, expected.read_bytes())

    def test_reject_other_blender_versions_and_nested_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            for targets in (["4.2"], ["5.3"], ["5.2", "4.2"]):
                with self.assertRaisesRegex(ValueError, "Only Blender 5.2"):
                    build_release.build(targets, Path(tmp))
            self.assertEqual(list(Path(tmp).iterdir()), [])
            extension, = build_release.build(["5.2"], Path(tmp))
            with zipfile.ZipFile(extension, "a") as z:
                z.write(REPO_ROOT / "blender_manifest.toml", "RigidBodySimulation/blender_manifest.toml")
            with self.assertRaisesRegex(ValueError, "Archive entries"):
                build_release.verify_archive(extension)


class UnityBridgePureHelperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location("rbs_unity_bridge_pure", MODULES_DIR / "unity_bridge.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cls.ub = mod

    def test_position_and_quaternion_conversions(self) -> None:
        ub = self.ub
        self.assertEqual(ub.blender_to_unity_pos((1.0, 2.0, 3.0), "GLTF_FRONT_MINUS_Y"), [-1.0, 3.0, -2.0])
        self.assertEqual(ub.blender_to_unity_pos((1.0, 2.0, 3.0), "SWAP_YZ"), [1.0, 3.0, 2.0])

        # +90 deg around +Z_B should map (1,0,0)_U -> (0,0,1)_U => q_y = -sin(45 deg)
        s = math.sqrt(0.5)
        q_u = ub.blender_to_unity_quat_xyzw((s, 0.0, 0.0, s), "GLTF_FRONT_MINUS_Y")
        for a, b in zip(q_u, (0.0, -s, 0.0, s)):
            self.assertAlmostEqual(a, b, places=6)

        # Verify Hamilton product q_u * i * q_u^-1 == +k
        qx, qy, qz, qw = q_u
        qi = ub.quat_mul_wxyz((qw, qx, qy, qz), (0.0, 1.0, 0.0, 0.0))
        res = ub.quat_mul_wxyz(qi, ub.quat_conj_wxyz((qw, qx, qy, qz)))
        self.assertAlmostEqual(res[1], 0.0, places=6)
        self.assertAlmostEqual(res[2], 0.0, places=6)
        self.assertAlmostEqual(res[3], 1.0, places=6)

    def test_capsule_z_to_y_canonicalization(self) -> None:
        ub = self.ub
        # In colliders.py, capsule object has Quat_X(-pi/2) applied relative to bone frame.
        s = math.sqrt(0.5)
        q_neg90x = (s, -s, 0.0, 0.0)
        canon = ub.canonicalize_capsule_quat_wxyz(q_neg90x)
        for a, b in zip(canon, (1.0, 0.0, 0.0, 0.0)):
            self.assertAlmostEqual(a, b, places=6)

    def test_collision_mask_20_bits(self) -> None:
        bits = [i == 19 for i in range(20)]
        self.assertEqual(self.ub.bits_to_collision_mask(bits), 1 << 19)
        self.assertEqual(self.ub.bits_to_collision_mask([True] * 25, max_bits=20), (1 << 20) - 1)

    def test_binary_pack_header_and_alignment(self) -> None:
        import struct

        payload = {
            "skeleton": {"bones": [{"index": 0, "parentIndex": -1, "useConnect": False, "length": 0.1,
                                    "restHeadWorld": [0, 0, 0], "restTailWorld": [0, 0, 0.1], "restRotWorld": [1, 0, 0, 0]}]},
            "bodies": [{"id": 0, "boneIndex": 0, "chainIndex": 0, "motionType": "DYNAMIC",
                        "shape": {"type": "BOX", "halfExtents": [0.01, 0.05, 0.01], "radius": 0.01, "cylinderHeight": 0.0, "margin": 0.0005},
                        "initialPosWorld": [0, 0, 0.05], "initialRotWorld": [1, 0, 0, 0],
                        "mass": 0.5, "linearDamping": 0.85, "angularDamping": 0.45,
                        "friction": 0.5, "restitution": 0.0, "collisionLayerMask": 524288, "collisionCollideMask": 524288}],
            "colliders": [{"id": 0, "boneIndex": 0, "followMode": "BONE", "collisionLayerMask": 524288,
                           "shape": {"type": "CAPSULE", "halfExtents": [0.1, 0.2, 0.1], "radius": 0.1, "cylinderHeight": 0.2},
                           "initialPosWorld": [0, 0, 0], "initialRotWorld": [1, 0, 0, 0]}],
            "joints": [{"id": 0, "bodyAId": 0, "bodyBId": 0, "type": "GENERIC_SPRING", "disableCollision": True,
                        "isRootJoint": True, "pivotWorld": [0, 0, 0], "frameRotWorld": [1, 0, 0, 0],
                        "linearLimit": {"enabled": [True, True, True], "lower": [0, 0, 0], "upper": [0, 0, 0]},
                        "angularLimit": {"enabled": [True, True, True], "maxSwingRad": 0.7, "maxTwistRad": 0.2},
                        "linearSpring": {"enabled": [True, True, True], "bulletStiffness": [1e5, 1e5, 1e5], "bulletDamping": [5e4, 5e4, 5e4]},
                        "angularSpring": {"enabled": [True, True, True], "bulletStiffness": [1e5, 1e5, 1e5], "bulletDamping": [5e4, 5e4, 5e4]}}],
            "collisionIgnorePairs": [{"a": 0, "b": 1}],
        }
        blob = self.ub.pack_rbsb_binary(payload)
        magic, ver, flags, sec_count, _res = struct.unpack_from("<4sHHII", blob, 0)
        self.assertEqual(magic, b"RBSB")
        self.assertEqual(ver, 1)
        self.assertEqual(flags, 0)
        self.assertEqual(sec_count, 5)
        expected_strides = {1: 64, 2: 96, 3: 64, 4: 112, 6: 8}
        for i in range(sec_count):
            st, off, cnt, stride = struct.unpack_from("<IIII", blob, 16 + i * 16)
            self.assertEqual(off % 16, 0, f"Section {st} offset {off} not 16-byte aligned")
            self.assertEqual(cnt, 1)
            self.assertEqual(stride, expected_strides[st])
            self.assertLessEqual(off + cnt * stride, len(blob))

    def test_atomic_write_and_validator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "char.rbsb"
            self.ub.atomic_write_json(p, {"schemaVersion": "1.0.0"})
            self.assertTrue(p.exists())
            self.assertEqual(len(list(Path(tmp).glob("*.tmp"))), 0)

        bad = {
            "skeleton": {"bones": [{"name": "A"}, {"name": "A"}]},
            "bodies": [{"id": 0, "name": "B0", "motionType": "DYNAMIC", "mass": 0.0001, "chainIndex": 0,
                        "collisionLayerMask": 1, "collisionCollideMask": 1, "initialPosWorld": [0, 0, 0], "shape": {"radius": 0.1}}],
            "colliders": [{"id": 0, "name": "C0", "boneIndex": 99, "followMode": "BONE",
                           "collisionLayerMask": 1, "initialPosWorld": [0, 0, 0.05], "shape": {"radius": 0.1}}],
            "joints": [{"id": 0, "name": "J0", "bodyAId": 0, "bodyBId": 99}],
            "collisionIgnorePairs": [],
        }
        codes = {i["code"] for i in self.ub.validate_rig_payload(bad)}
        self.assertIn("DUPLICATE_BONE_NAME", codes)
        self.assertIn("DANGLING_JOINT_BODY", codes)
        self.assertIn("TINY_MASS", codes)
        self.assertIn("INITIAL_OVERLAP", codes)


class UnityLiveLinkPureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location("rbs_unity_livelink_pure", MODULES_DIR / "unity_livelink.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cls.ll = mod

    def test_rfc6455_accept_key_and_mask_roundtrip(self) -> None:
        ll = self.ll
        # RFC 6455 Section 1.3 canonical test vector
        self.assertEqual(
            ll.compute_ws_accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=",
        )
        raw_req = (
            b"GET / HTTP/1.1\r\n"
            b"Host: 127.0.0.1:28741\r\n"
            b"Upgrade: websocket\r\n"
            b"Connection: keep-alive, Upgrade\r\n"
            b"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
            b"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        hdrs = ll.parse_http_upgrade_request(raw_req)
        self.assertEqual(hdrs["sec-websocket-key"], "dGhlIHNhbXBsZSBub25jZQ==")
        resp = ll.build_ws_upgrade_response(hdrs["sec-websocket-key"])
        self.assertIn(b"101 Switching Protocols", resp)
        self.assertIn(b"s3pPLMBiTxaQ9kYGzzhZRbK+xOo=", resp)

        key = b"\x37\xfa\x21\x3d"
        for size in (0, 1, 3, 4, 7, 130, 70000):
            data = bytes((i * 31) & 0xFF for i in range(size))
            masked = ll.xor_mask_bytes(data, key)
            self.assertEqual(ll.xor_mask_bytes(masked, key), data)

    def test_snapshot_diff_and_topology_escalation(self) -> None:
        ll = self.ll
        base_payload = {
            "worldSettings": {"gravity": [0, 0, -9.81], "substepsPerFrame": 10, "solverIterations": 1,
                              "xpbdParams": {"linStiffnessScale": 1.0, "angStiffnessScale": 0.005, "dampingScale": 1.0, "inertiaInflation": 0.25}},
            "skeleton": {"bones": [{"index": 0, "name": "B0", "parentIndex": -1}]},
            "chains": [{"chainId": "c0", "followStrength": 0.5, "collisionMask": 524288,
                        "uiParams": {"springStiffnessUi": 10.0, "springDampingUi": 7.5, "angularSpringScale": 1.0, "useAngleLimit": True}}],
            "bodies": [{"id": 0, "name": "Body0", "boneIndex": 0, "chainIndex": 0, "motionType": "DYNAMIC",
                        "shape": {"type": "BOX"}, "mass": 0.5, "linearDamping": 0.85, "angularDamping": 0.45,
                        "friction": 0.5, "restitution": 0.0, "followStrength": 0.5,
                        "collisionLayerMask": 524288, "collisionCollideMask": 524288}],
            "colliders": [],
            "joints": [],
        }
        s1 = ll.extract_param_snapshot(base_payload)
        self.assertEqual(ll.diff_param_snapshots(s1, s1), ("NONE", None))

        mod_payload = {**base_payload, "bodies": [{**base_payload["bodies"][0], "mass": 0.9}]}
        s2 = ll.extract_param_snapshot(mod_payload)
        kind, patch = ll.diff_param_snapshots(s1, s2)
        self.assertEqual(kind, "PATCH_PARAMS")
        self.assertEqual(len(patch["bodyPatches"]), 1)
        self.assertEqual(patch["bodyPatches"][0]["mask"], ll.BODY_MASK_MASS)

        # Adding a body changes topologyHash -> automatic FULL_SYNC escalation
        topo_payload = {**base_payload, "bodies": [base_payload["bodies"][0], {**base_payload["bodies"][0], "id": 1, "name": "Body1"}]}
        s3 = ll.extract_param_snapshot(topo_payload)
        self.assertEqual(ll.diff_param_snapshots(s1, s3)[0], "FULL_SYNC")

        ignored = dict(topo_payload, collisionIgnorePairs=[{"a": 0, "b": 1}])
        self.assertEqual(ll.diff_param_snapshots(s3, ll.extract_param_snapshot(ignored))[0], "FULL_SYNC")
        first = dict(topo_payload["bodies"][0], collisionLayerMask=2, collisionCollideMask=2)
        changed = dict(topo_payload, chains=[dict(base_payload["chains"][0], collisionMask=2)],
                       bodies=[first, topo_payload["bodies"][1]])
        kind, patch = ll.diff_param_snapshots(s3, ll.extract_param_snapshot(changed))
        self.assertEqual(kind, "PATCH_PARAMS")
        self.assertEqual([b["collisionLayerMask"] for b in patch["bodyPatches"]], [2, 524288])

    def test_distance_changes_force_full_sync(self):
        def snapshot(**changes):
            limit = dict(bodyAId=0, bodyBId=1, maxDistance=0.2, tailMaxDistance=0.24)
            limit.update(changes)
            return self.ll.extract_param_snapshot({"auxiliaryConstraints": {"distanceLimits": [limit]}})

        before = snapshot()
        for after in (snapshot(minDistance=0.1), snapshot(tailMaxDistance=0.28),
                      snapshot(tailMinDistance=0.03), snapshot(tailAnchorB=[0, 0, 0.14]),
                      snapshot(compliance=0.00001)):
            self.assertEqual(self.ll.diff_param_snapshots(before, after)[0], "FULL_SYNC")

    def test_dirty_tracker_four_strategies_and_anti_echo(self) -> None:
        ll = self.ll
        t = ll.LiveLinkDirtyTracker(strategy=ll.STRATEGY_DEBOUNCED_DIFF, debounce_ms=50)
        t.mark_dirty(now=1.00)
        self.assertFalse(t.should_flush_params(now=1.02))
        self.assertTrue(t.should_flush_params(now=1.06))

        # Bounded wait during continuous drag
        t.mark_dirty(now=2.00)
        t.mark_dirty(now=2.04)
        t.mark_dirty(now=2.08)
        t.mark_dirty(now=2.11)
        self.assertTrue(t.should_flush_params(now=2.11))

        # ON_RELEASE_COMMIT waits >= 180 ms
        t.configure(strategy=ll.STRATEGY_ON_RELEASE_COMMIT, debounce_ms=50)
        t.reset()
        t.mark_dirty(now=3.00)
        self.assertFalse(t.should_flush_params(now=3.12))
        self.assertTrue(t.should_flush_params(now=3.20))

        # MANUAL_ONLY never auto-flushes
        t.configure(strategy=ll.STRATEGY_MANUAL_ONLY)
        t.mark_dirty(now=4.00)
        self.assertFalse(t.should_flush_params(now=10.00))

        # Anti-echo clears dirty flag and advances revision
        snap = {"topologyHash": "abc", "world": {}, "chains": {}, "bodies": {}, "joints": {}, "colliders": {}}
        t.record_applied_snapshot(snap, rev=9)
        self.assertEqual(t.rev, 9)
        self.assertFalse(t._dirty)

    def test_pose_delta_filtering(self) -> None:
        ll = self.ll
        p0 = [
            {"index": 0, "name": "Root", "pos": [0.0, 0.0, 0.0], "rot": [1.0, 0.0, 0.0, 0.0]},
            {"index": 1, "name": "Head", "pos": [0.0, 0.0, 0.5], "rot": [1.0, 0.0, 0.0, 0.0]},
        ]
        p1 = [
            {"index": 0, "name": "Root", "pos": [0.0001, 0.0, 0.0], "rot": [1.0, 0.0, 0.0, 0.0]},
            {"index": 1, "name": "Head", "pos": [0.0, 0.0, 0.52], "rot": [1.0, 0.0, 0.0, 0.0]},
        ]
        is_full, delta = ll.diff_pose_snapshot(p0, p1)
        self.assertFalse(is_full)
        self.assertEqual([b["name"] for b in delta], ["Head"])

    def test_loopback_ws_server_fragmentation_and_ping_pong(self) -> None:
        import base64
        import json
        import os
        import socket

        ll = self.ll
        srv = ll.RbsWebSocketServer(host="127.0.0.1", port=0)
        srv.start()
        try:
            sock = socket.create_connection(("127.0.0.1", srv.bound_port), timeout=2.0)
            sock.settimeout(2.0)
            try:
                key = base64.b64encode(os.urandom(16)).decode("ascii")
                sock.sendall((
                    f"GET / HTTP/1.1\r\nHost: 127.0.0.1:{srv.bound_port}\r\n"
                    f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
                    f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
                ).encode("ascii"))
                hdr, tail = ll.read_http_handshake(sock)
                self.assertIn(b"101 Switching Protocols", hdr)
                leftover = bytearray(tail)

                # Send fragmented JSON text message with an interleaved Ping frame!
                payload = json.dumps({"type": "HELLO", "engineName": "Tuanjie", "engineVersion": "2022.3.62t16"}).encode("utf-8")
                mid = len(payload) // 2
                sock.sendall(ll.encode_ws_frame(ll.WS_OPCODE_TEXT, payload[:mid], fin=False, mask=True))
                sock.sendall(ll.encode_ws_frame(ll.WS_OPCODE_PING, b"hi", fin=True, mask=True))
                sock.sendall(ll.encode_ws_frame(ll.WS_OPCODE_CONT, payload[mid:], fin=True, mask=True))

                fin, op, pong = ll._read_single_frame(sock, leftover, require_mask=False)
                self.assertTrue(fin)
                self.assertEqual(op, ll.WS_OPCODE_PONG)
                self.assertEqual(pong, b"hi")

                ev1 = srv.inbox.get(timeout=2.0)
                self.assertEqual(ev1[0], "CONNECTED")
                ev2 = srv.inbox.get(timeout=2.0)
                self.assertEqual(ev2[0], "MESSAGE")
                self.assertEqual(ev2[2]["engineName"], "Tuanjie")

                # Server broadcast round-trip
                self.assertEqual(srv.broadcast_json({"type": "WELCOME", "rev": 1}), 1)
                fin, op, msg_raw = ll._read_single_frame(sock, leftover, require_mask=False)
                self.assertEqual(op, ll.WS_OPCODE_TEXT)
                self.assertEqual(json.loads(msg_raw.decode("utf-8"))["type"], "WELCOME")
            finally:
                sock.close()
        finally:
            srv.stop()


class UnityMaterialsPureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location("rbs_unity_materials_pure", MODULES_DIR / "unity_materials.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cls.um = mod

    def test_prefix_strip_and_socket_role_classification(self) -> None:
        um = self.um
        self.assertEqual(um.strip_material_prefix("MAT_眼睛.001"), "眼睛")
        self.assertEqual(um.strip_material_prefix("M_Hair_Main"), "Hair_Main")
        self.assertEqual(um.sanitize_filename("a/b:c*d?. "), "a_b_c_d_")
        self.assertEqual(um.classify_socket_role("Base Color", "BSDF_PRINCIPLED"), "base_color")
        self.assertEqual(um.classify_socket_role("基础色", "BSDF_PRINCIPLED"), "base_color")
        self.assertEqual(um.classify_socket_role("Normal", "BSDF_PRINCIPLED"), "normal")
        self.assertEqual(um.classify_socket_role("法向", "NORMAL_MAP"), "normal")
        self.assertEqual(um.classify_socket_role("糙度", "BSDF_PRINCIPLED"), "roughness")
        self.assertEqual(um.classify_socket_role("Emission Color", "BSDF_PRINCIPLED"), "emission")

    def test_texture_dir_priority_and_name_matching(self) -> None:
        import tempfile
        from pathlib import Path

        um = self.um
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_tex = root / "out" / "Textures"
            blend_tex = root / "blend" / "Texture"
            out_tex.mkdir(parents=True)
            blend_tex.mkdir(parents=True)
            # Curated out/Textures/腿部.png must win over older blend/Texture/腿部.png
            curated_leg = out_tex / "腿部.png"
            old_leg = blend_tex / "腿部.png"
            jpg_hair = blend_tex / "头发.jpg"
            png_hair = blend_tex / "头发.png"
            albedo_cloth = blend_tex / "服装_albedo.png"
            for f in (curated_leg, old_leg, jpg_hair, png_hair, albedo_cloth):
                f.write_bytes(b"x")

            dirs = um.build_texture_search_dirs(str(root / "out"), blend_dir=str(root / "blend"))
            idx = um.index_texture_files(dirs)
            self.assertEqual(Path(um.match_texture_for_name("腿部", idx, False)).resolve(), curated_leg.resolve())
            self.assertEqual(Path(um.match_texture_for_name("MAT_头发.002", idx, True)).resolve(), png_hair.resolve())
            self.assertEqual(Path(um.match_texture_for_name("服装", idx, False)).resolve(), albedo_cloth.resolve())

    def test_manifest_entry_and_panel_operator(self) -> None:
        um = self.um
        e = um.make_material_manifest_entry("服装", "MAT_服装", 0, base_color_tex=r"Textures\服装.png", source="BAKED")
        self.assertEqual(e["baseColorTexture"], "Textures/服装.png")
        self.assertEqual(e["baseColorFactor"], [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(e["source"], "BAKED")
        panel_src = (MODULES_DIR / "panel.py").read_text(encoding="utf-8")
        self.assertIn('"rbs.convert_unity_materials"', panel_src)
        self.assertIn('"unity_material_mode"', panel_src)


class DistanceLimitPureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import importlib.util

        spec_dl = importlib.util.spec_from_file_location("rbs_distance_limit_pure", MODULES_DIR / "distance_limit.py")
        mod_dl = importlib.util.module_from_spec(spec_dl)
        spec_dl.loader.exec_module(mod_dl)
        cls.dl = mod_dl

        spec_gs = importlib.util.spec_from_file_location("rbs_gpu_solver_pure", MODULES_DIR / "gpu_solver.py")
        mod_gs = importlib.util.module_from_spec(spec_gs)
        sys.modules["rbs_gpu_solver_pure"] = mod_gs
        spec_gs.loader.exec_module(mod_gs)
        cls.gs = mod_gs

    def test_pure_helpers(self) -> None:
        dl = self.dl
        self.assertEqual(dl.canonical_bone_pair("Skirt_R", "Skirt_L"), ("Skirt_L", "Skirt_R"))
        self.assertEqual(dl.distance_limit_id("Arm", "B", "A"), "Arm|A|B")
        lo, hi = dl.compute_slider_x_limits(0.2, 0.24)
        self.assertAlmostEqual(lo, -0.44, places=6)
        self.assertAlmostEqual(hi, 0.04, places=6)
        lo_m, hi_m = dl.compute_slider_x_limits(0.2, 0.24, min_distance=0.10)
        self.assertAlmostEqual(lo_m, -0.10, places=6)
        self.assertAlmostEqual(hi_m, 0.04, places=6)
        lo_r, hi_r = dl.compute_slider_x_limits(0.2, 0.20, min_distance=0.20)
        self.assertAlmostEqual(lo_r, 0.0, places=6)
        self.assertAlmostEqual(hi_r, 0.0, places=6)
        lo_c, hi_c = dl.compute_slider_x_limits(0.2, 0.20, min_distance=0.35)
        self.assertAlmostEqual(lo_c, 0.0, places=6)
        self.assertAlmostEqual(hi_c, 0.0, places=6)
        self.assertGreaterEqual(dl.compute_link_mass(0.5, 0.5), 0.02)
        self.assertLessEqual(dl.compute_link_mass(10.0, 10.0), 0.20)

    def test_numpy_xpbd_min_distance_limit_and_collapsed_separation(self) -> None:
        gs = self.gs
        payload = {
            "worldSettings": {"gravity": [0.0, 0.0, 0.0]},
            "bodies": [
                {
                    "id": 0, "chainIndex": 0, "motionType": "DYNAMIC", "mass": 0.5,
                    "shape": {"type": "SPHERE", "halfExtents": [0.01, 0.01, 0.01], "radius": 0.01, "margin": 0.0},
                    "initialPosWorld": [-0.03, 0.0, 1.0], "initialRotWorld": [1.0, 0.0, 0.0, 0.0],
                    "linearDamping": 0.0, "angularDamping": 0.0,
                    "collisionLayerMask": 0, "collisionCollideMask": 0,
                },
                {
                    "id": 1, "chainIndex": 1, "motionType": "DYNAMIC", "mass": 0.5,
                    "shape": {"type": "SPHERE", "halfExtents": [0.01, 0.01, 0.01], "radius": 0.01, "margin": 0.0},
                    "initialPosWorld": [0.03, 0.0, 1.0], "initialRotWorld": [1.0, 0.0, 0.0, 0.0],
                    "linearDamping": 0.0, "angularDamping": 0.0,
                    "collisionLayerMask": 0, "collisionCollideMask": 0,
                },
            ],
            "colliders": [],
            "joints": [],
            "auxiliaryConstraints": {
                "distanceLimits": [
                    {
                        "id": 0, "bodyAId": 0, "bodyBId": 1,
                        "localAnchorA": [0.0, 0.0, 0.0], "localAnchorB": [0.0, 0.0, 0.0],
                        "initialDistance": 0.20, "multiplier": 1.20, "minMultiplier": 0.50,
                        "maxDistance": 0.24, "minDistance": 0.10, "compliance": 0.0,
                    }
                ]
            },
        }
        prob = gs.build_problem_from_rbsb(payload)
        solver = gs.NumpyXpbdSolver(prob)
        solver.step(1.0 / 60.0, substeps=10, joint_damping=False)
        pos, _ = solver.read_poses()
        dist = float(math.dist(pos[0], pos[1]))
        self.assertGreaterEqual(dist, 0.10 * 0.98)
        self.assertLessEqual(dist, 0.24 * 1.02)

        # Collapsed initial distance (0.0m) must still push apart cleanly along fallback axis
        payload["bodies"][0]["initialPosWorld"] = [0.0, 0.0, 1.0]
        payload["bodies"][1]["initialPosWorld"] = [0.0, 0.0, 1.0]
        prob_zero = gs.build_problem_from_rbsb(payload)
        solver_zero = gs.NumpyXpbdSolver(prob_zero)
        solver_zero.step(1.0 / 60.0, substeps=10, joint_damping=False)
        pos_z, _ = solver_zero.read_poses()
        self.assertGreaterEqual(float(math.dist(pos_z[0], pos_z[1])), 0.10 * 0.98)

        # Slack zone [0.10, 0.24] must impart zero impulse
        payload["bodies"][0]["initialPosWorld"] = [-0.08, 0.0, 1.0]
        payload["bodies"][1]["initialPosWorld"] = [0.08, 0.0, 1.0]
        prob_slack = gs.build_problem_from_rbsb(payload)
        solver_slack = gs.NumpyXpbdSolver(prob_slack)
        solver_slack.step(1.0 / 60.0, substeps=10, joint_damping=False)
        pos_s, _ = solver_slack.read_poses()
        self.assertAlmostEqual(float(math.dist(pos_s[0], pos_s[1])), 0.16, places=5)

    def test_chain_number_and_order_matching(self) -> None:
        dl = self.dl
        # 1. Trailing numbers
        self.assertEqual(dl.extract_chain_segment_numbers(["Skirt_L_1", "Skirt_L_2", "Skirt_L_3"]), [1, 2, 3])
        # 2. MMD row_col naming (row varies along chain, col is constant per strand!)
        self.assertEqual(dl.extract_chain_segment_numbers(["Skirt_1_0", "Skirt_2_0", "Skirt_3_0"]), [1, 2, 3])
        pairs_mmd, _ = dl.match_chain_bone_pairs(
            ["Skirt_1_0", "Skirt_2_0", "Skirt_3_0"],
            ["Skirt_1_1", "Skirt_2_1", "Skirt_3_1"],
            mode="CHAIN_NUMBER",
        )
        self.assertEqual(pairs_mmd, [("Skirt_1_0", "Skirt_1_1"), ("Skirt_2_0", "Skirt_2_1"), ("Skirt_3_0", "Skirt_3_1")])
        # 3. Blender .001/.002 suffixes with unsuffixed base bone
        self.assertEqual(dl.extract_chain_segment_numbers(["Skirt_L", "Skirt_L.001", "Skirt_L.002"]), [0, 1, 2])
        self.assertEqual(dl.extract_chain_segment_numbers(["Skirt_01", "Skirt_01.001", "Skirt_01.002"]), [0, 1, 2])
        pairs_dot, _ = dl.match_chain_bone_pairs(
            ["Skirt_01", "Skirt_01.001", "Skirt_01.002"],
            ["Skirt_02", "Skirt_02.001", "Skirt_02.002"],
            mode="CHAIN_NUMBER",
        )
        self.assertEqual(
            pairs_dot,
            [("Skirt_01", "Skirt_02"), ("Skirt_01.001", "Skirt_02.001"), ("Skirt_01.002", "Skirt_02.002")],
        )
        # 4. Offset numbering: CHAIN_NUMBER matches by number, CHAIN_ORDER matches by ordinal
        pairs_num, _ = dl.match_chain_bone_pairs(
            ["OffA_2", "OffA_3", "OffA_4"],
            ["OffB_1", "OffB_2", "OffB_3", "OffB_4"],
            mode="CHAIN_NUMBER",
        )
        self.assertEqual(pairs_num, [("OffA_2", "OffB_2"), ("OffA_3", "OffB_3"), ("OffA_4", "OffB_4")])
        pairs_ord, _ = dl.match_chain_bone_pairs(
            ["OffA_2", "OffA_3"],
            ["OffB_1", "OffB_2", "OffB_3"],
            mode="CHAIN_ORDER",
        )
        self.assertEqual(pairs_ord, [("OffA_2", "OffB_1"), ("OffA_3", "OffB_2")])
        # 5. Single-bone chain disambiguated by root_name
        self.assertEqual(dl.extract_chain_segment_numbers(["Hair_1_2"], root_name="Hair_0_2"), [1])
        # 6. Unnumbered bones return None in CHAIN_NUMBER mode
        self.assertEqual(dl.extract_chain_segment_numbers(["LeftA", "LeftB"]), [None, None])
        # 7. Root numeric sorting (1, 2, 10) and close loop
        entries = [
            {"chain_id": "c10", "root_name": "Skirt_10", "start_bone": "Skirt_10", "bones": ["Skirt_10_1"]},
            {"chain_id": "c2", "root_name": "Skirt_2", "start_bone": "Skirt_2", "bones": ["Skirt_2_1"]},
            {"chain_id": "c1", "root_name": "Skirt_1", "start_bone": "Skirt_1", "bones": ["Skirt_1_1"]},
        ]
        ordered = dl.sort_chains_by_root_number(entries)
        self.assertEqual([e["chain_id"] for e in ordered], ["c1", "c2", "c10"])
        self.assertTrue(dl.has_distinct_root_numbers(entries))
        self.assertFalse(dl.has_distinct_root_numbers([
            {"root_name": "PH_Skirt_BackCenter_01"},
            {"root_name": "PH_Skirt_FrontCenter_01"},
            {"root_name": "PH_Skirt_FrontLeft_01.L"},
            {"root_name": "PH_Skirt_FrontLeft_01.R"},
            {"root_name": "PH_Skirt_Side_01.L"},
            {"root_name": "PH_Skirt_Side_01.R"},
        ]))
        self.assertFalse(dl.has_distinct_root_numbers([
            {"root_name": "Skirt_01.L"},
            {"root_name": "Skirt_01.R"},
            {"root_name": "Skirt_02.L"},
            {"root_name": "Skirt_02.R"},
        ]))
        self.assertFalse(dl.has_distinct_root_numbers([
            {"root_name": "Skirt_Front"},
            {"root_name": "Skirt_Back"},
            {"root_name": "Skirt_Left"},
        ]))
        loop_pairs = dl.build_chain_pair_sequence(ordered, close_loop=True)
        self.assertEqual(
            [(a["chain_id"], b["chain_id"]) for a, b in loop_pairs],
            [("c1", "c2"), ("c2", "c10"), ("c10", "c1")],
        )

    def test_nearest_chain_pairs_geometry(self) -> None:
        dl = self.dl

        def _edges(pairs):
            return {tuple(sorted((a["id"], b["id"]))) for a, b in pairs}

        # 1. 8-root circle (scrambled order, non-numeric names) -> exact 8-edge closed ring
        names8 = ["F", "FL", "L", "BL", "B", "BR", "R", "FR"]
        circle = [
            {"id": names8[i], "pos": (0.2 * math.cos(i * math.pi / 4), 0.2 * math.sin(i * math.pi / 4), 1.0)}
            for i in range(8)
        ]
        circle_scrambled = [circle[i] for i in (5, 0, 7, 2, 4, 1, 6, 3)]
        expected_ring = {tuple(sorted((names8[i], names8[(i + 1) % 8]))) for i in range(8)}
        self.assertEqual(_edges(dl.build_nearest_chain_pairs(circle_scrambled, neighbor_count=2)), expected_ring)

        # 2. 8-root 1.8:1 ellipse -> exact 8-edge closed ring
        ellipse = [
            {"id": names8[i], "pos": (0.36 * math.cos(i * math.pi / 4), 0.20 * math.sin(i * math.pi / 4), 1.0)}
            for i in range(8)
        ]
        self.assertEqual(_edges(dl.build_nearest_chain_pairs(ellipse, neighbor_count=2)), expected_ring)

        # 3. 5-root open line -> exact 4 edges (no skip-edge A-C or C-E)
        line = [{"id": c, "pos": (i * 0.1, 0.0, 1.0)} for i, c in enumerate("ABCDE")]
        self.assertEqual(
            _edges(dl.build_nearest_chain_pairs(line, neighbor_count=2)),
            {("A", "B"), ("B", "C"), ("C", "D"), ("D", "E")},
        )

        # 4. 6-root 180-deg semicircle & 210-deg horseshoe -> exact 5 edges (no across-face jump)
        for span_deg in (180.0, 210.0):
            arc = [
                {
                    "id": f"H{i}",
                    "pos": (
                        0.15 * math.cos(math.radians(span_deg * i / 5.0)),
                        0.15 * math.sin(math.radians(span_deg * i / 5.0)),
                        1.0,
                    ),
                }
                for i in range(6)
            ]
            self.assertEqual(
                _edges(dl.build_nearest_chain_pairs(arc, neighbor_count=2)),
                {(f"H{i}", f"H{i + 1}") for i in range(5)},
            )

        # 5. Dual twin-tails (left 3 + right 3 separated by 0.6m) -> zero cross-head bridge
        twins = [
            {"id": "L0", "pos": (-0.30, 0.0, 1.0)},
            {"id": "L1", "pos": (-0.35, 0.05, 1.0)},
            {"id": "L2", "pos": (-0.40, 0.0, 1.0)},
            {"id": "R0", "pos": (0.30, 0.0, 1.0)},
            {"id": "R1", "pos": (0.35, 0.05, 1.0)},
            {"id": "R2", "pos": (0.40, 0.0, 1.0)},
        ]
        twin_edges = _edges(dl.build_nearest_chain_pairs(twins, neighbor_count=2))
        self.assertFalse(any(a[0] != b[0] for a, b in twin_edges), f"Unexpected cross-head edge: {twin_edges}")

        # 6. 2x4 grid (k=4) -> clean orthogonal grid, zero diagonal criss-crosses
        grid = [
            {"id": f"G_{r}_{c}", "pos": (c * 0.12, r * 0.12, 1.0)}
            for r in range(2)
            for c in range(4)
        ]
        g_edges = _edges(dl.build_nearest_chain_pairs(grid, neighbor_count=4))
        for a, b in g_edges:
            ar, ac = map(int, a.split("_")[1:])
            br, bc = map(int, b.split("_")[1:])
            self.assertEqual(abs(ar - br) + abs(ac - bc), 1, f"Diagonal edge found: {a}-{b}")
        self.assertEqual(len(g_edges), 10)

    def test_numpy_xpbd_distance_limit_multipliers(self) -> None:
        import numpy as np

        gs = self.gs
        for mult in (1.0, 1.2, 0.8):
            d0 = 0.20
            dmax = d0 * mult
            payload = {
                "worldSettings": {"gravity": [0.0, 0.0, -9.81]},
                "bodies": [
                    {
                        "id": 0, "motionType": "KINEMATIC", "mass": 0.0,
                        "shape": {"type": "SPHERE", "radius": 0.02, "margin": 0.0},
                        "initialPosWorld": [0.0, 0.0, 2.0], "initialRotWorld": [1.0, 0.0, 0.0, 0.0],
                        "linearDamping": 0.0, "angularDamping": 0.0,
                        "collisionLayerMask": 0, "collisionCollideMask": 0,
                    },
                    {
                        "id": 1, "motionType": "DYNAMIC", "mass": 0.5,
                        "shape": {"type": "SPHERE", "radius": 0.02, "margin": 0.0},
                        "initialPosWorld": [d0, 0.0, 2.0], "initialRotWorld": [1.0, 0.0, 0.0, 0.0],
                        "linearDamping": 0.1, "angularDamping": 0.1,
                        "collisionLayerMask": 0, "collisionCollideMask": 0,
                    },
                ],
                "colliders": [],
                "joints": [],
                "auxiliaryConstraints": {
                    "distanceLimits": [{
                        "id": 0, "bodyAId": 0, "bodyBId": 1,
                        "localAnchorA": [0.0, 0.0, 0.0], "localAnchorB": [0.0, 0.0, 0.0],
                        "initialDistance": d0, "multiplier": mult, "maxDistance": dmax, "compliance": 0.0,
                    }],
                },
            }
            prob = gs.build_problem_from_rbsb(payload)
            self.assertEqual(prob.joint_count, 1)
            solver = gs.NumpyXpbdSolver(prob)
            max_seen = 0.0
            for step_i in range(45):
                solver.step(1.0 / 60.0, substeps=10, constraint_iters=1, joint_damping=False)
                pos, _ = solver.read_poses()
                dist = float(np.linalg.norm(pos[1] - pos[0]))
                if mult >= 1.0 or step_i >= 2:
                    max_seen = max(max_seen, dist)
            self.assertLessEqual(max_seen, dmax * 1.015, f"mult={mult} exceeded: {max_seen:.4f} > {dmax:.4f}")

    def test_numpy_xpbd_four_body_ring_keeps_slack_free(self) -> None:
        import numpy as np

        gs = self.gs
        pts = [[0.0, 0.0, 2.0], [0.2, 0.0, 2.0], [0.2, 0.2, 2.0], [0.0, 0.2, 2.0]]
        bodies = []
        for i, p in enumerate(pts):
            bodies.append({
                "id": i, "motionType": "KINEMATIC" if i == 0 else "DYNAMIC",
                "mass": 0.0 if i == 0 else 0.5,
                "shape": {"type": "SPHERE", "radius": 0.02, "margin": 0.0},
                "initialPosWorld": p, "initialRotWorld": [1.0, 0.0, 0.0, 0.0],
                "linearDamping": 0.2, "angularDamping": 0.2,
                "collisionLayerMask": 0, "collisionCollideMask": 0,
            })
        dls = [
            {
                "id": i, "bodyAId": i, "bodyBId": (i + 1) % 4,
                "localAnchorA": [0.0, 0.0, 0.0], "localAnchorB": [0.0, 0.0, 0.0],
                "initialDistance": 0.2, "multiplier": 1.25, "maxDistance": 0.25, "compliance": 0.0,
            }
            for i in range(4)
        ]
        prob = gs.build_problem_from_rbsb({
            "worldSettings": {"gravity": [0.0, 0.0, -9.81]},
            "bodies": bodies, "colliders": [], "joints": [],
            "auxiliaryConstraints": {"distanceLimits": dls},
        })
        solver = gs.NumpyXpbdSolver(prob)
        for _ in range(30):
            solver.step(1.0 / 60.0, substeps=10, constraint_iters=1, joint_damping=False)
        pos, _ = solver.read_poses()
        for i in range(4):
            dist = float(np.linalg.norm(pos[i] - pos[(i + 1) % 4]))
            self.assertLessEqual(dist, 0.25 * 1.02)
        # Bodies should have fallen freely under gravity until taut (z < 1.9).
        self.assertLess(float(pos[2, 2]), 1.9)

    def test_layered_skirt_nearest_matching_and_guards(self) -> None:
        dl = self.dl

        def _edges(pairs):
            return {tuple(sorted((a["id"], b["id"]))) for a, b in pairs}

        # 1. Staggered 2-layer 24-chain skirt (12 outer + 12 inner) with allow_layered=True, K=4
        chains_2layer = []
        for i in range(12):
            a_out = math.radians(i * 30.0)
            a_in = math.radians(i * 30.0 + 15.0)
            chains_2layer.append({"id": f"Out_{i:02d}", "pos": (0.14 * math.cos(a_out), 0.14 * math.sin(a_out), 0.9)})
            chains_2layer.append({"id": f"In_{i:02d}", "pos": (0.12 * math.cos(a_in), 0.12 * math.sin(a_in), 0.9)})
        ps = dl.build_nearest_chain_pairs(chains_2layer, neighbor_count=4, allow_layered=True)
        out_out = sum(1 for a, b in ps if a["id"].startswith("Out_") and b["id"].startswith("Out_"))
        in_in = sum(1 for a, b in ps if a["id"].startswith("In_") and b["id"].startswith("In_"))
        cross = sum(1 for a, b in ps if a["id"][:2] != b["id"][:2])
        self.assertEqual(out_out, 12)
        self.assertEqual(in_in, 12)
        self.assertEqual(cross, 24)

        # 2. Collinear line still blocks A-C skip-edges even when allow_layered=True
        line = [{"id": c, "pos": (i * 0.1, 0.0, 1.0)} for i, c in enumerate("ABCDE")]
        self.assertEqual(
            _edges(dl.build_nearest_chain_pairs(line, neighbor_count=4, allow_layered=True)),
            {("A", "B"), ("B", "C"), ("C", "D"), ("D", "E")},
        )

        # 3. Dual twin-tails still block cross-head bridges even when allow_layered=True
        twins = [
            {"id": "L0", "pos": (-0.30, 0.0, 1.0)},
            {"id": "L1", "pos": (-0.35, 0.05, 1.0)},
            {"id": "L2", "pos": (-0.40, 0.0, 1.0)},
            {"id": "R0", "pos": (0.30, 0.0, 1.0)},
            {"id": "R1", "pos": (0.35, 0.05, 1.0)},
            {"id": "R2", "pos": (0.40, 0.0, 1.0)},
        ]
        twin_edges = _edges(dl.build_nearest_chain_pairs(twins, neighbor_count=4, allow_layered=True))
        self.assertFalse(any(a[0] != b[0] for a, b in twin_edges), f"Unexpected cross-head edge: {twin_edges}")

    def test_numpy_xpbd_dual_anchor_tail_and_post_contact(self) -> None:
        import numpy as np

        gs = self.gs
        # Two vertical bone bodies side-by-side along X (spaced 0.08m), pushed by a moving sphere collider on body 0.
        payload = {
            "worldSettings": {"gravity": [0.0, 0.0, -9.81]},
            "bodies": [
                {
                    "id": 0, "kind": "BODY", "chainIndex": 0, "boneIndex": 0, "motionType": "DYNAMIC", "mass": 0.5,
                    "shape": {"type": "BOX", "halfExtents": [0.015, 0.05, 0.015], "radius": 0.015, "margin": 0.0},
                    "initialPosWorld": [0.0, 0.0, 1.0], "initialRotWorld": [1.0, 0.0, 0.0, 0.0],
                    "linearDamping": 0.2, "angularDamping": 0.2,
                    "collisionLayerMask": 1, "collisionCollideMask": 1,
                },
                {
                    "id": 1, "kind": "BODY", "chainIndex": 1, "boneIndex": 1, "motionType": "DYNAMIC", "mass": 0.5,
                    "shape": {"type": "BOX", "halfExtents": [0.015, 0.05, 0.015], "radius": 0.015, "margin": 0.0},
                    "initialPosWorld": [0.08, 0.0, 1.0], "initialRotWorld": [1.0, 0.0, 0.0, 0.0],
                    "linearDamping": 0.2, "angularDamping": 0.2,
                    "collisionLayerMask": 1, "collisionCollideMask": 1,
                },
            ],
            "colliders": [
                {
                    "id": 0, "kind": "COLLIDER", "boneIndex": 2, "followMode": "BONE",
                    "shape": {"type": "SPHERE", "radius": 0.04, "margin": 0.0},
                    "friction": 0.2, "restitution": 0.0, "collisionLayerMask": 1,
                    "initialPosWorld": [-0.045, 0.0, 1.0], "initialRotWorld": [1.0, 0.0, 0.0, 0.0],
                },
            ],
            "joints": [],
            "auxiliaryConstraints": {
                "distanceLimits": [{
                    "id": 0, "bodyAId": 0, "bodyBId": 1,
                    "localAnchorA": [0.0, 0.0, 0.0], "localAnchorB": [0.0, 0.0, 0.0],
                    "initialDistance": 0.08, "multiplier": 1.2, "maxDistance": 0.096, "compliance": 0.0,
                    "tailAnchorA": [0.0, 0.05, 0.0], "tailAnchorB": [0.0, 0.05, 0.0],
                    "tailInitialDistance": 0.08, "tailMaxDistance": 0.096,
                }],
            },
        }
        prob = gs.build_problem_from_rbsb(payload)
        self.assertEqual(prob.joint_count, 2)
        self.assertEqual(prob.dist_batch_start, 0)
        self.assertEqual(len(prob.joint_batches), 2)
        solver = gs.NumpyXpbdSolver(prob)
        cols = prob.colliders.reshape((1, 6, 4)).copy()
        for step_i in range(20):
            # Sweep sphere collider left (-X) pulling away from body 1 to test post-contact pull-along.
            cols[0, 0, :3] = cols[0, 2, :3]
            cols[0, 2, 0] = -0.045 - 0.008 * (step_i + 1)
            solver.update_kinematics(prob.kin_target, cols.reshape((-1, 4)))
            solver.step(1.0 / 60.0, substeps=10, constraint_iters=1, joint_damping=False)
        pos, rot = solver.read_poses()
        tail_a = pos[0] + gs._q_rot(rot[0], np.array([0.0, 0.05, 0.0], dtype=np.float32))
        tail_b = pos[1] + gs._q_rot(rot[1], np.array([0.0, 0.05, 0.0], dtype=np.float32))
        self.assertLessEqual(float(np.linalg.norm(pos[1] - pos[0])), 0.096 * 1.03)
        self.assertLessEqual(float(np.linalg.norm(tail_b - tail_a)), 0.096 * 1.03)

    def test_numpy_xpbd_body_body_collision_and_filters(self) -> None:
        import numpy as np

        gs = self.gs

        def _make_pair_payload(layer_a, layer_b, chain_a=0, chain_b=1, add_dist_limit=False):
            bit_a = 1 << (layer_a - 1)
            bit_b = 1 << (layer_b - 1)
            dls = (
                [{
                    "id": 0, "bodyAId": 0, "bodyBId": 1,
                    "localAnchorA": [0.0, 0.0, 0.0], "localAnchorB": [0.0, 0.0, 0.0],
                    "initialDistance": 0.03, "multiplier": 2.0, "maxDistance": 0.06, "compliance": 0.0,
                }]
                if add_dist_limit else []
            )
            return {
                "worldSettings": {"gravity": [0.0, 0.0, 0.0]},
                "bodies": [
                    {
                        "id": 0, "chainIndex": chain_a, "motionType": "DYNAMIC", "mass": 0.5,
                        "shape": {"type": "BOX", "halfExtents": [0.02, 0.06, 0.02], "radius": 0.02, "margin": 0.0},
                        "initialPosWorld": [0.0, 0.0, 1.0], "initialRotWorld": [1.0, 0.0, 0.0, 0.0],
                        "linearDamping": 0.0, "angularDamping": 0.0,
                        "collisionLayerMask": bit_a, "collisionCollideMask": bit_a,
                    },
                    {
                        "id": 1, "chainIndex": chain_b, "motionType": "DYNAMIC", "mass": 0.5,
                        "shape": {"type": "BOX", "halfExtents": [0.02, 0.06, 0.02], "radius": 0.02, "margin": 0.0},
                        "initialPosWorld": [0.03, 0.0, 1.0], "initialRotWorld": [1.0, 0.0, 0.0, 0.0],
                        "linearDamping": 0.0, "angularDamping": 0.0,
                        "collisionLayerMask": bit_b, "collisionCollideMask": bit_b,
                    },
                ],
                "colliders": [],
                "joints": [],
                "auxiliaryConstraints": {"distanceLimits": dls},
            }

        # 1. Shared layer 20, distinct chains -> must separate toward >= 0.04m with symmetric momentum
        p_hit = gs.build_problem_from_rbsb(_make_pair_payload(20, 20, 0, 1))
        self.assertTrue(p_hit.has_body_collisions)
        s_hit = gs.NumpyXpbdSolver(p_hit)
        for _ in range(6):
            s_hit.step(1.0 / 60.0, substeps=10, joint_damping=False)
        pos_h, _ = s_hit.read_poses()
        self.assertGreater(float(pos_h[1, 0] - pos_h[0, 0]), 0.038)
        self.assertLess(float(pos_h[1, 0] - pos_h[0, 0]), 0.041)
        self.assertAlmostEqual(float(pos_h[0, 0] + pos_h[1, 0]), 0.03, places=4)

        # 2. Disjoint layers (19 vs 20) -> zero collision, stay at 0.03m
        p_miss = gs.build_problem_from_rbsb(_make_pair_payload(19, 20, 0, 1))
        self.assertFalse(p_miss.has_body_collisions)
        s_miss = gs.NumpyXpbdSolver(p_miss)
        s_miss.step(1.0 / 60.0, substeps=10, joint_damping=False)
        pos_m, _ = s_miss.read_poses()
        self.assertAlmostEqual(float(pos_m[1, 0] - pos_m[0, 0]), 0.03, places=5)

        # 3. Same chain -> ignored
        p_same = gs.build_problem_from_rbsb(_make_pair_payload(20, 20, 0, 0))
        self.assertFalse(p_same.has_body_collisions)

        # 4. Linked by distance limit -> ignored
        p_dist = gs.build_problem_from_rbsb(_make_pair_payload(20, 20, 0, 1, add_dist_limit=True))
        self.assertFalse(p_dist.has_body_collisions)

        for key, pair in (("collisionIgnorePairs", {"a": 1, "b": 0}), ("ignorePairs", [0, 1])):
            payload = _make_pair_payload(20, 20)
            payload[key] = [pair]
            problem = gs.build_problem_from_rbsb(payload)
            self.assertFalse(problem.has_body_collisions)
            self.assertEqual(gs.NumpyXpbdSolver(problem).ignore_sets, [{1}, {0}])

        # Mutually subscribed, but no common layer.
        payload = _make_pair_payload(20, 19)
        for body in payload["bodies"]:
            body["collisionCollideMask"] = 0xFFFFF
        self.assertFalse(gs.build_problem_from_rbsb(payload).has_body_collisions)
        payload["bodies"][1]["collisionLayerMask"] |= 1 << 19
        self.assertTrue(gs.build_problem_from_rbsb(payload).has_body_collisions)
        for invalid in ({"kind": "VANILLA_DYNAMIC"}, {"kind": "ANCHOR"}, {"chainIndex": -1},
                        {"chainIndex": 2}, {"boneIndex": -1}, {"boneIndex": 2}, {"boneIndex": 0}):
            p = _make_pair_payload(20, 20)
            p["skeleton"] = {"bones": [{}, {}]}
            p["chains"] = [{}, {}]
            p["bodies"][0]["boneIndex"] = 0
            p["bodies"][1].update({"boneIndex": 1, **invalid})
            self.assertFalse(gs.build_problem_from_rbsb(p).has_body_collisions, invalid)

    def test_chain_only_contacts_explicit_other_bone_proxies(self):
        gs = self.gs
        body = dict(kind="BODY", chainIndex=0, motionType="DYNAMIC", boneIndex=0,
                    collisionLayerMask=1, collisionCollideMask=3, shape={"type": "SPHERE", "radius": .02})
        proxy = dict(kind="COLLIDER", boneIndex=1, followMode="BONE", collisionLayerMask=1,
                     initialPosWorld=[.03, 0, 0], shape={"type": "SPHERE", "radius": .02})
        payload = dict(bodies=[body], skeleton={"bones": [{}, {}]}, worldSettings={"gravity": [0, 0, 0]})

        def solve(**changes):
            p = gs.build_problem_from_rbsb(dict(payload, colliders=[{**proxy, **changes}]))
            s = gs.NumpyXpbdSolver(p)
            s.step(1 / 60, substeps=1, body_collisions=False)
            return float(s.read_poses()[0][0, 0])

        self.assertLess(solve(), -.001)
        self.assertLess(solve(kind=None, name="RBS_COLLIDER_Rig_Head"), -.001)
        for changes in ({"kind": "VANILLA_PASSIVE", "name": "RBS_COLLIDER_fake"}, {"kind": None},
                        {"boneIndex": -1}, {"boneIndex": 0}, {"boneIndex": 2},
                        {"followMode": "WORLD_STATIC"}, {"collisionLayerMask": 2}):
            self.assertEqual(solve(**changes), 0, changes)
        self.assertEqual(gs.build_problem_from_rbsb({"colliders": [proxy]}).collider_count, 1)


class SelectionSyncPureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location("rbs_selection_sync_pure", MODULES_DIR / "selection_sync.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cls.ss = mod

    def test_values_equal_tolerates_float32_noise(self) -> None:
        ss = self.ss
        self.assertTrue(ss.values_equal(0.015, 0.014999999664723873))
        self.assertTrue(ss.values_equal(0.8, 0.800000011920929))
        self.assertFalse(ss.values_equal(0.015, 0.02))
        self.assertTrue(ss.values_equal(True, True))
        self.assertFalse(ss.values_equal(True, False))
        self.assertFalse(ss.values_equal(True, 1.0))

    def test_aggregate_records_and_collision_layers(self) -> None:
        ss = self.ss
        rec_a = {"mass": 0.5, "chain_radius": 0.015, "use_angle_limit": True}
        rec_b = {"mass": 0.5, "chain_radius": 0.0149999997, "use_angle_limit": True}
        rec_c = {"mass": 1.5, "chain_radius": 0.02, "use_angle_limit": False}

        resolved_same, mixed_same = ss.aggregate_records([rec_a, rec_b], ("mass", "chain_radius", "use_angle_limit"))
        self.assertEqual(mixed_same, set())
        self.assertAlmostEqual(resolved_same["chain_radius"], 0.015, places=6)

        resolved_mix, mixed_mix = ss.aggregate_records([rec_a, rec_c], ("mass", "chain_radius", "use_angle_limit"))
        self.assertEqual(mixed_mix, {"mass", "chain_radius", "use_angle_limit"})
        # Active (first) record supplies concrete value on unlock
        self.assertAlmostEqual(resolved_mix["mass"], 0.5, places=6)

        l1 = [i == 19 for i in range(20)]
        l2 = [i in (18, 19) for i in range(20)]
        disp, mixed_bits = ss.aggregate_collision_layers([l1, l2], 20)
        self.assertTrue(disp[19])
        self.assertFalse(disp[18])
        self.assertEqual(mixed_bits, {18})

    def test_static_invariants_for_selection_sync(self) -> None:
        props_src = (MODULES_DIR / "properties.py").read_text(encoding="utf-8")
        panel_src = (MODULES_DIR / "panel.py").read_text(encoding="utf-8")
        reg_src = (MODULES_DIR / "registration.py").read_text(encoding="utf-8")
        core_src = (MODULES_DIR / "core.py").read_text(encoding="utf-8")

        idx = props_src.index("ui_collider_shape_mixed:")
        self.assertIn("SKIP_SAVE", props_src[idx : idx + 260])
        self.assertIn("AYARBS_OT_resolve_mixed_param", reg_src)
        self.assertIn('"rbs.resolve_mixed_param"', panel_src)
        # DEFAULT stays at index 0 ahead of CURRENT_SELECTION
        self.assertIn('"CURRENT_SELECTION"', core_src)
        self.assertLess(core_src.index('"DEFAULT": {'), core_src.index('"CURRENT_SELECTION"'))
        # angular_spring_scale allows 0.000 with 3 decimals & hot-reload is wired in chain.py
        idx_ang = props_src.index("angular_spring_scale: FloatProperty(name=")
        ang_snippet = props_src[idx_ang : idx_ang + 200]
        self.assertIn("min=0.0,", ang_snippet)
        self.assertIn("precision=3", ang_snippet)
        chain_src = (MODULES_DIR / "chain.py").read_text(encoding="utf-8")
        self.assertIn("hot_reload_active_gpu_params", chain_src)
        # All 24 chain-panel fields and 10 built-in presets exist
        for field in (
            "chain_collision_layers",
            "distance_limit_match_mode",
            "distance_limit_multiplier",
            "distance_limit_min_multiplier",
            "distance_limit_neighbor_count",
            "distance_limit_close_loop",
            "distance_limit_tail_guard",
            "distance_limit_layered_mesh",
        ):
            self.assertIn(f'"{field}"', core_src)
        self.assertIn("distance_limit_min_multiplier:", props_src.split("class AYARBS_Settings")[0])
        for key in (
            "DEFAULT", "HAIR", "HAIR_SHORT", "SKIRT", "SKIRT_LAYERED",
            "RIBBON", "CAPE_SLEEVE", "TAIL_EAR", "ACCESSORY", "SOFT_ELASTIC",
        ):
            self.assertIn(f'"{key}": _make_preset_entry(', core_src)
        self.assertIn("chain_collision_layers:", props_src.split("class AYARBS_Settings")[0])
        self.assertIn("AYARBS_OT_apply_mesh_modifiers", reg_src)
        self.assertIn('"rbs.apply_mesh_modifiers"', panel_src)
        self.assertIn("from .chain import _bound_subsurf_modifiers, _has_bound_applicable_modifiers", panel_src)
        gpu_src = (MODULES_DIR / "gpu_solver.py").read_text(encoding="utf-8")
        self.assertIn("def _mute_static_driven_fcurves(", gpu_src)
        self.assertIn("def _restore_muted_fcurves(", gpu_src)
        # Every built-in preset must keep root follow_strength >= 0.40 and 0 <= dl_min_mult <= dl_mult
        import re as _re
        preset_block = core_src.split("_BUILTIN_CHAIN_PRESETS = {")[1].split("\n}")[0]
        follow_vals = [float(m.group(1)) for m in _re.finditer(r"follow_strength=([0-9.]+)", preset_block)]
        self.assertEqual(len(follow_vals), 10)
        for val in follow_vals:
            self.assertGreaterEqual(val, 0.4, f"Built-in preset follow_strength={val} is below 0.40")
        dl_pairs = [
            (float(m.group(1)), float(m.group(2)))
            for m in _re.finditer(r"dl_mult=([0-9.]+),\s*dl_min_mult=([0-9.]+)", preset_block)
        ]
        self.assertEqual(len(dl_pairs), 10)
        for dmax_m, dmin_m in dl_pairs:
            self.assertGreaterEqual(dmin_m, 0.0)
            self.assertLessEqual(dmin_m, dmax_m)


if __name__ == "__main__":
    unittest.main()
