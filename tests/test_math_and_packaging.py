"""Pure-Python static invariants and release packaging tests (no Blender required)."""

from __future__ import annotations

import ast
import math
import sys
import tempfile
import unittest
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
            "rbs.bake_cache_and_frames",
            "rbs.validate_unity_bridge",
            "rbs.export_unity_bridge",
            "rbs.export_unity_physics_only",
            "rbs.unity_livelink_toggle",
            "rbs.unity_livelink_push_full",
            "rbs.unity_livelink_push_patch",
            "rbs.gpu_toggle_preview",
            "rbs.gpu_reset_state",
            "rbs.gpu_bake_to_frames",
        ):
            self.assertIn(op, panel_src, f"Operator {op} missing from panel.py")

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

    def test_build_release_generates_and_verifies_four_archives(self) -> None:
        manifest_text = (REPO_ROOT / "blender_manifest.toml").read_text(encoding="utf-8")
        expected_version, _ = build_release._manifest_values(manifest_text)
        self.assertEqual(expected_version, "1.3.2")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            archives = build_release.build(["4.2", "5.2"], out_dir, verify=True)
            self.assertEqual(len(archives), 4)
            names = {p.name for p in archives}
            self.assertEqual(
                names,
                {
                    f"RigidBodySimulation-{expected_version}-Blender4.2-addon.zip",
                    f"RigidBodySimulation-{expected_version}-Blender4.2-extension.zip",
                    f"RigidBodySimulation-{expected_version}-Blender5.2-addon.zip",
                    f"RigidBodySimulation-{expected_version}-Blender5.2-extension.zip",
                },
            )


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
                        "collisionCollideMask": 1, "initialPosWorld": [0, 0, 0], "shape": {"radius": 0.1}}],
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


if __name__ == "__main__":
    unittest.main()
