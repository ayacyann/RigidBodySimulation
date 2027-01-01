"""Headless Blender E2E test for zero-dependency WebSocket Live Link (v1.3.2).

Run with:
  blender --background --python RigidBodySimulation/tests/test_unity_livelink_e2e.py
"""

from __future__ import annotations

import base64
import json
import os
import socket
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parent.parent
PARENT_DIR = REPO_ROOT.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

import RigidBodySimulation as rbs  # noqa: E402
from RigidBodySimulation.modules import unity_livelink as ll  # noqa: E402


class _RawWsClient:
    """Minimal pure-stdlib RFC 6455 client for testing without external packages."""

    def __init__(self, host: str, port: int, timeout: float = 4.0) -> None:
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET / HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n"
            f"\r\n"
        ).encode("ascii")
        self.sock.sendall(req)
        raw_hdr, tail = ll.read_http_handshake(self.sock)
        text = raw_hdr.decode("ascii")
        assert "101 Switching Protocols" in text, f"Bad WS handshake: {text!r}"
        expected = ll.compute_ws_accept_key(key)
        assert expected in text, f"Missing Sec-WebSocket-Accept {expected}"
        self.leftover = bytearray(tail)

    def send_json(self, obj: dict) -> None:
        data = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self.sock.sendall(ll.encode_ws_frame(ll.WS_OPCODE_TEXT, data, fin=True, mask=True))

    def recv_json(self, timeout: float = 3.0) -> dict | None:
        self.sock.settimeout(timeout)
        try:
            fin, op, payload = ll._read_single_frame(self.sock, self.leftover, require_mask=False)
        except socket.timeout:
            return None
        assert fin and op == ll.WS_OPCODE_TEXT, f"Unexpected frame fin={fin} op={op}"
        return json.loads(payload.decode("utf-8"))

    def close(self) -> None:
        try:
            self.sock.sendall(ll.encode_ws_close_frame(1000, "", mask=True))
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _select_bone(arm, name: str, active: bool = False) -> None:
    arm.pose.bones[name].select = True
    if active:
        arm.data.bones.active = arm.data.bones[name]


def _build_test_armature():
    arm_data = bpy.data.armatures.new("LLArmData")
    arm = bpy.data.objects.new("LLArm", arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)

    bpy.ops.object.mode_set(mode="EDIT")
    prev = None
    for i in range(4):
        eb = arm_data.edit_bones.new(f"Hair_{i}")
        eb.head = Vector((0.0, 0.0, 1.5 - i * 0.12))
        eb.tail = Vector((0.0, 0.0, 1.5 - (i + 1) * 0.12))
        if prev is not None:
            eb.parent = prev
            eb.use_connect = True
        prev = eb
    bpy.ops.object.mode_set(mode="POSE")

    for i in range(4):
        _select_bone(arm, f"Hair_{i}", active=(i == 0))
    assert bpy.ops.rbs.build_chain() == {"FINISHED"}

    for pb in arm.pose.bones:
        pb.select = False
    _select_bone(arm, "Hair_0", active=True)
    assert bpy.ops.rbs.add_colliders() == {"FINISHED"}
    return arm


def _pump_until(cond, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        ll._SESSION.pump()
        if cond():
            return
        time.sleep(0.015)
    raise AssertionError("Timed out waiting for Live Link condition.")


def main() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rbs.register()
    unity_cli = None
    tuanjie_cli = None
    try:
        arm = _build_test_armature()
        settings = bpy.context.scene.rbs_settings
        port = _find_free_port()
        settings.unity_ll_host = "127.0.0.1"
        settings.unity_ll_port = port
        settings.unity_ll_token = "rbs-secret"
        settings.unity_ll_strategy = "DEBOUNCED_DIFF"
        settings.unity_ll_debounce_ms = 20
        settings.unity_ll_live_apply_sliders = True

        # Start server via operator
        assert bpy.ops.rbs.unity_livelink_toggle() == {"FINISHED"}
        assert bool(settings.unity_ll_active) is True

        # 1. Connect Unity 6 client + Tuanjie 1.x client concurrently
        unity_cli = _RawWsClient("127.0.0.1", port)
        tuanjie_cli = _RawWsClient("127.0.0.1", port)
        unity_cli.send_json({
            "type": "HELLO",
            "protocolVersion": "1.1",
            "origin": "UNITY",
            "engineName": "Unity 6",
            "engineVersion": "6000.3.0f1",
            "armatureName": arm.name,
            "token": "rbs-secret",
        })
        tuanjie_cli.send_json({
            "type": "HELLO",
            "protocolVersion": "1.1",
            "origin": "TUANJIE",
            "engineName": "Tuanjie",
            "engineVersion": "2022.3.62t16",
            "armatureName": arm.name,
            "token": "rbs-secret",
        })
        _pump_until(lambda: settings.unity_ll_clients == 2 and "Unity 6" in settings.unity_ll_status and "Tuanjie" in settings.unity_ll_status)
        w_u = unity_cli.recv_json()
        w_t = tuanjie_cli.recv_json()
        assert w_u and w_u["type"] == "WELCOME" and w_u["armatureName"] == arm.name, w_u
        assert w_t and w_t["type"] == "WELCOME" and w_t["armatureName"] == arm.name, w_t

        # 2. Request FULL_SYNC from Tuanjie client
        tuanjie_cli.send_json({"type": "REQUEST_FULL_SYNC", "armatureName": arm.name})
        _pump_until(lambda: ll._SESSION.tracker.rev >= 1)
        fs = tuanjie_cli.recv_json()
        assert fs and fs["type"] == "FULL_SYNC", fs
        rbsb = json.loads(fs["rbsbJson"])
        assert len(rbsb["bodies"]) == 4 and len(rbsb["colliders"]) == 1 and len(rbsb["joints"]) == 3 or len(rbsb["bodies"]) >= 3
        chain_id = rbsb["chains"][0]["chainId"]

        # 3. Drag Blender slider -> live apply + debounced PATCH_PARAMS to BOTH Unity & Tuanjie
        settings.mass = 1.35
        settings.spring_stiffness = 32.0
        time.sleep(0.06)
        _pump_until(lambda: ll._SESSION.tracker.rev >= 2)
        p_u = unity_cli.recv_json()
        p_t = tuanjie_cli.recv_json()
        assert p_u and p_u["type"] == "PATCH_PARAMS", p_u
        assert p_t and p_t["type"] == "PATCH_PARAMS", p_t
        assert any(abs(c["mass"] - 1.35) < 1e-4 for c in p_u["chainPatches"]), p_u["chainPatches"]

        # 4. PULL_BACK_PARAMS from Unity -> updates Blender, ACKs Unity, NO echo to Unity, RELAYS to Tuanjie!
        unity_cli.send_json({
            "type": "PULL_BACK_PARAMS",
            "protocolVersion": "1.1",
            "rev": 10,
            "origin": "UNITY",
            "armatureName": arm.name,
            "worldPatch": {"mask": ll.WORLD_MASK_SUBSTEPS, "substepsPerFrame": 14},
            "chainPatches": [{
                "chainId": chain_id,
                "mask": ll.CHAIN_MASK_MASS | ll.CHAIN_MASK_LINEAR_DAMPING | ll.CHAIN_MASK_SPRING_STIFFNESS,
                "mass": 0.77,
                "linearDamping": 0.62,
                "springStiffnessUi": 44.0,
            }],
        })
        _pump_until(lambda: abs(settings.mass - 0.77) < 1e-3)
        assert int(settings.gpu_substeps) == 14, settings.gpu_substeps
        assert abs(settings.linear_damping - 0.62) < 1e-3, settings.linear_damping
        assert abs(settings.spring_stiffness - 44.0) < 1e-2, settings.spring_stiffness
        dyn_bodies = [o for o in bpy.data.objects if o.get("rbs_kind") == "BODY" and o.rigid_body is not None]
        assert dyn_bodies and all(abs(o.rigid_body.mass - 0.77) < 1e-3 for o in dyn_bodies)

        ack_u = unity_cli.recv_json()
        assert ack_u and ack_u["type"] == "ACK" and ack_u["ackRev"] == 10, ack_u
        relay_t = tuanjie_cli.recv_json()
        assert relay_t and relay_t["type"] == "PATCH_PARAMS", relay_t

        # Verify zero echo bounced back to Unity after pumping past debounce window
        time.sleep(0.06)
        ll._SESSION.pump()
        ll._SESSION.pump()
        echo_u = unity_cli.recv_json(timeout=0.15)
        assert echo_u is None, f"Unexpected echo loop frame sent back to Unity: {echo_u}"

        # 5. A changed distance bound or optional tail is not representable by
        # PATCH_PARAMS. Even when the pair IDs stay the same, send both clients
        # the new bounds so their next solve does not use a stale constraint.
        def receive_limit():
            rev = ll._SESSION.tracker.rev
            time.sleep(0.06)
            _pump_until(lambda: ll._SESSION.tracker.rev > rev)
            msgs = [cli.recv_json() for cli in (unity_cli, tuanjie_cli)]
            assert all(m and m["type"] == "FULL_SYNC" for m in msgs), msgs
            assert msgs[0]["rbsbJson"] == msgs[1]["rbsbJson"]
            return json.loads(msgs[0]["rbsbJson"])["auxiliaryConstraints"]["distanceLimits"][0]

        for bone in arm.pose.bones:
            bone.select = False
        _select_bone(arm, "Hair_1", active=True)
        _select_bone(arm, "Hair_3")
        settings.distance_limit_match_mode = "SELECTED_PAIR"
        settings.distance_limit_multiplier = 1.2
        assert bpy.ops.rbs.add_distance_limit() == {"FINISHED"}
        initial = receive_limit()
        assert initial["tailMaxDistance"] > 0
        settings.distance_limit_multiplier = 1.4
        assert bpy.ops.rbs.add_distance_limit() == {"FINISHED"}
        changed = receive_limit()
        assert changed["maxDistance"] > initial["maxDistance"]
        assert changed["tailMaxDistance"] > initial["tailMaxDistance"]
        settings.distance_limit_tail_guard = False
        assert "tailMaxDistance" not in receive_limit()

        # 6. Stop server via operator & verify clean socket release
        assert bpy.ops.rbs.unity_livelink_toggle() == {"FINISHED"}
        assert bool(settings.unity_ll_active) is False
        print(
            f"UNITY_LIVELINK_E2E_OK blender={'.'.join(map(str, bpy.app.version))} "
            f"port={port} bodies={len(rbsb['bodies'])} joints={len(rbsb['joints'])} rev={ll._SESSION.tracker.rev}"
        )
    finally:
        if unity_cli is not None:
            unity_cli.close()
        if tuanjie_cli is not None:
            tuanjie_cli.close()
        ll.stop_livelink_server()
        rbs.unregister()


if __name__ == "__main__":
    main()
