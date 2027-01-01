"""Zero-dependency RFC 6455 WebSocket Live Link server for Blender <-> Unity/Tuanjie.

Supports bidirectional real-time physics parameter hot-tuning without any external
Python packages (pure stdlib ``socket`` / ``hashlib`` / ``base64`` / ``threading``).

All RFC 6455 framing, handshake, snapshot diffing, dirty tracking, and the
``RbsWebSocketServer`` class work cleanly without ``bpy`` so they can be verified
in standalone Python unit tests and cross-process .NET ``ClientWebSocket`` tests.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import queue
import socket
import struct
import threading
import time
import uuid

LIVELINK_PROTOCOL_VERSION = "1.1"
LIVELINK_DEFAULT_HOST = "127.0.0.1"
LIVELINK_DEFAULT_PORT = 28741
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
MAX_WS_HANDSHAKE_BYTES = 16384
MAX_WS_FRAME_BYTES = 16 * 1024 * 1024
MAX_WS_CLIENTS = 8

WS_OPCODE_CONT = 0x0
WS_OPCODE_TEXT = 0x1
WS_OPCODE_BINARY = 0x2
WS_OPCODE_CLOSE = 0x8
WS_OPCODE_PING = 0x9
WS_OPCODE_PONG = 0xA

STRATEGY_DEBOUNCED_DIFF = "DEBOUNCED_DIFF"
STRATEGY_CONTINUOUS_STREAM = "CONTINUOUS_STREAM"
STRATEGY_ON_RELEASE_COMMIT = "ON_RELEASE_COMMIT"
STRATEGY_MANUAL_ONLY = "MANUAL_ONLY"
VALID_STRATEGIES = (
    STRATEGY_DEBOUNCED_DIFF,
    STRATEGY_CONTINUOUS_STREAM,
    STRATEGY_ON_RELEASE_COMMIT,
    STRATEGY_MANUAL_ONLY,
)

# Explicit field bitmasks (must match C# RbsLiveLinkMasks 1:1)
WORLD_MASK_GRAVITY = 1 << 0
WORLD_MASK_SUBSTEPS = 1 << 1
WORLD_MASK_SOLVER_ITERS = 1 << 2
WORLD_MASK_LIN_STIFF_SCALE = 1 << 3
WORLD_MASK_ANG_STIFF_SCALE = 1 << 4
WORLD_MASK_DAMPING_SCALE = 1 << 5
WORLD_MASK_INERTIA_INFLATION = 1 << 6
WORLD_MASK_GLOBAL_STIFFNESS = 1 << 7
WORLD_MASK_GLOBAL_DAMPING = 1 << 8
WORLD_MASK_JOINT_DAMPING = 1 << 9

CHAIN_MASK_MASS = 1 << 0
CHAIN_MASK_LINEAR_DAMPING = 1 << 1
CHAIN_MASK_ANGULAR_DAMPING = 1 << 2
CHAIN_MASK_FOLLOW_STRENGTH = 1 << 3
CHAIN_MASK_SPRING_STIFFNESS = 1 << 4
CHAIN_MASK_SPRING_DAMPING = 1 << 5
CHAIN_MASK_ANGULAR_SPRING_SCALE = 1 << 6
CHAIN_MASK_USE_ANGLE_LIMIT = 1 << 7
CHAIN_MASK_MAX_SWING = 1 << 8
CHAIN_MASK_MAX_TWIST = 1 << 9
CHAIN_MASK_COLLISION_MASK = 1 << 10

BODY_MASK_MASS = 1 << 0
BODY_MASK_LINEAR_DAMPING = 1 << 1
BODY_MASK_ANGULAR_DAMPING = 1 << 2
BODY_MASK_FRICTION = 1 << 3
BODY_MASK_RESTITUTION = 1 << 4
BODY_MASK_FOLLOW_STRENGTH = 1 << 5
BODY_MASK_LAYER_MASK = 1 << 6
BODY_MASK_COLLIDE_MASK = 1 << 7
BODY_MASK_LIMIT_DISTANCE = 1 << 8

JOINT_MASK_LIN_STIFFNESS = 1 << 0
JOINT_MASK_LIN_DAMPING = 1 << 1
JOINT_MASK_ANG_STIFFNESS = 1 << 2
JOINT_MASK_ANG_DAMPING = 1 << 3
JOINT_MASK_USE_ANGLE_LIMIT = 1 << 4
JOINT_MASK_MAX_SWING = 1 << 5
JOINT_MASK_MAX_TWIST = 1 << 6
JOINT_MASK_XPBD_DIRECT = 1 << 7

COLLIDER_MASK_FRICTION = 1 << 0
COLLIDER_MASK_RESTITUTION = 1 << 1
COLLIDER_MASK_MARGIN = 1 << 2
COLLIDER_MASK_LAYER_MASK = 1 << 3

_SPRING_SCALE = 10000.0
_MAX_COLLISION_BITS = 20


def _now_ms():
    return int(time.time() * 1000.0)


def _avg3(seq, default=0.0):
    if not seq:
        return float(default)
    n = min(len(seq), 3)
    return sum(float(seq[i]) for i in range(n)) / float(n)


def _float_diff(a, b, eps=1e-5):
    return abs(float(a) - float(b)) > eps


def _vec3_diff(a, b, eps=1e-5):
    return (
        abs(float(a[0]) - float(b[0])) > eps
        or abs(float(a[1]) - float(b[1])) > eps
        or abs(float(a[2]) - float(b[2])) > eps
    )


# ---------------------------------------------------------------------------
# Pure-Python RFC 6455 WebSocket handshake & framing
# ---------------------------------------------------------------------------

class WebSocketProtocolError(Exception):
    """Raised on malformed RFC 6455 handshakes or frames."""

    def __init__(self, message, close_code=1002):
        super().__init__(message)
        self.close_code = int(close_code)


def compute_ws_accept_key(client_key):
    """Compute RFC 6455 ``Sec-WebSocket-Accept`` header value."""
    digest = hashlib.sha1((str(client_key).strip() + WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def parse_http_upgrade_request(raw_bytes):
    """Parse an HTTP/1.1 WebSocket upgrade request and return lower-cased headers."""
    text = raw_bytes.decode("iso-8859-1", errors="replace")
    lines = text.split("\r\n")
    if not lines or not lines[0].upper().startswith("GET "):
        raise WebSocketProtocolError("Expected HTTP GET request line.")
    headers = {}
    for line in lines[1:]:
        if not line:
            break
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    upgrade = headers.get("upgrade", "").lower()
    connection = headers.get("connection", "").lower()
    ws_key = headers.get("sec-websocket-key", "")
    if upgrade != "websocket" or "upgrade" not in connection or not ws_key:
        raise WebSocketProtocolError("Missing required WebSocket upgrade headers.")
    return headers


def build_ws_upgrade_response(client_key):
    """Build HTTP 101 Switching Protocols response bytes."""
    accept = compute_ws_accept_key(client_key)
    resp = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept}\r\n"
        "\r\n"
    )
    return resp.encode("ascii")


def xor_mask_bytes(data, mask_key):
    """Fast RFC 6455 4-byte XOR masking/unmasking using CPython big-int XOR."""
    n = len(data)
    if n == 0:
        return b""
    if len(mask_key) != 4:
        raise ValueError("WebSocket mask key must be 4 bytes.")
    repeated = (mask_key * ((n + 3) // 4))[:n]
    xored = int.from_bytes(data, "little") ^ int.from_bytes(repeated, "little")
    return xored.to_bytes(n, "little")


def encode_ws_frame(opcode, payload=b"", fin=True, mask=False, mask_key=None):
    """Encode a single RFC 6455 WebSocket frame."""
    if isinstance(payload, str):
        payload = payload.encode("utf-8")
    n = len(payload)
    first = (0x80 if fin else 0x00) | (int(opcode) & 0x0F)
    mask_bit = 0x80 if mask else 0x00
    header = bytearray()
    header.append(first)
    if n < 126:
        header.append(mask_bit | n)
    elif n <= 0xFFFF:
        header.append(mask_bit | 126)
        header.extend(struct.pack("!H", n))
    else:
        header.append(mask_bit | 127)
        header.extend(struct.pack("!Q", n))
    if mask:
        key = mask_key if mask_key is not None else os.urandom(4)
        header.extend(key)
        return bytes(header) + xor_mask_bytes(payload, key)
    return bytes(header) + payload


def encode_ws_close_frame(code=1000, reason="", mask=False):
    """Encode an RFC 6455 Close control frame."""
    body = struct.pack("!H", int(code) & 0xFFFF) + str(reason or "").encode("utf-8")[:123]
    return encode_ws_frame(WS_OPCODE_CLOSE, body, fin=True, mask=mask)


def recv_exact(sock, count):
    """Read exactly ``count`` bytes from ``sock`` or raise ``EOFError``."""
    if count <= 0:
        return b""
    buf = bytearray()
    while len(buf) < count:
        chunk = sock.recv(count - len(buf))
        if not chunk:
            raise EOFError("Socket closed by peer.")
        buf.extend(chunk)
    return bytes(buf)


def read_http_handshake(sock, max_bytes=MAX_WS_HANDSHAKE_BYTES):
    """Read raw HTTP upgrade header block terminating at ``\\r\\n\\r\\n``."""
    buf = bytearray()
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(1024)
        if not chunk:
            raise EOFError("Socket closed during handshake.")
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise WebSocketProtocolError("Handshake header too large.", close_code=1009)
    end = buf.index(b"\r\n\r\n") + 4
    return bytes(buf[:end]), bytes(buf[end:])


def _read_single_frame(sock, leftover, max_bytes=MAX_WS_FRAME_BYTES, require_mask=True):
    """Read a single RFC 6455 frame, consuming any buffered ``leftover`` bytes first."""
    def _take(n):
        if n <= 0:
            return b""
        if len(leftover) >= n:
            out = bytes(leftover[:n])
            del leftover[:n]
            return out
        out = bytearray(leftover)
        leftover.clear()
        out.extend(recv_exact(sock, n - len(out)))
        return bytes(out)

    hdr = _take(2)
    b0, b1 = hdr[0], hdr[1]
    fin = bool(b0 & 0x80)
    rsv = b0 & 0x70
    opcode = b0 & 0x0F
    masked = bool(b1 & 0x80)
    length = b1 & 0x7F

    if rsv != 0:
        raise WebSocketProtocolError("Non-zero RSV bits without negotiated extension.", 1002)
    if require_mask and not masked:
        raise WebSocketProtocolError("Client-to-server frame must be masked.", 1002)
    if opcode >= 0x8 and (not fin or length >= 126):
        raise WebSocketProtocolError("Invalid fragmented or oversized control frame.", 1002)

    if length == 126:
        length = struct.unpack("!H", _take(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", _take(8))[0]
    if length > max_bytes:
        raise WebSocketProtocolError(f"Frame length {length} exceeds cap {max_bytes}.", 1009)

    mask_key = _take(4) if masked else None
    payload = _take(length)
    if masked and mask_key is not None:
        payload = xor_mask_bytes(payload, mask_key)
    return fin, opcode, payload


# ---------------------------------------------------------------------------
# Pure-Python snapshot, topology hash, diffing & real-time update strategy
# ---------------------------------------------------------------------------

def compute_topology_hash(payload):
    """Return deterministic 16-hex digest capturing structural rig topology."""
    bones = [
        (int(b.get("index", 0)), str(b.get("name", "")), int(b.get("parentIndex", -1)))
        for b in payload.get("skeleton", {}).get("bones", [])
    ]
    chains = [str(c.get("chainId", "")) for c in payload.get("chains", [])]
    bodies = [
        (
            int(b.get("id", 0)),
            str(b.get("name", "")),
            int(b.get("boneIndex", -1)),
            int(b.get("chainIndex", -1)),
            str(b.get("kind", "")),
            str(b.get("motionType", "DYNAMIC")),
            str((b.get("shape") or {}).get("type", "BOX")),
        )
        for b in payload.get("bodies", [])
    ]
    colliders = [
        (
            int(c.get("id", 0)),
            str(c.get("name", "")),
            int(c.get("boneIndex", -1)),
            str(c.get("kind", "")),
            str(c.get("followMode", "BONE")),
            str((c.get("shape") or {}).get("type", "CAPSULE")),
        )
        for c in payload.get("colliders", [])
    ]
    joints = [
        (
            int(j.get("id", 0)),
            str(j.get("name", "")),
            int(j.get("bodyAId", -1)),
            int(j.get("bodyBId", -1)),
            int(j.get("chainIndex", -1)),
            bool(j.get("isRootJoint", False)),
            bool(j.get("disableCollision", False)),
        )
        for j in payload.get("joints", [])
    ]
    hash_obj = {"bones": bones, "chains": chains, "bodies": bodies, "colliders": colliders, "joints": joints}
    hash_obj["ignorePairs"] = payload.get("collisionIgnorePairs", [])
    dist_limits = (payload.get("auxiliaryConstraints") or {}).get("distanceLimits") or []
    if dist_limits:
        # PATCH_PARAMS has no pair-limit fields. Include the optional tail
        # anchors, distances and compliance even if the two body IDs are stable.
        hash_obj["distanceLimits"] = [sorted(d.items()) for d in dist_limits]
    raw = json.dumps(
        hash_obj,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def extract_param_snapshot(payload, *, enable_joint_damping=True, global_stiffness=1.0, global_damping=1.0):
    """Extract normalized mutable parameter snapshot from an ``.rbsb`` dict."""
    ws = payload.get("worldSettings") or {}
    xpbd = ws.get("xpbdParams") or {}
    grav = ws.get("gravity") or [0.0, 0.0, -9.81]
    world = {
        "gravity": [float(grav[0]), float(grav[1]), float(grav[2])],
        "substepsPerFrame": int(ws.get("substepsPerFrame", 10)),
        "solverIterations": int(ws.get("solverIterations", 1)),
        "linStiffnessScale": float(xpbd.get("linStiffnessScale", 1.0)),
        "angStiffnessScale": float(xpbd.get("angStiffnessScale", 0.005)),
        "dampingScale": float(xpbd.get("dampingScale", 1.0)),
        "inertiaInflation": float(xpbd.get("inertiaInflation", 0.25)),
        "globalStiffnessScale": float(global_stiffness),
        "globalDampingScale": float(global_damping),
        "enableJointDamping": bool(enable_joint_damping),
    }

    chains = {}
    for c in payload.get("chains", []):
        cid = str(c.get("chainId", ""))
        if not cid:
            continue
        ui = c.get("uiParams") or {}
        chains[cid] = {
            "chainId": cid,
            "mass": float(c.get("baseMass", 0.5)),
            "linearDamping": float(c.get("linearDamping", 0.85)),
            "angularDamping": float(c.get("angularDamping", 0.45)),
            "followStrength": float(c.get("followStrength", 0.5)),
            "springStiffnessUi": float(ui.get("springStiffnessUi", 10.0)),
            "springDampingUi": float(ui.get("springDampingUi", 7.5)),
            "angularSpringScale": float(ui.get("angularSpringScale", 1.0)),
            "useAngleLimit": bool(ui.get("useAngleLimit", True)),
            "maxSwingRad": float(c.get("maxSwingRad", math.radians(45.0))),
            "maxTwistRad": float(c.get("maxTwistRad", math.radians(15.0))),
            "collisionMask": int(c.get("collisionMask", 1 << 19)) & 0xFFFFF,
        }

    chain_ids = [c.get("chainId", "") for c in payload.get("chains", [])]
    bodies = {}
    for b in payload.get("bodies", []):
        key = str(b.get("name", "")) or f"#{b.get('id', 0)}"
        ci = int(b.get("chainIndex", -1))
        lim = b.get("limitDistance") or {}
        lim_dist = float(lim.get("maxDistance", -1.0)) if lim.get("enabled") else -1.0
        bodies[key] = {
            "id": int(b.get("id", 0)),
            "name": str(b.get("name", "")),
            "chainId": chain_ids[ci] if 0 <= ci < len(chain_ids) and b.get("kind", "BODY") == "BODY" else "",
            "mass": float(b.get("mass", 0.0)),
            "linearDamping": float(b.get("linearDamping", 0.0)),
            "angularDamping": float(b.get("angularDamping", 0.0)),
            "friction": float(b.get("friction", 0.5)),
            "restitution": float(b.get("restitution", 0.0)),
            "followStrength": float(b.get("followStrength", 0.5)),
            "collisionLayerMask": int(b.get("collisionLayerMask", 0)) & 0xFFFFF,
            "collisionCollideMask": int(b.get("collisionCollideMask", 0)) & 0xFFFFF,
            "limitMaxDistance": lim_dist,
        }

    joints = {}
    for j in payload.get("joints", []):
        key = str(j.get("name", "")) or f"#{j.get('id', 0)}"
        ls = j.get("linearSpring") or {}
        angs = j.get("angularSpring") or {}
        al = j.get("angularLimit") or {}
        joints[key] = {
            "id": int(j.get("id", 0)),
            "name": str(j.get("name", "")),
            "linStiffness": _avg3(ls.get("bulletStiffness"), 0.0),
            "linDamping": _avg3(ls.get("bulletDamping"), 0.0),
            "angStiffness": _avg3(angs.get("bulletStiffness"), 0.0),
            "angDamping": _avg3(angs.get("bulletDamping"), 0.0),
            "useAngleLimit": any(bool(v) for v in (al.get("enabled") or ())),
            "maxSwingRad": float(al.get("maxSwingRad", 0.0)),
            "maxTwistRad": float(al.get("maxTwistRad", 0.0)),
        }

    colliders = {}
    for c in payload.get("colliders", []):
        key = str(c.get("name", "")) or f"#{c.get('id', 0)}"
        sh = c.get("shape") or {}
        colliders[key] = {
            "id": int(c.get("id", 0)),
            "name": str(c.get("name", "")),
            "friction": float(c.get("friction", 0.5)),
            "restitution": float(c.get("restitution", 0.0)),
            "margin": float(sh.get("margin", 0.0)),
            "collisionLayerMask": int(c.get("collisionLayerMask", 0)) & 0xFFFFF,
        }

    return {
        "topologyHash": compute_topology_hash(payload),
        "world": world,
        "chains": chains,
        "bodies": bodies,
        "joints": joints,
        "colliders": colliders,
    }


def diff_param_snapshots(prev, curr, eps=1e-5):
    """Compute minimal diff between two parameter snapshots.

    Returns ``("NONE", None)``, ``("FULL_SYNC", None)``, or ``("PATCH_PARAMS", patch)``.
    """
    if prev is None:
        return "FULL_SYNC", None
    if prev.get("topologyHash") != curr.get("topologyHash"):
        return "FULL_SYNC", None

    pw, cw = prev["world"], curr["world"]
    w_mask = 0
    if _vec3_diff(pw["gravity"], cw["gravity"], eps):
        w_mask |= WORLD_MASK_GRAVITY
    if int(pw["substepsPerFrame"]) != int(cw["substepsPerFrame"]):
        w_mask |= WORLD_MASK_SUBSTEPS
    if int(pw["solverIterations"]) != int(cw["solverIterations"]):
        w_mask |= WORLD_MASK_SOLVER_ITERS
    if _float_diff(pw["linStiffnessScale"], cw["linStiffnessScale"], eps):
        w_mask |= WORLD_MASK_LIN_STIFF_SCALE
    if _float_diff(pw["angStiffnessScale"], cw["angStiffnessScale"], eps):
        w_mask |= WORLD_MASK_ANG_STIFF_SCALE
    if _float_diff(pw["dampingScale"], cw["dampingScale"], eps):
        w_mask |= WORLD_MASK_DAMPING_SCALE
    if _float_diff(pw["inertiaInflation"], cw["inertiaInflation"], eps):
        w_mask |= WORLD_MASK_INERTIA_INFLATION
    if _float_diff(pw["globalStiffnessScale"], cw["globalStiffnessScale"], eps):
        w_mask |= WORLD_MASK_GLOBAL_STIFFNESS
    if _float_diff(pw["globalDampingScale"], cw["globalDampingScale"], eps):
        w_mask |= WORLD_MASK_GLOBAL_DAMPING
    if bool(pw["enableJointDamping"]) != bool(cw["enableJointDamping"]):
        w_mask |= WORLD_MASK_JOINT_DAMPING

    world_patch = dict(cw, mask=w_mask) if w_mask else {"mask": 0}

    chain_patches = []
    p_chains = prev["chains"]
    for cid, cc in curr["chains"].items():
        pc = p_chains.get(cid)
        if pc is None:
            return "FULL_SYNC", None
        m = 0
        if _float_diff(pc["mass"], cc["mass"], eps):
            m |= CHAIN_MASK_MASS
        if _float_diff(pc["linearDamping"], cc["linearDamping"], eps):
            m |= CHAIN_MASK_LINEAR_DAMPING
        if _float_diff(pc["angularDamping"], cc["angularDamping"], eps):
            m |= CHAIN_MASK_ANGULAR_DAMPING
        if _float_diff(pc["followStrength"], cc["followStrength"], eps):
            m |= CHAIN_MASK_FOLLOW_STRENGTH
        if _float_diff(pc["springStiffnessUi"], cc["springStiffnessUi"], eps):
            m |= CHAIN_MASK_SPRING_STIFFNESS
        if _float_diff(pc["springDampingUi"], cc["springDampingUi"], eps):
            m |= CHAIN_MASK_SPRING_DAMPING
        if _float_diff(pc["angularSpringScale"], cc["angularSpringScale"], eps):
            m |= CHAIN_MASK_ANGULAR_SPRING_SCALE
        if bool(pc["useAngleLimit"]) != bool(cc["useAngleLimit"]):
            m |= CHAIN_MASK_USE_ANGLE_LIMIT
        if _float_diff(pc["maxSwingRad"], cc["maxSwingRad"], eps):
            m |= CHAIN_MASK_MAX_SWING
        if _float_diff(pc["maxTwistRad"], cc["maxTwistRad"], eps):
            m |= CHAIN_MASK_MAX_TWIST
        if int(pc["collisionMask"]) != int(cc["collisionMask"]):
            m |= CHAIN_MASK_COLLISION_MASK
        if m:
            chain_patches.append(dict(cc, mask=m))

    body_patches = []
    # Unity applies the chain patch first. Reassert per-segment overrides even
    # when only the chain's first segment changed since the last snapshot.
    changed_masks = {p["chainId"]: p["collisionMask"] for p in chain_patches
                     if p["mask"] & CHAIN_MASK_COLLISION_MASK}
    p_bodies = prev["bodies"]
    for key, cb in curr["bodies"].items():
        pb = p_bodies.get(key)
        if pb is None:
            return "FULL_SYNC", None
        m = 0
        if _float_diff(pb["mass"], cb["mass"], eps):
            m |= BODY_MASK_MASS
        if _float_diff(pb["linearDamping"], cb["linearDamping"], eps):
            m |= BODY_MASK_LINEAR_DAMPING
        if _float_diff(pb["angularDamping"], cb["angularDamping"], eps):
            m |= BODY_MASK_ANGULAR_DAMPING
        if _float_diff(pb["friction"], cb["friction"], eps):
            m |= BODY_MASK_FRICTION
        if _float_diff(pb["restitution"], cb["restitution"], eps):
            m |= BODY_MASK_RESTITUTION
        if _float_diff(pb["followStrength"], cb["followStrength"], eps):
            m |= BODY_MASK_FOLLOW_STRENGTH
        chain_mask = changed_masks.get(cb.get("chainId"))
        if int(pb["collisionLayerMask"]) != int(cb["collisionLayerMask"]) or (
                chain_mask is not None and chain_mask != cb["collisionLayerMask"]):
            m |= BODY_MASK_LAYER_MASK
        if int(pb["collisionCollideMask"]) != int(cb["collisionCollideMask"]) or (
                chain_mask is not None and chain_mask != cb["collisionCollideMask"]):
            m |= BODY_MASK_COLLIDE_MASK
        if _float_diff(pb["limitMaxDistance"], cb["limitMaxDistance"], eps):
            m |= BODY_MASK_LIMIT_DISTANCE
        if m:
            body_patches.append(dict(cb, mask=m))

    joint_patches = []
    p_joints = prev["joints"]
    for key, cj in curr["joints"].items():
        pj = p_joints.get(key)
        if pj is None:
            return "FULL_SYNC", None
        m = 0
        if _float_diff(pj["linStiffness"], cj["linStiffness"], max(eps, 1e-2)):
            m |= JOINT_MASK_LIN_STIFFNESS
        if _float_diff(pj["linDamping"], cj["linDamping"], max(eps, 1e-2)):
            m |= JOINT_MASK_LIN_DAMPING
        if _float_diff(pj["angStiffness"], cj["angStiffness"], max(eps, 1e-2)):
            m |= JOINT_MASK_ANG_STIFFNESS
        if _float_diff(pj["angDamping"], cj["angDamping"], max(eps, 1e-2)):
            m |= JOINT_MASK_ANG_DAMPING
        if bool(pj["useAngleLimit"]) != bool(cj["useAngleLimit"]):
            m |= JOINT_MASK_USE_ANGLE_LIMIT
        if _float_diff(pj["maxSwingRad"], cj["maxSwingRad"], eps):
            m |= JOINT_MASK_MAX_SWING
        if _float_diff(pj["maxTwistRad"], cj["maxTwistRad"], eps):
            m |= JOINT_MASK_MAX_TWIST
        if m:
            joint_patches.append(dict(cj, mask=m))

    collider_patches = []
    p_cols = prev["colliders"]
    for key, cc in curr["colliders"].items():
        pc = p_cols.get(key)
        if pc is None:
            return "FULL_SYNC", None
        m = 0
        if _float_diff(pc["friction"], cc["friction"], eps):
            m |= COLLIDER_MASK_FRICTION
        if _float_diff(pc["restitution"], cc["restitution"], eps):
            m |= COLLIDER_MASK_RESTITUTION
        if _float_diff(pc["margin"], cc["margin"], eps):
            m |= COLLIDER_MASK_MARGIN
        if int(pc["collisionLayerMask"]) != int(cc["collisionLayerMask"]):
            m |= COLLIDER_MASK_LAYER_MASK
        if m:
            collider_patches.append(dict(cc, mask=m))

    if not (w_mask or chain_patches or body_patches or joint_patches or collider_patches):
        return "NONE", None

    return "PATCH_PARAMS", {
        "topologyHash": curr["topologyHash"],
        "worldPatch": world_patch,
        "chainPatches": chain_patches,
        "bodyPatches": body_patches,
        "jointPatches": joint_patches,
        "colliderPatches": collider_patches,
    }


def diff_pose_snapshot(prev_bones, curr_bones, pos_eps=5e-4, quat_dot_eps=1.5e-6, force_full=False):
    """Filter pose bones down to those whose position or orientation changed beyond epsilon."""
    if force_full or prev_bones is None or len(prev_bones) != len(curr_bones):
        return True, list(curr_bones)
    pos_eps_sq = pos_eps * pos_eps
    changed = []
    for pb, cb in zip(prev_bones, curr_bones):
        if pb["name"] != cb["name"]:
            return True, list(curr_bones)
        pp, cp = pb["pos"], cb["pos"]
        dx = cp[0] - pp[0]
        dy = cp[1] - pp[1]
        dz = cp[2] - pp[2]
        if dx * dx + dy * dy + dz * dz > pos_eps_sq:
            changed.append(cb)
            continue
        pr, cr = pb["rot"], cb["rot"]
        dot = abs(pr[0] * cr[0] + pr[1] * cr[1] + pr[2] * cr[2] + pr[3] * cr[3])
        if 1.0 - min(dot, 1.0) > quat_dot_eps:
            changed.append(cb)
    return False, changed


class LiveLinkDirtyTracker:
    """Coalescing dirty tracker implementing all 4 real-time update strategies."""

    def __init__(self, strategy=STRATEGY_DEBOUNCED_DIFF, debounce_ms=50, pose_hz=30.0):
        self.strategy = strategy if strategy in VALID_STRATEGIES else STRATEGY_DEBOUNCED_DIFF
        self.debounce_ms = max(10, int(debounce_ms))
        self.pose_hz = max(1.0, min(float(pose_hz), 120.0))
        self.rev = 0
        self.last_snapshot = None
        self.last_pose = None
        self.last_pose_frame = None
        self._dirty = False
        self._force_full = False
        self._dirty_first_ts = 0.0
        self._dirty_last_ts = 0.0
        self._last_param_flush_ts = 0.0
        self._pose_dirty = False
        self._last_pose_flush_ts = 0.0

    def configure(self, strategy=None, debounce_ms=None, pose_hz=None):
        if strategy in VALID_STRATEGIES:
            self.strategy = strategy
        if debounce_ms is not None:
            self.debounce_ms = max(10, int(debounce_ms))
        if pose_hz is not None:
            self.pose_hz = max(1.0, min(float(pose_hz), 120.0))

    def reset(self):
        self.last_snapshot = None
        self.last_pose = None
        self.last_pose_frame = None
        self._dirty = False
        self._force_full = False
        self._pose_dirty = False

    def next_rev(self):
        self.rev += 1
        return self.rev

    def mark_dirty(self, now=None, force_full=False):
        ts = time.monotonic() if now is None else float(now)
        if not self._dirty:
            self._dirty_first_ts = ts
        self._dirty_last_ts = ts
        self._dirty = True
        if force_full:
            self._force_full = True

    def mark_pose_dirty(self):
        self._pose_dirty = True

    def should_flush_params(self, now=None):
        if not self._dirty:
            return False
        if self.strategy == STRATEGY_MANUAL_ONLY:
            return False
        ts = time.monotonic() if now is None else float(now)
        if self.strategy == STRATEGY_CONTINUOUS_STREAM:
            interval = min(self.debounce_ms, 25) * 0.001
            return (ts - self._last_param_flush_ts) >= interval
        if self.strategy == STRATEGY_ON_RELEASE_COMMIT:
            wait = max(self.debounce_ms, 180) * 0.001
            return (ts - self._dirty_last_ts) >= wait
        # DEBOUNCED_DIFF: coalesce bursts AND guarantee upper latency bound while dragging
        wait = self.debounce_ms * 0.001
        quiet_ready = (ts - self._dirty_last_ts) >= wait
        max_wait_ready = (ts - self._dirty_first_ts) >= (wait * 2.0) and (ts - self._last_param_flush_ts) >= wait
        return quiet_ready or max_wait_ready

    def should_flush_pose(self, now=None):
        if not self._pose_dirty:
            return False
        ts = time.monotonic() if now is None else float(now)
        return (ts - self._last_pose_flush_ts) >= (1.0 / self.pose_hz)

    def consume_param_flush(self, curr_snapshot, now=None):
        ts = time.monotonic() if now is None else float(now)
        force = self._force_full
        self._dirty = False
        self._force_full = False
        self._last_param_flush_ts = ts
        if force or self.last_snapshot is None:
            self.last_snapshot = curr_snapshot
            return "FULL_SYNC", None
        kind, patch = diff_param_snapshots(self.last_snapshot, curr_snapshot)
        if kind != "NONE":
            self.last_snapshot = curr_snapshot
        return kind, patch

    def consume_pose_flush(self, frame, curr_bones, now=None, force_full=False):
        ts = time.monotonic() if now is None else float(now)
        self._pose_dirty = False
        self._last_pose_flush_ts = ts
        jump = self.last_pose_frame is None or abs(float(frame) - float(self.last_pose_frame)) > 2.5
        is_full, delta = diff_pose_snapshot(self.last_pose, curr_bones, force_full=(force_full or jump))
        if delta or is_full:
            self.last_pose = list(curr_bones)
            self.last_pose_frame = float(frame)
        return is_full, delta

    def record_applied_snapshot(self, curr_snapshot, *, rev=None):
        """Anti-echo barrier: store snapshot immediately after applying remote mutation."""
        self.last_snapshot = curr_snapshot
        self._dirty = False
        self._force_full = False
        if rev is not None and int(rev) > self.rev:
            self.rev = int(rev)


# ---------------------------------------------------------------------------
# Multi-client zero-dependency RFC 6455 TCP Server
# ---------------------------------------------------------------------------

class _WsClientConn:
    def __init__(self, client_id, sock, addr):
        self.client_id = client_id
        self.sock = sock
        self.addr = addr
        self.send_lock = threading.Lock()
        self.alive = True
        self.authenticated = False
        self.engine_name = "Unknown"
        self.engine_version = ""
        self.origin = "UNITY"
        self.thread = None

    def send_frame(self, opcode, payload=b""):
        if not self.alive:
            return False
        raw = encode_ws_frame(opcode, payload, fin=True, mask=False)
        try:
            with self.send_lock:
                self.sock.sendall(raw)
            return True
        except OSError:
            self.alive = False
            return False

    def send_close(self, code=1000, reason=""):
        if not self.alive:
            return
        self.alive = False
        try:
            with self.send_lock:
                self.sock.sendall(encode_ws_close_frame(code, reason, mask=False))
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


class RbsWebSocketServer:
    """Thread-safe multi-client RFC 6455 WebSocket server with main-thread inbox queue."""

    def __init__(self, host=LIVELINK_DEFAULT_HOST, port=LIVELINK_DEFAULT_PORT, auth_token="", max_clients=MAX_WS_CLIENTS):
        self.host = str(host or LIVELINK_DEFAULT_HOST)
        self.port = int(port)
        self.bound_port = 0
        self.auth_token = str(auth_token or "")
        self.max_clients = max(1, int(max_clients))
        self.inbox = queue.Queue(maxsize=1024)
        self._stop_event = threading.Event()
        self._listen_sock = None
        self._accept_thread = None
        self._clients_lock = threading.Lock()
        self._clients = {}
        self.running = False
        self.last_error = ""

    def start(self):
        if self.running:
            return True
        self._stop_event.clear()
        self.last_error = ""
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((self.host, self.port))
            sock.listen(8)
            sock.settimeout(0.25)
        except OSError as exc:
            self.last_error = str(exc)
            try:
                sock.close()
            except OSError:
                pass
            raise
        self._listen_sock = sock
        self.bound_port = int(sock.getsockname()[1])
        self.running = True
        self._accept_thread = threading.Thread(
            target=self._accept_loop,
            name=f"RbsLiveLinkAccept-{self.bound_port}",
            daemon=True,
        )
        self._accept_thread.start()
        return True

    def stop(self):
        self._stop_event.set()
        self.running = False
        ls = self._listen_sock
        self._listen_sock = None
        if ls is not None:
            try:
                ls.close()
            except OSError:
                pass
        with self._clients_lock:
            conns = list(self._clients.values())
            self._clients.clear()
        for conn in conns:
            conn.send_close(1001, "Server stopping")
        if self._accept_thread is not None and self._accept_thread.is_alive():
            self._accept_thread.join(timeout=1.0)
        self._accept_thread = None
        for conn in conns:
            if conn.thread is not None and conn.thread.is_alive():
                conn.thread.join(timeout=0.5)
        self.bound_port = 0

    def client_count(self):
        with self._clients_lock:
            return len(self._clients)

    def client_summaries(self):
        with self._clients_lock:
            return [
                f"{c.engine_name} {c.engine_version}".strip() or c.client_id
                for c in self._clients.values()
                if c.alive
            ]

    def set_client_meta(self, client_id, *, authenticated=None, engine_name=None, engine_version=None, origin=None):
        with self._clients_lock:
            conn = self._clients.get(client_id)
            if conn is None:
                return
            if authenticated is not None:
                conn.authenticated = bool(authenticated)
            if engine_name is not None:
                conn.engine_name = str(engine_name)
            if engine_version is not None:
                conn.engine_version = str(engine_version)
            if origin is not None:
                conn.origin = str(origin)

    def close_client(self, client_id, code=1000, reason=""):
        with self._clients_lock:
            conn = self._clients.pop(client_id, None)
        if conn is not None:
            conn.send_close(code, reason)

    def send_json(self, client_id, obj):
        with self._clients_lock:
            conn = self._clients.get(client_id)
        if conn is None:
            return False
        raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return conn.send_frame(WS_OPCODE_TEXT, raw)

    def broadcast_json(self, obj, exclude_client_id=None, only_authenticated=True):
        raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        with self._clients_lock:
            targets = [
                c for cid, c in self._clients.items()
                if cid != exclude_client_id and c.alive and (not only_authenticated or not self.auth_token or c.authenticated)
            ]
        sent = 0
        for conn in targets:
            if conn.send_frame(WS_OPCODE_TEXT, raw):
                sent += 1
        return sent

    def _enqueue(self, event_type, client_id, payload):
        try:
            self.inbox.put_nowait((event_type, client_id, payload))
        except queue.Full:
            # Drop oldest message only when saturated by high-frequency pose/slider bursts
            try:
                self.inbox.get_nowait()
                self.inbox.put_nowait((event_type, client_id, payload))
            except queue.Empty:
                pass

    def _accept_loop(self):
        while not self._stop_event.is_set():
            ls = self._listen_sock
            if ls is None:
                break
            try:
                client_sock, addr = ls.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with self._clients_lock:
                too_many = len(self._clients) >= self.max_clients
            if too_many:
                try:
                    client_sock.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n")
                    client_sock.close()
                except OSError:
                    pass
                continue
            cid = f"cli-{uuid.uuid4().hex[:8]}"
            conn = _WsClientConn(cid, client_sock, addr)
            t = threading.Thread(
                target=self._client_loop,
                args=(conn,),
                name=f"RbsLiveLinkClient-{cid}",
                daemon=True,
            )
            conn.thread = t
            t.start()

    def _client_loop(self, conn):
        sock = conn.sock
        registered = False
        try:
            sock.settimeout(5.0)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            raw_hdr, tail = read_http_handshake(sock)
            headers = parse_http_upgrade_request(raw_hdr)
            sock.sendall(build_ws_upgrade_response(headers["sec-websocket-key"]))
            sock.settimeout(0.5)
            conn.authenticated = not bool(self.auth_token)
            with self._clients_lock:
                self._clients[conn.client_id] = conn
            registered = True
            self._enqueue("CONNECTED", conn.client_id, {"addr": f"{conn.addr[0]}:{conn.addr[1]}"})

            leftover = bytearray(tail)
            frag_opcode = None
            frag_buf = bytearray()

            while not self._stop_event.is_set() and conn.alive:
                try:
                    fin, opcode, payload = _read_single_frame(sock, leftover, require_mask=True)
                except socket.timeout:
                    continue
                if opcode == WS_OPCODE_PING:
                    conn.send_frame(WS_OPCODE_PONG, payload)
                    continue
                if opcode == WS_OPCODE_PONG:
                    continue
                if opcode == WS_OPCODE_CLOSE:
                    conn.send_close(1000, "")
                    break

                if opcode == WS_OPCODE_CONT:
                    if frag_opcode is None:
                        raise WebSocketProtocolError("Unexpected continuation frame.", 1002)
                    if len(frag_buf) + len(payload) > MAX_WS_FRAME_BYTES:
                        raise WebSocketProtocolError("Fragmented message too large.", 1009)
                    frag_buf.extend(payload)
                    if fin:
                        full_op = frag_opcode
                        full_data = bytes(frag_buf)
                        frag_opcode = None
                        frag_buf.clear()
                        self._handle_data_message(conn, full_op, full_data)
                elif opcode in (WS_OPCODE_TEXT, WS_OPCODE_BINARY):
                    if frag_opcode is not None:
                        raise WebSocketProtocolError("New data frame while fragmented message open.", 1002)
                    if fin:
                        self._handle_data_message(conn, opcode, payload)
                    else:
                        frag_opcode = opcode
                        frag_buf.clear()
                        frag_buf.extend(payload)
                else:
                    raise WebSocketProtocolError(f"Unsupported opcode {opcode:#x}.", 1002)
        except WebSocketProtocolError as exc:
            if registered:
                conn.send_close(exc.close_code, str(exc))
            else:
                try:
                    sock.sendall(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n")
                except OSError:
                    pass
        except (EOFError, OSError):
            pass
        finally:
            conn.alive = False
            try:
                sock.close()
            except OSError:
                pass
            if registered:
                with self._clients_lock:
                    self._clients.pop(conn.client_id, None)
                self._enqueue("DISCONNECTED", conn.client_id, {})

    def _handle_data_message(self, conn, opcode, data):
        if opcode != WS_OPCODE_TEXT:
            return
        try:
            msg = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self.send_json(conn.client_id, {
                "type": "ERROR",
                "protocolVersion": LIVELINK_PROTOCOL_VERSION,
                "origin": "BLENDER",
                "timestampMs": _now_ms(),
                "message": f"Invalid JSON frame: {exc}",
            })
            return
        if isinstance(msg, dict):
            self._enqueue("MESSAGE", conn.client_id, msg)


# ---------------------------------------------------------------------------
# Blender runtime integration (safe to import without bpy)
# ---------------------------------------------------------------------------

try:
    import bpy  # type: ignore
    from bpy.app.handlers import persistent as _persistent  # type: ignore
except ImportError:
    bpy = None

    def _persistent(fn):
        return fn


def notify_livelink_dirty(reason="PARAM", force_full=False):
    """Lightweight notification safe to call from any Blender callback."""
    if _SESSION is None or not _SESSION.is_running() or _SESSION.applying_remote:
        return
    if reason == "POSE":
        _SESSION.tracker.mark_pose_dirty()
    else:
        _SESSION.tracker.mark_dirty(force_full=force_full)


def stop_livelink_server():
    """Stop active Live Link WebSocket server and unregister main-thread timer."""
    if _SESSION is not None:
        _SESSION.stop()


def is_livelink_running():
    return _SESSION is not None and _SESSION.is_running()


def _tag_view3d_redraw():
    if bpy is None:
        return
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for win in wm.windows:
        scr = getattr(win, "screen", None)
        if scr is None:
            continue
        for area in scr.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _mask_to_bits(mask_int, count=_MAX_COLLISION_BITS):
    m = int(mask_int)
    return [bool(m & (1 << i)) for i in range(count)]


if bpy is not None:
    from .core import (
        BODY_LIMIT_DISTANCE_PREFIX,
        DAMPED_FOLLOW_PREFIX,
        SPRING_PARAMETER_SCALE,
        _apply_constraint_angle_limits,
        _apply_layers_to_objects,
        _clamp_swing_twist_rad,
        _invalidate_ui_cache,
        _is_root_joint_object,
        _lerp_taper,
        _safe_root_damping_factor,
        _selected_bone_names,
        _sync_collider_layers,
    )
    from .unity_bridge import (
        RBSB_PLUGIN_VERSION,
        bits_to_collision_mask,
        collect_armature_rbsb,
        quat_normalize_wxyz,
        resolve_target_armature,
    )

    def _find_live_armature(context, preferred_name=""):
        if preferred_name:
            cand = bpy.data.objects.get(preferred_name)
            if cand is not None and cand.type == "ARMATURE":
                return cand
        arm = resolve_target_armature(context)
        if arm is not None:
            return arm
        for obj in bpy.data.objects:
            if obj.type == "ARMATURE":
                return obj
        return None

    def _collect_fast_snapshot(scene, arm):
        """Read mutable physics parameters in <0.5 ms without mutating scene frame/mode."""
        settings = getattr(scene, "rbs_settings", None)
        rbw = getattr(scene, "rigidbody_world", None)
        grav = getattr(scene, "gravity", (0.0, 0.0, -9.81))
        is_gpu = settings is not None and str(getattr(settings, "solver_backend", "BULLET_CPU")) == "XPBD_GPU"
        substeps = int(getattr(settings, "gpu_substeps", 10)) if is_gpu else int(
            getattr(rbw, "substeps_per_frame", getattr(settings, "bake_substeps_per_frame", 10)) if rbw else 10
        )
        iters = int(getattr(settings, "gpu_constraint_iters", 1)) if is_gpu else int(
            getattr(rbw, "solver_iterations", getattr(settings, "bake_solver_iterations", 10)) if rbw else 10
        )
        world = {
            "gravity": [float(grav[0]), float(grav[1]), float(grav[2])],
            "substepsPerFrame": substeps,
            "solverIterations": iters,
            "linStiffnessScale": float(getattr(settings, "gpu_lin_stiff_scale", 1.0)) if settings else 1.0,
            "angStiffnessScale": float(getattr(settings, "gpu_ang_stiff_scale", 0.005)) if settings else 0.005,
            "dampingScale": float(getattr(settings, "gpu_damping_scale", 1.0)) if settings else 1.0,
            "inertiaInflation": float(getattr(settings, "gpu_inertia_inflation", 0.25)) if settings else 0.25,
            "globalStiffnessScale": 1.0,
            "globalDampingScale": 1.0,
            "enableJointDamping": bool(getattr(settings, "gpu_joint_damping", True)) if settings else True,
        }

        body_objs = []
        col_objs = []
        joint_objs = []
        distance_pairs = []
        for obj in bpy.data.objects:
            if not obj.get("rbs_generated") or obj.get("rbs_armature") != arm.name:
                continue
            kind = str(obj.get("rbs_kind", ""))
            if kind in ("BODY", "ANCHOR") and obj.rigid_body is not None:
                body_objs.append(obj)
            elif (kind == "COLLIDER" and obj.rigid_body is not None and obj.rigid_body.type == "PASSIVE"
                  and str(obj.get("rbs_bone", "")) in arm.data.bones):
                col_objs.append(obj)
            elif kind == "CONSTRAINT" and obj.rigid_body_constraint is not None:
                joint_objs.append(obj)
            elif (kind == "DISTANCE_CONSTRAINT" and obj.get("rbs_dist_role") == "SLIDER_LIMIT"
                  and obj.rigid_body_constraint is not None):
                distance_pairs.append((
                    obj.name, obj.get("rbs_endpoint_a", ""), obj.get("rbs_endpoint_b", ""),
                    obj.get("rbs_initial_distance", 0.0), obj.get("rbs_min_distance", 0.0),
                    obj.get("rbs_max_distance", 0.0), obj.get("rbs_dist_min_multiplier", 0.0),
                    obj.get("rbs_dist_multiplier", 1.2),
                ))

        body_objs.sort(key=lambda o: o.name)
        col_objs.sort(key=lambda o: o.name)
        joint_objs.sort(key=lambda o: o.name)

        chains = {}
        bodies = {}
        topo_bodies = []
        for idx, obj in enumerate(body_objs):
            rb = obj.rigid_body
            kind = str(obj.get("rbs_kind", "BODY"))
            is_dyn = kind == "BODY" and not bool(rb.kinematic) and str(rb.type) == "ACTIVE"
            mask_bits = bits_to_collision_mask(rb.collision_collections, _MAX_COLLISION_BITS) if is_dyn else 0
            lim_dist = -1.0
            for c in obj.constraints:
                if c.type == "LIMIT_DISTANCE" and c.name.startswith(BODY_LIMIT_DISTANCE_PREFIX) and not c.mute:
                    lim_dist = float(c.distance)
                    break
            cid = str(obj.get("rbs_chain_id", "") or "")
            if cid and kind == "BODY" and cid not in chains:
                chains[cid] = {
                    "chainId": cid,
                    "mass": float(obj.get("rbs_base_mass", rb.mass)),
                    "linearDamping": float(rb.linear_damping),
                    "angularDamping": float(rb.angular_damping),
                    "followStrength": float(obj.get("rbs_follow_strength", 0.5)),
                    "springStiffnessUi": float(obj.get("rbs_spring_stiffness_ui", 10.0)),
                    "springDampingUi": float(obj.get("rbs_spring_damping_ui", 7.5)),
                    "angularSpringScale": float(obj.get("rbs_angular_spring_scale", 1.0)),
                    "useAngleLimit": bool(obj.get("rbs_use_angle_limit", True)),
                    "maxSwingRad": float(obj.get("rbs_base_swing_rad", math.radians(45.0))),
                    "maxTwistRad": float(obj.get("rbs_base_twist_rad", math.radians(15.0))),
                    "collisionMask": mask_bits,
                }
            bodies[obj.name] = {
                "id": idx,
                "name": obj.name,
                "chainId": cid if kind == "BODY" else "",
                "mass": float(rb.mass) if is_dyn else 0.0,
                "linearDamping": float(rb.linear_damping),
                "angularDamping": float(rb.angular_damping),
                "friction": float(rb.friction),
                "restitution": float(rb.restitution),
                "followStrength": float(obj.get("rbs_follow_strength", 0.5)),
                "collisionLayerMask": mask_bits,
                "collisionCollideMask": mask_bits,
                "limitMaxDistance": lim_dist,
            }
            topo_bodies.append((obj.name, kind, cid, str(obj.get("rbs_bone", "")), str(rb.collision_shape), is_dyn))

        colliders = {}
        topo_cols = []
        for idx, obj in enumerate(col_objs):
            rb = obj.rigid_body
            mask_bits = bits_to_collision_mask(rb.collision_collections, _MAX_COLLISION_BITS)
            colliders[obj.name] = {
                "id": idx,
                "name": obj.name,
                "friction": float(rb.friction),
                "restitution": float(rb.restitution),
                "margin": float(rb.collision_margin) if getattr(rb, "use_margin", False) else 0.0,
                "collisionLayerMask": mask_bits,
            }
            topo_cols.append((obj.name, str(obj.get("rbs_bone", "")), str(rb.collision_shape),
                              str(obj.get("rbs_follow_mode", "BONE")), tuple(obj.get("rbs_collision_dimensions", ()))))

        joints = {}
        topo_joints = []
        for idx, obj in enumerate(joint_objs):
            con = obj.rigid_body_constraint
            use_lim = bool(con.use_limit_ang_x or con.use_limit_ang_y or con.use_limit_ang_z)
            max_swing = float(obj.get("rbs_max_swing_rad", max(abs(con.limit_ang_x_upper), abs(con.limit_ang_z_upper))))
            max_twist = float(obj.get("rbs_max_twist_rad", abs(con.limit_ang_y_upper)))
            joints[obj.name] = {
                "id": idx,
                "name": obj.name,
                "linStiffness": (con.spring_stiffness_x + con.spring_stiffness_y + con.spring_stiffness_z) / 3.0,
                "linDamping": (con.spring_damping_x + con.spring_damping_y + con.spring_damping_z) / 3.0,
                "angStiffness": (con.spring_stiffness_ang_x + con.spring_stiffness_ang_y + con.spring_stiffness_ang_z) / 3.0,
                "angDamping": (con.spring_damping_ang_x + con.spring_damping_ang_y + con.spring_damping_ang_z) / 3.0,
                "useAngleLimit": use_lim,
                "maxSwingRad": max_swing,
                "maxTwistRad": max_twist,
            }
            n1 = con.object1.name if con.object1 else ""
            n2 = con.object2.name if con.object2 else ""
            topo_joints.append((obj.name, n1, n2, str(obj.get("rbs_chain_id", "")), bool(con.disable_collisions)))

        topo_bones = [
            (b.name, b.parent.name if b.parent else "")
            for b in arm.data.bones
        ]
        topo_raw = json.dumps(
            {
                "bones": topo_bones,
                "chains": sorted(chains.keys()),
                "bodies": topo_bodies,
                "colliders": topo_cols,
                "joints": topo_joints,
                "distancePairs": sorted(distance_pairs),
                "tailGuard": bool(distance_pairs and getattr(settings, "distance_limit_tail_guard", True)),
                "includeVanilla": bool(getattr(settings, "unity_include_vanilla", False)),
            },
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")

        return {
            "topologyHash": hashlib.sha256(topo_raw).hexdigest()[:16],
            "world": world,
            "chains": chains,
            "bodies": bodies,
            "joints": joints,
            "colliders": colliders,
        }

    def _sample_armature_pose(arm):
        """Sample animated pose bone head deltas & world-aligned rotations."""
        arm_rot = arm.matrix_world.to_quaternion()
        out = []
        for idx, b in enumerate(arm.data.bones):
            pb = arm.pose.bones.get(b.name)
            if pb is None:
                continue
            head_delta = arm_rot @ (pb.head - b.head_local)
            q_world = arm_rot @ pb.matrix.to_quaternion()
            qn = quat_normalize_wxyz((q_world.w, q_world.x, q_world.y, q_world.z))
            out.append({
                "index": idx,
                "name": b.name,
                "pos": [round(float(head_delta.x), 6), round(float(head_delta.y), 6), round(float(head_delta.z), 6)],
                "rot": [round(float(qn[0]), 6), round(float(qn[1]), 6), round(float(qn[2]), 6), round(float(qn[3]), 6)],
            })
        return out

    def _apply_chain_patch_blender(arm, settings, cp, sync_settings=False, changed_layers=None):
        cid = str(cp.get("chainId", "") or "")
        mask = int(cp.get("mask", 0))
        if not cid or mask == 0:
            return 0
        bodies = []
        joints = []
        for obj in bpy.data.objects:
            if not obj.get("rbs_generated") or obj.get("rbs_armature") != arm.name:
                continue
            if str(obj.get("rbs_chain_id", "") or "") != cid:
                continue
            kind = obj.get("rbs_kind")
            if kind == "BODY" and obj.rigid_body is not None:
                bodies.append(obj)
            elif kind == "CONSTRAINT" and obj.rigid_body_constraint is not None:
                joints.append(obj)
        if not bodies and not joints:
            return 0

        bodies.sort(key=lambda o: int(o.get("rbs_chain_index", 0)))
        ref = bodies[0] if bodies else None
        base_mass = float(cp["mass"]) if (mask & CHAIN_MASK_MASS) else float(ref.get("rbs_base_mass", ref.rigid_body.mass) if ref else 0.5)
        lin_damp = float(cp["linearDamping"]) if (mask & CHAIN_MASK_LINEAR_DAMPING) else float(ref.rigid_body.linear_damping if ref else 0.85)
        ang_damp = float(cp["angularDamping"]) if (mask & CHAIN_MASK_ANGULAR_DAMPING) else float(ref.rigid_body.angular_damping if ref else 0.45)
        follow = max(0.0, min(1.0, float(cp["followStrength"]) if (mask & CHAIN_MASK_FOLLOW_STRENGTH) else float(ref.get("rbs_follow_strength", 0.5) if ref else 0.5)))
        stiff_ui = max(0.1, min(100.0, float(cp["springStiffnessUi"]) if (mask & CHAIN_MASK_SPRING_STIFFNESS) else float(ref.get("rbs_spring_stiffness_ui", 10.0) if ref else 10.0)))
        damp_ui = max(0.1, min(100.0, float(cp["springDampingUi"]) if (mask & CHAIN_MASK_SPRING_DAMPING) else float(ref.get("rbs_spring_damping_ui", 7.5) if ref else 7.5)))
        ang_scale = max(0.0, min(5.0, float(cp["angularSpringScale"]) if (mask & CHAIN_MASK_ANGULAR_SPRING_SCALE) else float(ref.get("rbs_angular_spring_scale", 1.0) if ref else 1.0)))
        use_lim = bool(cp["useAngleLimit"]) if (mask & CHAIN_MASK_USE_ANGLE_LIMIT) else bool(ref.get("rbs_use_angle_limit", True) if ref else True)
        base_swing = max(0.0, float(cp["maxSwingRad"]) if (mask & CHAIN_MASK_MAX_SWING) else float(ref.get("rbs_base_swing_rad", math.radians(45.0)) if ref else math.radians(45.0)))
        base_twist = max(0.0, float(cp["maxTwistRad"]) if (mask & CHAIN_MASK_MAX_TWIST) else float(ref.get("rbs_base_twist_rad", math.radians(15.0)) if ref else math.radians(15.0)))
        col_mask = int(cp.get("collisionMask", 0)) & 0xFFFFF
        if mask & CHAIN_MASK_COLLISION_MASK:
            layers = tuple(_mask_to_bits(col_mask))
            changed_bodies = [body for body in bodies if tuple(body.rigid_body.collision_collections) != layers]
            if changed_bodies:
                _apply_layers_to_objects(changed_bodies, layers)
                if changed_layers is not None:
                    changed_layers.add(cid)

        taper_mass = float(ref.get("rbs_taper_mass_tip", 1.0) if ref else 1.0)
        taper_stiff = float(ref.get("rbs_taper_stiffness_tip", 1.0) if ref else 1.0)
        taper_swing = float(ref.get("rbs_taper_swing_tip", 1.0) if ref else 1.0)

        n_chain = max(len(bodies), 1)
        idx_by_name = {}
        seg_params = {}
        for i, body in enumerate(bodies):
            t = i / max(n_chain - 1, 1)
            rb = body.rigid_body
            if mask & CHAIN_MASK_MASS:
                rb.mass = _lerp_taper(base_mass, taper_mass, t, min_value=0.001)
                body["rbs_base_mass"] = base_mass
            if mask & CHAIN_MASK_LINEAR_DAMPING:
                rb.linear_damping = max(0.0, min(1.0, lin_damp))
            if mask & CHAIN_MASK_ANGULAR_DAMPING:
                rb.angular_damping = max(0.0, min(1.0, ang_damp))
            if mask & CHAIN_MASK_FOLLOW_STRENGTH:
                body["rbs_follow_strength"] = follow
            if mask & CHAIN_MASK_SPRING_STIFFNESS:
                body["rbs_spring_stiffness_ui"] = stiff_ui
            if mask & CHAIN_MASK_SPRING_DAMPING:
                body["rbs_spring_damping_ui"] = damp_ui
            if mask & CHAIN_MASK_ANGULAR_SPRING_SCALE:
                body["rbs_angular_spring_scale"] = ang_scale
            if mask & CHAIN_MASK_USE_ANGLE_LIMIT:
                body["rbs_use_angle_limit"] = use_lim
            if mask & CHAIN_MASK_MAX_SWING:
                body["rbs_base_swing_rad"] = base_swing
            if mask & CHAIN_MASK_MAX_TWIST:
                body["rbs_base_twist_rad"] = base_twist
            seg_stiff = _lerp_taper(stiff_ui, taper_stiff, t, min_value=0.1, max_value=100.0)
            seg_sw, seg_tw = _clamp_swing_twist_rad(_lerp_taper(base_swing, taper_swing, t, min_value=0.0), base_twist)
            idx_by_name[body.name] = i
            seg_params[i] = (seg_stiff, seg_sw, seg_tw)

        need_spring = bool(mask & (CHAIN_MASK_SPRING_STIFFNESS | CHAIN_MASK_SPRING_DAMPING | CHAIN_MASK_ANGULAR_SPRING_SCALE | CHAIN_MASK_FOLLOW_STRENGTH))
        need_limit = bool(mask & (CHAIN_MASK_USE_ANGLE_LIMIT | CHAIN_MASK_MAX_SWING | CHAIN_MASK_MAX_TWIST))
        safe_follow = max(follow, 0.05)
        damp_factor = _safe_root_damping_factor(safe_follow)

        for j in joints:
            con = j.rigid_body_constraint
            child = con.object2
            idx = idx_by_name.get(child.name, int(j.get("rbs_chain_index", 0))) if child else 0
            seg_stiff, seg_sw, seg_tw = seg_params.get(idx, (stiff_ui, base_swing, base_twist))
            if need_spring:
                is_root = _is_root_joint_object(j)
                ls = seg_stiff * SPRING_PARAMETER_SCALE * (safe_follow if is_root else 1.0)
                ld = damp_ui * SPRING_PARAMETER_SCALE * (damp_factor if is_root else 1.0)
                as_ = ls * ang_scale
                ad = ld * ang_scale
                use_ang_spring = as_ > 1e-6 or ad > 1e-6
                for ax in "xyz":
                    setattr(con, f"spring_stiffness_{ax}", ls)
                    setattr(con, f"spring_damping_{ax}", ld)
                    setattr(con, f"use_spring_ang_{ax}", use_ang_spring)
                    setattr(con, f"spring_stiffness_ang_{ax}", as_)
                    setattr(con, f"spring_damping_ang_{ax}", ad)
            if need_limit:
                _apply_constraint_angle_limits(j, use_lim, seg_sw, seg_tw)

        if mask & CHAIN_MASK_FOLLOW_STRENGTH:
            for pb in arm.pose.bones:
                for c in pb.constraints:
                    if c.type == "DAMPED_TRACK" and c.name.startswith(DAMPED_FOLLOW_PREFIX):
                        tgt = getattr(c, "target", None)
                        if tgt is None:
                            continue
                        t_cid = str(tgt.get("rbs_chain_id", "") or "")
                        if not t_cid:
                            src_body = bpy.data.objects.get(str(tgt.get("rbs_source_body", "") or ""))
                            if src_body is not None:
                                t_cid = str(src_body.get("rbs_chain_id", "") or "")
                        if t_cid == cid:
                            c.influence = follow

        if sync_settings and settings is not None:
            if mask & CHAIN_MASK_MASS:
                settings.mass = max(0.001, base_mass)
            if mask & CHAIN_MASK_LINEAR_DAMPING:
                settings.linear_damping = max(0.0, min(1.0, lin_damp))
            if mask & CHAIN_MASK_ANGULAR_DAMPING:
                settings.angular_damping = max(0.0, min(1.0, ang_damp))
            if mask & CHAIN_MASK_FOLLOW_STRENGTH:
                settings.follow_strength = follow
            if mask & CHAIN_MASK_SPRING_STIFFNESS:
                settings.spring_stiffness = max(1.0, min(100.0, stiff_ui))
            if mask & CHAIN_MASK_SPRING_DAMPING:
                settings.spring_damping = max(1.0, min(100.0, damp_ui))
            if mask & CHAIN_MASK_ANGULAR_SPRING_SCALE:
                settings.angular_spring_scale = ang_scale
            if mask & CHAIN_MASK_USE_ANGLE_LIMIT:
                settings.use_angle_limit = use_lim
            if mask & CHAIN_MASK_MAX_SWING:
                sw_c, _ = _clamp_swing_twist_rad(base_swing, base_twist)
                settings.max_swing_angle = sw_c
            if mask & CHAIN_MASK_MAX_TWIST:
                _, tw_c = _clamp_swing_twist_rad(base_swing, base_twist)
                settings.max_twist_angle = tw_c
            if mask & CHAIN_MASK_COLLISION_MASK:
                settings.chain_collision_layers = _mask_to_bits(col_mask)

        return len(bodies) + len(joints)

    def _apply_incoming_patch(context, arm, msg):
        """Apply incoming ``PATCH_PARAMS`` / ``PULL_BACK_PARAMS`` on Blender main thread."""
        scene = context.scene
        settings = getattr(scene, "rbs_settings", None)
        rbw = getattr(scene, "rigidbody_world", None)
        touched = 0

        wp = msg.get("worldPatch") or {}
        w_mask = int(wp.get("mask", 0))
        if w_mask:
            if (w_mask & WORLD_MASK_GRAVITY) and isinstance(wp.get("gravity"), (list, tuple)) and len(wp["gravity"]) >= 3:
                scene.gravity = (float(wp["gravity"][0]), float(wp["gravity"][1]), float(wp["gravity"][2]))
                touched += 1
            if w_mask & WORLD_MASK_SUBSTEPS:
                sub = max(1, min(200, int(wp.get("substepsPerFrame", 10))))
                if settings is not None:
                    settings.gpu_substeps = min(sub, 64)
                    settings.bake_substeps_per_frame = sub
                if rbw is not None:
                    rbw.substeps_per_frame = sub
                touched += 1
            if w_mask & WORLD_MASK_SOLVER_ITERS:
                it = max(1, min(100, int(wp.get("solverIterations", 1))))
                if settings is not None:
                    settings.gpu_constraint_iters = min(it, 4)
                    settings.bake_solver_iterations = it
                if rbw is not None:
                    rbw.solver_iterations = it
                touched += 1
            if settings is not None:
                if w_mask & WORLD_MASK_LIN_STIFF_SCALE:
                    settings.gpu_lin_stiff_scale = max(0.0001, min(100.0, float(wp.get("linStiffnessScale", 1.0))))
                    touched += 1
                if w_mask & WORLD_MASK_ANG_STIFF_SCALE:
                    settings.gpu_ang_stiff_scale = max(0.00001, min(10.0, float(wp.get("angStiffnessScale", 0.005))))
                    touched += 1
                if w_mask & WORLD_MASK_DAMPING_SCALE:
                    settings.gpu_damping_scale = max(0.0, min(5.0, float(wp.get("dampingScale", 1.0))))
                    touched += 1
                if w_mask & WORLD_MASK_INERTIA_INFLATION:
                    settings.gpu_inertia_inflation = max(0.0, min(0.8, float(wp.get("inertiaInflation", 0.25))))
                    touched += 1
                if w_mask & WORLD_MASK_JOINT_DAMPING:
                    settings.gpu_joint_damping = bool(wp.get("enableJointDamping", True))
                    touched += 1

        chain_patches = msg.get("chainPatches") or []
        changed_layers = set()
        for idx, cp in enumerate(chain_patches):
            touched += _apply_chain_patch_blender(
                arm, settings, cp, sync_settings=(idx == 0), changed_layers=changed_layers
            )

        for bp in msg.get("bodyPatches") or []:
            m = int(bp.get("mask", 0))
            if not m:
                continue
            obj = bpy.data.objects.get(str(bp.get("name", "")))
            if obj is None or obj.rigid_body is None or obj.get("rbs_armature") != arm.name:
                continue
            rb = obj.rigid_body
            if (m & BODY_MASK_MASS) and not bool(rb.kinematic):
                rb.mass = max(0.001, float(bp.get("mass", rb.mass)))
            if m & BODY_MASK_LINEAR_DAMPING:
                rb.linear_damping = max(0.0, min(1.0, float(bp.get("linearDamping", rb.linear_damping))))
            if m & BODY_MASK_ANGULAR_DAMPING:
                rb.angular_damping = max(0.0, min(1.0, float(bp.get("angularDamping", rb.angular_damping))))
            if m & BODY_MASK_FRICTION:
                rb.friction = max(0.0, float(bp.get("friction", rb.friction)))
            if m & BODY_MASK_RESTITUTION:
                rb.restitution = max(0.0, min(1.0, float(bp.get("restitution", rb.restitution))))
            if m & BODY_MASK_FOLLOW_STRENGTH:
                obj["rbs_follow_strength"] = max(0.0, min(1.0, float(bp.get("followStrength", 0.5))))
            if m & BODY_MASK_LAYER_MASK and obj.get("rbs_kind") == "BODY":
                layers = tuple(_mask_to_bits(int(bp.get("collisionLayerMask", 0))))
                if tuple(rb.collision_collections) != layers:
                    _apply_layers_to_objects((obj,), layers)
                    changed_layers.add(obj.get("rbs_chain_id", ""))
            if m & BODY_MASK_LIMIT_DISTANCE:
                lim = float(bp.get("limitMaxDistance", -1.0))
                for c in obj.constraints:
                    if c.type == "LIMIT_DISTANCE" and c.name.startswith(BODY_LIMIT_DISTANCE_PREFIX):
                        if lim < 0.0:
                            c.mute = True
                        else:
                            c.mute = False
                            c.distance = lim
            touched += 1

        for jp in msg.get("jointPatches") or []:
            m = int(jp.get("mask", 0))
            if not m:
                continue
            obj = bpy.data.objects.get(str(jp.get("name", "")))
            if obj is None or obj.rigid_body_constraint is None or obj.get("rbs_armature") != arm.name:
                continue
            con = obj.rigid_body_constraint
            if m & JOINT_MASK_LIN_STIFFNESS:
                v = max(0.0, float(jp.get("linStiffness", 0.0)))
                con.spring_stiffness_x = con.spring_stiffness_y = con.spring_stiffness_z = v
            if m & JOINT_MASK_LIN_DAMPING:
                v = max(0.0, float(jp.get("linDamping", 0.0)))
                con.spring_damping_x = con.spring_damping_y = con.spring_damping_z = v
            if m & JOINT_MASK_ANG_STIFFNESS:
                v = max(0.0, float(jp.get("angStiffness", 0.0)))
                con.spring_stiffness_ang_x = con.spring_stiffness_ang_y = con.spring_stiffness_ang_z = v
            if m & JOINT_MASK_ANG_DAMPING:
                v = max(0.0, float(jp.get("angDamping", 0.0)))
                con.spring_damping_ang_x = con.spring_damping_ang_y = con.spring_damping_ang_z = v
            if m & (JOINT_MASK_USE_ANGLE_LIMIT | JOINT_MASK_MAX_SWING | JOINT_MASK_MAX_TWIST):
                use_lim = bool(jp.get("useAngleLimit", obj.get("rbs_use_angle_limit", True))) if (m & JOINT_MASK_USE_ANGLE_LIMIT) else bool(obj.get("rbs_use_angle_limit", True))
                sw = float(jp.get("maxSwingRad", obj.get("rbs_max_swing_rad", 0.7854))) if (m & JOINT_MASK_MAX_SWING) else float(obj.get("rbs_max_swing_rad", 0.7854))
                tw = float(jp.get("maxTwistRad", obj.get("rbs_max_twist_rad", 0.2618))) if (m & JOINT_MASK_MAX_TWIST) else float(obj.get("rbs_max_twist_rad", 0.2618))
                sw_c, tw_c = _clamp_swing_twist_rad(sw, tw)
                _apply_constraint_angle_limits(obj, use_lim, sw_c, tw_c)
            touched += 1

        for colp in msg.get("colliderPatches") or []:
            m = int(colp.get("mask", 0))
            if not m:
                continue
            obj = bpy.data.objects.get(str(colp.get("name", "")))
            if obj is None or obj.rigid_body is None or obj.get("rbs_armature") != arm.name:
                continue
            rb = obj.rigid_body
            if m & COLLIDER_MASK_FRICTION:
                rb.friction = max(0.0, float(colp.get("friction", rb.friction)))
            if m & COLLIDER_MASK_RESTITUTION:
                rb.restitution = max(0.0, min(1.0, float(colp.get("restitution", rb.restitution))))
            if m & COLLIDER_MASK_MARGIN:
                margin = max(0.0, float(colp.get("margin", 0.0)))
                rb.use_margin = margin > 0.0
                rb.collision_margin = margin
            if m & COLLIDER_MASK_LAYER_MASK and obj.get("rbs_kind") == "COLLIDER":
                _apply_layers_to_objects((obj,), _mask_to_bits(int(colp.get("collisionLayerMask", 0))))
            touched += 1

        if changed_layers:
            # Refresh once after all patches so explicit collider overrides already take precedence.
            _sync_collider_layers(arm.name)
        if touched > 0:
            try:
                context.view_layer.update()
            except RuntimeError:
                pass
            _invalidate_ui_cache()
            if settings is not None and bool(getattr(settings, "gpu_preview_active", False)):
                try:
                    from .gpu_solver import hot_reload_active_gpu_params
                    hot_reload_active_gpu_params(context, armature=arm)
                except Exception:
                    pass
            _tag_view3d_redraw()
        return touched

    def on_livelink_slider_updated(settings, context):
        """When Live Link is active with live-slider sync enabled, apply panel change to selected chains."""
        from .selection_sync import get_mixed_fields, is_syncing_selection_ui
        if is_syncing_selection_ui():
            return
        if _SESSION is None or not _SESSION.is_running() or _SESSION.applying_remote:
            return
        if not bool(getattr(settings, "unity_ll_live_apply_sliders", True)):
            notify_livelink_dirty("PARAM")
            return
        arm = _find_live_armature(context, _SESSION.armature_name)
        if arm is None:
            return
        try:
            from .chain import _selected_chain_ids
            cids = _selected_chain_ids(context, arm)
        except Exception:
            cids = []
        collider_only = False
        if not cids:
            # Fallback: if the armature only has a single chain, update it seamlessly
            seen = set()
            selected = set(_selected_bone_names(context, arm))
            for obj in bpy.data.objects:
                if not obj.get("rbs_generated") or obj.get("rbs_armature") != arm.name:
                    continue
                if obj.get("rbs_kind") == "COLLIDER" and obj.get("rbs_bone") in selected:
                    collider_only = True
                elif obj.get("rbs_kind") == "BODY":
                    cid = str(obj.get("rbs_chain_id", "") or "")
                    if cid:
                        seen.add(cid)
            if len(seen) == 1:
                cids = list(seen)
        if not cids:
            notify_livelink_dirty("PARAM")
            return
        mixed = get_mixed_fields()
        mask = 0
        for field, bit in (
            ("mass", CHAIN_MASK_MASS),
            ("linear_damping", CHAIN_MASK_LINEAR_DAMPING),
            ("angular_damping", CHAIN_MASK_ANGULAR_DAMPING),
            ("follow_strength", CHAIN_MASK_FOLLOW_STRENGTH),
            ("spring_stiffness", CHAIN_MASK_SPRING_STIFFNESS),
            ("spring_damping", CHAIN_MASK_SPRING_DAMPING),
            ("angular_spring_scale", CHAIN_MASK_ANGULAR_SPRING_SCALE),
            ("use_angle_limit", CHAIN_MASK_USE_ANGLE_LIMIT),
            ("max_swing_angle", CHAIN_MASK_MAX_SWING),
            ("max_twist_angle", CHAIN_MASK_MAX_TWIST),
            ("chain_collision_layers", CHAIN_MASK_COLLISION_MASK),
        ):
            if field not in mixed:
                mask |= bit
        if collider_only:
            # The Apply Layers operator will set just the selected collider.
            mask &= ~CHAIN_MASK_COLLISION_MASK
        if mask == 0:
            return
        col_mask = bits_to_collision_mask(settings.chain_collision_layers, _MAX_COLLISION_BITS)
        changed_layers = set()
        for cid in cids:
            _apply_chain_patch_blender(arm, settings, {
                "chainId": cid,
                "mask": mask,
                "mass": float(settings.mass),
                "linearDamping": float(settings.linear_damping),
                "angularDamping": float(settings.angular_damping),
                "followStrength": float(settings.follow_strength),
                "springStiffnessUi": float(settings.spring_stiffness),
                "springDampingUi": float(settings.spring_damping),
                "angularSpringScale": float(settings.angular_spring_scale),
                "useAngleLimit": bool(settings.use_angle_limit),
                "maxSwingRad": float(settings.max_swing_angle),
                "maxTwistRad": float(settings.max_twist_angle),
                "collisionMask": col_mask,
            }, sync_settings=False, changed_layers=changed_layers)
        if changed_layers:
            _sync_collider_layers(arm.name)
            if getattr(settings, "gpu_preview_active", False):
                from .gpu_solver import hot_reload_active_gpu_params
                hot_reload_active_gpu_params(context, armature=arm)
        notify_livelink_dirty("PARAM")

    class _BlenderLiveLinkSession:
        def __init__(self):
            self.server = None
            self.tracker = LiveLinkDirtyTracker()
            self.armature_name = ""
            self.applying_remote = False
            self._timer_registered = False
            self._last_ui_status = ""

        def is_running(self):
            return self.server is not None and self.server.running

        def start(self, context, host, port, auth_token=""):
            self.stop()
            settings = getattr(context.scene, "rbs_settings", None)
            arm = _find_live_armature(context)
            self.armature_name = arm.name if arm is not None else ""
            if settings is not None:
                self.tracker.configure(
                    strategy=str(getattr(settings, "unity_ll_strategy", STRATEGY_DEBOUNCED_DIFF)),
                    debounce_ms=int(getattr(settings, "unity_ll_debounce_ms", 50)),
                    pose_hz=float(getattr(settings, "unity_ll_pose_hz", 30.0)),
                )
            self.tracker.reset()
            if arm is not None:
                self.tracker.last_snapshot = _collect_fast_snapshot(context.scene, arm)
            srv = RbsWebSocketServer(host=host, port=port, auth_token=auth_token)
            srv.start()
            self.server = srv
            if not self._timer_registered:
                bpy.app.timers.register(_livelink_timer_pump, first_interval=0.025, persistent=True)
                self._timer_registered = True
            self._sync_ui(context, f"监听 ws://{host}:{srv.bound_port} (0 客户端)")
            return srv.bound_port

        def stop(self):
            if self._timer_registered:
                try:
                    if bpy.app.timers.is_registered(_livelink_timer_pump):
                        bpy.app.timers.unregister(_livelink_timer_pump)
                except (RuntimeError, ValueError):
                    pass
                self._timer_registered = False
            if self.server is not None:
                self.server.stop()
                self.server = None
            self.tracker.reset()
            ctx = getattr(bpy, "context", None)
            if ctx is not None and getattr(ctx, "scene", None) is not None:
                self._sync_ui(ctx, "未启动", active=False)

        def _sync_ui(self, context, status_text=None, active=None):
            scene = getattr(context, "scene", None)
            settings = getattr(scene, "rbs_settings", None) if scene is not None else None
            if settings is None:
                return
            is_act = self.is_running() if active is None else bool(active)
            cnt = self.server.client_count() if self.server is not None else 0
            changed = False
            if bool(settings.unity_ll_active) != is_act:
                settings.unity_ll_active = is_act
                changed = True
            if int(settings.unity_ll_clients) != cnt:
                settings.unity_ll_clients = cnt
                changed = True
            if int(settings.unity_ll_rev) != self.tracker.rev:
                settings.unity_ll_rev = self.tracker.rev
                changed = True
            if status_text is not None and str(settings.unity_ll_status) != status_text:
                settings.unity_ll_status = status_text
                changed = True
            if changed:
                _tag_view3d_redraw()

        def build_full_sync_envelope(self, context, arm, *, rev=None):
            settings = getattr(context.scene, "rbs_settings", None)
            payload, _issues = collect_armature_rbsb(
                context,
                arm,
                include_vanilla=bool(getattr(settings, "unity_include_vanilla", False)),
                pose_source=str(getattr(settings, "unity_pose_source", "INITIAL")) if settings else "INITIAL",
                convention=str(getattr(settings, "unity_convention", "GLTF_FRONT_MINUS_Y")) if settings else "GLTF_FRONT_MINUS_Y",
                validate=False,
            )
            snap = _collect_fast_snapshot(context.scene, arm)
            self.tracker.last_snapshot = snap
            r = self.tracker.next_rev() if rev is None else int(rev)
            return {
                "type": "FULL_SYNC",
                "protocolVersion": LIVELINK_PROTOCOL_VERSION,
                "rev": r,
                "origin": "BLENDER",
                "clientId": "blender-server",
                "engineName": "Blender",
                "engineVersion": ".".join(str(x) for x in bpy.app.version),
                "armatureName": arm.name,
                "timestampMs": _now_ms(),
                "topologyHash": snap["topologyHash"],
                "strategy": self.tracker.strategy,
                "rbsbJson": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            }

        def push_full_sync(self, context, client_id=None):
            if not self.is_running():
                return 0
            arm = _find_live_armature(context, self.armature_name)
            if arm is None:
                return 0
            self.armature_name = arm.name
            env = self.build_full_sync_envelope(context, arm)
            if client_id is not None:
                ok = self.server.send_json(client_id, env)
                self._sync_ui(context, f"已向 {client_id} 推送全量 rev={env['rev']}")
                return 1 if ok else 0
            sent = self.server.broadcast_json(env)
            self._sync_ui(context, f"已推送 FULL_SYNC rev={env['rev']} ({sent} 客户端)")
            return sent

        def push_patch_now(self, context):
            if not self.is_running():
                return "STOPPED", 0
            arm = _find_live_armature(context, self.armature_name)
            if arm is None:
                return "NO_ARMATURE", 0
            self.armature_name = arm.name
            snap = _collect_fast_snapshot(context.scene, arm)
            kind, patch = self.tracker.consume_param_flush(snap)
            if kind == "NONE":
                return "NONE", 0
            if kind == "FULL_SYNC":
                return "FULL_SYNC", self.push_full_sync(context)
            r = self.tracker.next_rev()
            env = {
                "type": "PATCH_PARAMS",
                "protocolVersion": LIVELINK_PROTOCOL_VERSION,
                "rev": r,
                "origin": "BLENDER",
                "clientId": "blender-server",
                "engineName": "Blender",
                "engineVersion": ".".join(str(x) for x in bpy.app.version),
                "armatureName": arm.name,
                "timestampMs": _now_ms(),
                "topologyHash": patch["topologyHash"],
                "strategy": self.tracker.strategy,
                "worldPatch": patch["worldPatch"],
                "chainPatches": patch["chainPatches"],
                "bodyPatches": patch["bodyPatches"],
                "jointPatches": patch["jointPatches"],
                "colliderPatches": patch["colliderPatches"],
            }
            sent = self.server.broadcast_json(env)
            self._sync_ui(context, f"推送 PATCH rev={r} ({sent} 客户端)")
            return "PATCH_PARAMS", sent

        def pump(self):
            if not self.is_running():
                return None
            ctx = bpy.context
            scene = getattr(ctx, "scene", None)
            settings = getattr(scene, "rbs_settings", None) if scene is not None else None
            if settings is not None:
                self.tracker.configure(
                    strategy=str(getattr(settings, "unity_ll_strategy", STRATEGY_DEBOUNCED_DIFF)),
                    debounce_ms=int(getattr(settings, "unity_ll_debounce_ms", 50)),
                    pose_hz=float(getattr(settings, "unity_ll_pose_hz", 30.0)),
                )

            # 1. Drain inbound messages on Blender main thread
            processed = 0
            while processed < 32:
                try:
                    ev, cid, payload = self.server.inbox.get_nowait()
                except queue.Empty:
                    break
                processed += 1
                self._handle_event(ctx, ev, cid, payload)

            # 2. Flush outbound coalesced parameter diffs & pose updates
            if self.server is not None and self.server.client_count() > 0 and scene is not None:
                now = time.monotonic()
                if self.tracker.should_flush_params(now):
                    self.push_patch_now(ctx)
                if settings is not None and bool(getattr(settings, "unity_ll_stream_pose", False)):
                    if self.tracker.should_flush_pose(now):
                        arm = _find_live_armature(ctx, self.armature_name)
                        if arm is not None:
                            frame = float(scene.frame_current) + float(getattr(scene, "frame_subframe", 0.0))
                            bones = _sample_armature_pose(arm)
                            is_full, delta = self.tracker.consume_pose_flush(frame, bones, now=now)
                            if delta:
                                self.server.broadcast_json({
                                    "type": "SYNC_POSE",
                                    "protocolVersion": LIVELINK_PROTOCOL_VERSION,
                                    "rev": self.tracker.rev,
                                    "origin": "BLENDER",
                                    "clientId": "blender-server",
                                    "armatureName": arm.name,
                                    "timestampMs": _now_ms(),
                                    "pose": {
                                        "frame": frame,
                                        "convention": str(getattr(settings, "unity_convention", "GLTF_FRONT_MINUS_Y")),
                                        "isFullPose": bool(is_full),
                                        "bones": delta,
                                    },
                                })
            return 0.02

        def _handle_event(self, context, ev, cid, payload):
            if ev == "CONNECTED":
                self._sync_ui(context, f"客户端已连接 ({self.server.client_count()})")
                return
            if ev == "DISCONNECTED":
                summary = ", ".join(self.server.client_summaries())
                txt = f"已连接 {self.server.client_count()}: {summary}" if summary else f"监听 ws://{self.server.host}:{self.server.bound_port} (0 客户端)"
                self._sync_ui(context, txt)
                return
            if ev != "MESSAGE":
                return

            mtype = str(payload.get("type", "")).upper()
            if mtype == "HELLO":
                if self.server.auth_token and str(payload.get("token", "")) != self.server.auth_token:
                    self.server.send_json(cid, {
                        "type": "ERROR",
                        "protocolVersion": LIVELINK_PROTOCOL_VERSION,
                        "origin": "BLENDER",
                        "timestampMs": _now_ms(),
                        "message": "Authentication token mismatch.",
                    })
                    self.server.close_client(cid, 4001, "Auth failed")
                    return
                eng = str(payload.get("engineName", "Unity") or "Unity")
                ver = str(payload.get("engineVersion", "") or "")
                org = str(payload.get("origin", "UNITY") or "UNITY")
                self.server.set_client_meta(cid, authenticated=True, engine_name=eng, engine_version=ver, origin=org)
                arm = _find_live_armature(context, str(payload.get("armatureName", "") or self.armature_name))
                if arm is not None:
                    self.armature_name = arm.name
                self.server.send_json(cid, {
                    "type": "WELCOME",
                    "protocolVersion": LIVELINK_PROTOCOL_VERSION,
                    "rev": self.tracker.rev,
                    "origin": "BLENDER",
                    "clientId": cid,
                    "engineName": "Blender",
                    "engineVersion": f"{'.'.join(str(x) for x in bpy.app.version)} (RBS {RBSB_PLUGIN_VERSION})",
                    "armatureName": self.armature_name,
                    "timestampMs": _now_ms(),
                    "strategy": self.tracker.strategy,
                    "topologyHash": (self.tracker.last_snapshot or {}).get("topologyHash", ""),
                })
                summary = ", ".join(self.server.client_summaries())
                self._sync_ui(context, f"已连接 {self.server.client_count()}: {summary}")
                return

            if mtype == "PING":
                self.server.send_json(cid, {
                    "type": "PONG",
                    "protocolVersion": LIVELINK_PROTOCOL_VERSION,
                    "rev": self.tracker.rev,
                    "origin": "BLENDER",
                    "timestampMs": int(payload.get("timestampMs", _now_ms())),
                })
                return

            if mtype == "REQUEST_FULL_SYNC":
                self.push_full_sync(context, client_id=cid)
                return

            if mtype in ("PULL_BACK_PARAMS", "PATCH_PARAMS"):
                arm = _find_live_armature(context, str(payload.get("armatureName", "") or self.armature_name))
                if arm is None:
                    self.server.send_json(cid, {
                        "type": "ERROR",
                        "protocolVersion": LIVELINK_PROTOCOL_VERSION,
                        "origin": "BLENDER",
                        "timestampMs": _now_ms(),
                        "message": "No active Armature found in Blender scene.",
                    })
                    return
                self.applying_remote = True
                try:
                    touched = _apply_incoming_patch(context, arm, payload)
                    snap = _collect_fast_snapshot(context.scene, arm)
                    new_rev = self.tracker.next_rev()
                    self.tracker.record_applied_snapshot(snap, rev=new_rev)
                finally:
                    self.applying_remote = False

                self.server.send_json(cid, {
                    "type": "ACK",
                    "protocolVersion": LIVELINK_PROTOCOL_VERSION,
                    "rev": new_rev,
                    "ackRev": int(payload.get("rev", 0)),
                    "origin": "BLENDER",
                    "armatureName": arm.name,
                    "timestampMs": _now_ms(),
                    "message": f"Applied {touched} field updates.",
                })
                # Relay accepted mutation to any OTHER connected clients (e.g. Unity <-> Tuanjie)
                if touched > 0 and self.server.client_count() > 1:
                    relay = dict(payload)
                    relay["type"] = "PATCH_PARAMS"
                    relay["rev"] = new_rev
                    relay["topologyHash"] = snap["topologyHash"]
                    relay["timestampMs"] = _now_ms()
                    self.server.broadcast_json(relay, exclude_client_id=cid)
                src_origin = str(payload.get("origin", "CLIENT"))
                self._sync_ui(context, f"已回写 {src_origin} 参数 ({touched} 项 · rev={new_rev})")

    _SESSION = _BlenderLiveLinkSession()

    def _livelink_timer_pump():
        return _SESSION.pump()

    @_persistent
    def _rbs_livelink_load_pre(_dummy=None):
        if _SESSION.is_running():
            _SESSION.tracker.reset()
            _SESSION.armature_name = ""

    @_persistent
    def _rbs_livelink_depsgraph_post(_scene, _depsgraph=None):
        if not _SESSION.is_running() or _SESSION.applying_remote:
            return
        _SESSION.tracker.mark_dirty()
        _SESSION.tracker.mark_pose_dirty()

    @_persistent
    def _rbs_livelink_frame_change_post(_scene, _depsgraph=None):
        if not _SESSION.is_running() or _SESSION.applying_remote:
            return
        _SESSION.tracker.mark_pose_dirty()

    class AYARBS_OT_unity_livelink_toggle(bpy.types.Operator):
        """Start or stop the zero-dependency WebSocket Live Link server."""

        bl_idname = "rbs.unity_livelink_toggle"
        bl_label = "启动/停止 Live Link"
        bl_description = "启动或停止零依赖 WebSocket 服务端，与 Unity / 团结引擎双向实时调参"

        def execute(self, context):
            settings = context.scene.rbs_settings
            if _SESSION.is_running():
                _SESSION.stop()
                self.report({"INFO"}, "Live Link WebSocket 服务已停止")
                return {"FINISHED"}
            host = str(settings.unity_ll_host or LIVELINK_DEFAULT_HOST).strip() or LIVELINK_DEFAULT_HOST
            port = int(settings.unity_ll_port)
            token = str(settings.unity_ll_token or "")
            try:
                bound = _SESSION.start(context, host=host, port=port, auth_token=token)
            except OSError as exc:
                self.report({"ERROR"}, f"无法绑定 ws://{host}:{port}：{exc}")
                return {"CANCELLED"}
            self.report({"INFO"}, f"Live Link 已启动：ws://{host}:{bound}")
            return {"FINISHED"}

    class AYARBS_OT_unity_livelink_push_full(bpy.types.Operator):
        """Broadcast full .rbsb snapshot to all connected Unity / Tuanjie clients."""

        bl_idname = "rbs.unity_livelink_push_full"
        bl_label = "推送全量同步"
        bl_description = "向所有已连接的 Unity / 团结引擎客户端广播完整 .rbsb 拓扑与参数"

        def execute(self, context):
            if not _SESSION.is_running():
                self.report({"WARNING"}, "请先启动 Live Link 服务")
                return {"CANCELLED"}
            sent = _SESSION.push_full_sync(context)
            self.report({"INFO"}, f"已推送 FULL_SYNC 至 {sent} 个客户端")
            return {"FINISHED"}

    class AYARBS_OT_unity_livelink_push_patch(bpy.types.Operator):
        """Immediately push diff-only parameter patch to connected clients."""

        bl_idname = "rbs.unity_livelink_push_patch"
        bl_label = "推送增量补丁"
        bl_description = "立即计算并推送物理参数差异（无需重置 Unity/团结引擎模拟姿态）"

        def execute(self, context):
            if not _SESSION.is_running():
                self.report({"WARNING"}, "请先启动 Live Link 服务")
                return {"CANCELLED"}
            kind, sent = _SESSION.push_patch_now(context)
            if kind == "NONE":
                self.report({"INFO"}, "当前无参数差异需要推送")
            else:
                self.report({"INFO"}, f"已推送 {kind} 至 {sent} 个客户端")
            return {"FINISHED"}

else:
    _SESSION = None

    def _rbs_livelink_load_pre(_dummy=None):
        return None

    def _rbs_livelink_depsgraph_post(_scene, _depsgraph=None):
        return None

    def _rbs_livelink_frame_change_post(_scene, _depsgraph=None):
        return None

    def on_livelink_slider_updated(_settings, _context):
        return None
