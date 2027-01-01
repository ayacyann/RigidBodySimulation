"""Unity GPU bridge exporter for Rigid Body Simulation v1.3.1.

Exports sidecar ``.rbsb`` (UTF-8 JSON conforming to ``rbsb.schema.json`` v1.0.0)
plus optional 16-byte aligned little-endian ``.rbsb.bin`` binary payload and
linked ``.glb`` / ``.fbx`` skeleton+mesh files (excluding ``RBS_Physics`` proxy
meshes and temporarily muting ``RBS_SIMULATION_*`` constraints).

All pure-Python math, binary packing, atomic write, and validation helpers work
without ``bpy`` / ``mathutils`` so they can be unit-tested under plain Python.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import tempfile
from contextlib import AbstractContextManager
from datetime import datetime, timezone

RBSB_SCHEMA_VERSION = "1.0.0"
RBSB_PLUGIN_VERSION = "2.0.7"
RBSB_BINARY_MAGIC = b"RBSB"
RBSB_BINARY_VERSION = 1

_SHAPE_ENUM = {"BOX": 0, "CAPSULE": 1, "SPHERE": 2}
_MOTION_ENUM = {"STATIC": 0, "KINEMATIC": 1, "DYNAMIC": 2}
_FOLLOW_ENUM = {
    "BONE": 0,
    "STATIC_SIMULATED_BONE": 1,
    "STATIC_IK": 2,
    "WORLD_STATIC": 3,
}
_JOINT_ENUM = {
    "GENERIC": 0,
    "GENERIC_SPRING": 1,
    "FIXED": 2,
    "POINT": 3,
    "HINGE": 4,
}


# ---------------------------------------------------------------------------
# Pure-Python math, mask, atomic I/O, binary container & validation helpers
# ---------------------------------------------------------------------------

def quat_mul_wxyz(a, b):
    """Multiply two Hamilton quaternions in ``[w, x, y, z]`` order."""
    aw, ax, ay, az = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bw, bx, by, bz = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ]


def quat_conj_wxyz(q):
    """Conjugate (inverse for unit quaternion) in ``[w, x, y, z]`` order."""
    return [float(q[0]), -float(q[1]), -float(q[2]), -float(q[3])]


def quat_normalize_wxyz(q):
    """Normalize a ``[w, x, y, z]`` quaternion safely."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 1e-15:
        return [1.0, 0.0, 0.0, 0.0]
    inv = 1.0 / norm
    return [w * inv, x * inv, y * inv, z * inv]


def canonicalize_capsule_quat_wxyz(q_wxyz):
    """Rotate a Bullet local ``+Z`` capsule quaternion to canonical local ``+Y``.

    In ``colliders.py``, ``CAPSULE`` proxies are generated along local ``+Z``
    and rotated by ``Quat_X(-pi/2)`` so ``+Z`` aligns with bone ``+Y``.
    Right-multiplying by ``Quat_X(+pi/2)`` maps local ``+Y`` back to the
    capsule symmetry axis (matching Unity ``CapsuleCollider.direction = 1``).
    """
    s = math.sqrt(0.5)
    return quat_normalize_wxyz(quat_mul_wxyz(q_wxyz, (s, s, 0.0, 0.0)))


def bits_to_collision_mask(bits, max_bits=20):
    """Pack up to ``max_bits`` booleans into an unsigned 32-bit bitmask."""
    mask = 0
    for idx, enabled in enumerate(bits):
        if idx >= max_bits:
            break
        if enabled:
            mask |= 1 << idx
    return mask & 0xFFFFFFFF


def blender_to_unity_pos(pos, convention="GLTF_FRONT_MINUS_Y"):
    """Convert a Blender RH Z-Up position vector to Unity LH Y-Up."""
    x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
    if convention == "GLTF_FRONT_MINUS_Y":
        return [-x, z, -y]
    if convention == "SWAP_YZ":
        return [x, z, y]
    raise ValueError(f"Unknown coordinate convention: {convention!r}")


def blender_to_unity_quat_xyzw(q_wxyz, convention="GLTF_FRONT_MINUS_Y"):
    """Convert a Blender ``[w, x, y, z]`` quaternion to Unity ``[x, y, z, w]``.

    Uses ``vec(q_U) = det(S) * S * vec(q_B) = -S * vec(q_B)`` and ``w_U = w_B``
    because both ``GLTF_FRONT_MINUS_Y`` and ``SWAP_YZ`` have ``det(S) = -1``.
    """
    w, x, y, z = quat_normalize_wxyz(q_wxyz)
    if convention == "GLTF_FRONT_MINUS_Y":
        return [x, -z, y, w]
    if convention == "SWAP_YZ":
        return [-x, -z, -y, w]
    raise ValueError(f"Unknown coordinate convention: {convention!r}")


def atomic_write_bytes(path, data):
    """Atomically write bytes via a same-directory temporary file and rename."""
    target = os.fspath(path)
    directory = os.path.dirname(os.path.abspath(target))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".rbsb-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def atomic_write_json(path, payload):
    """Atomically write UTF-8 formatted JSON."""
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    atomic_write_bytes(path, text.encode("utf-8"))


def _align16(value):
    return (value + 15) & ~15


def pack_rbsb_binary(payload):
    """Pack numeric records into a 16-byte aligned little-endian ``RBSB`` blob.

    Section layout:
      * ``0x01`` BONE_REST    (stride  64 B): index, parent, flags, length, head(3), tail(3), rotWxyz(4), pad(2)
      * ``0x02`` BODIES       (stride  96 B): id, boneIdx, chainIdx, flags, pos(3), rotWxyz(4), halfExt(3), radius, cylH, margin, mass, linDamp, angDamp, fric, rest, layerMask, collideMask
      * ``0x03`` COLLIDERS    (stride  64 B): id, boneIdx, flags, layerMask, pos(3), rotWxyz(4), halfExt(3), radius, cylH
      * ``0x04`` JOINTS       (stride 112 B): id, bodyA, bodyB, flags, pivot(3), rotWxyz(4), linLimLo(3), linLimHi(3), maxSwing, maxTwist, linStiff(3), linDamp(3), angStiff(3)
      * ``0x06`` IGNORE_PAIRS (stride   8 B): uint32 a, uint32 b
    """
    bones = payload.get("skeleton", {}).get("bones", [])
    bone_buf = bytearray()
    for b in bones:
        flags = 1 if b.get("useConnect") else 0
        head = b.get("restHeadWorld", (0.0, 0.0, 0.0))
        tail = b.get("restTailWorld", (0.0, 0.0, 0.0))
        rot = b.get("restRotWorld", (1.0, 0.0, 0.0, 0.0))
        bone_buf.extend(struct.pack(
            "<iii f 3f 3f 4f 2f",
            int(b.get("index", 0)),
            int(b.get("parentIndex", -1)),
            flags,
            float(b.get("length", 0.0)),
            float(head[0]), float(head[1]), float(head[2]),
            float(tail[0]), float(tail[1]), float(tail[2]),
            float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3]),
            0.0, 0.0,
        ))

    bodies = payload.get("bodies", [])
    body_buf = bytearray()
    for b in bodies:
        sh = b.get("shape", {})
        s_type = _SHAPE_ENUM.get(sh.get("type", "BOX"), 0)
        m_type = _MOTION_ENUM.get(b.get("motionType", "DYNAMIC"), 2)
        flags = (s_type & 0xFF) | ((m_type & 0xFF) << 8)
        pos = b.get("initialPosWorld", (0.0, 0.0, 0.0))
        rot = b.get("initialRotWorld", (1.0, 0.0, 0.0, 0.0))
        he = sh.get("halfExtents", (0.01, 0.01, 0.01))
        body_buf.extend(struct.pack(
            "<iiii 3f 4f 3f 8f II",
            int(b.get("id", 0)),
            int(b.get("boneIndex", -1)),
            int(b.get("chainIndex", -1)),
            flags,
            float(pos[0]), float(pos[1]), float(pos[2]),
            float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3]),
            float(he[0]), float(he[1]), float(he[2]),
            float(sh.get("radius", 0.01)),
            float(sh.get("cylinderHeight", 0.0)),
            float(sh.get("margin", 0.0)),
            float(b.get("mass", 0.0)),
            float(b.get("linearDamping", 0.0)),
            float(b.get("angularDamping", 0.0)),
            float(b.get("friction", 0.5)),
            float(b.get("restitution", 0.0)),
            int(b.get("collisionLayerMask", 0)) & 0xFFFFFFFF,
            int(b.get("collisionCollideMask", 0)) & 0xFFFFFFFF,
        ))

    colliders = payload.get("colliders", [])
    col_buf = bytearray()
    for c in colliders:
        sh = c.get("shape", {})
        s_type = _SHAPE_ENUM.get(sh.get("type", "CAPSULE"), 1)
        f_mode = _FOLLOW_ENUM.get(c.get("followMode", "BONE"), 0)
        flags = (s_type & 0xFF) | ((f_mode & 0xFF) << 8)
        pos = c.get("initialPosWorld", (0.0, 0.0, 0.0))
        rot = c.get("initialRotWorld", (1.0, 0.0, 0.0, 0.0))
        he = sh.get("halfExtents", (0.1, 0.1, 0.1))
        col_buf.extend(struct.pack(
            "<iiiI 3f 4f 3f 2f",
            int(c.get("id", 0)),
            int(c.get("boneIndex", -1)),
            flags,
            int(c.get("collisionLayerMask", 0)) & 0xFFFFFFFF,
            float(pos[0]), float(pos[1]), float(pos[2]),
            float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3]),
            float(he[0]), float(he[1]), float(he[2]),
            float(sh.get("radius", 0.1)),
            float(sh.get("cylinderHeight", 0.0)),
        ))

    joints = payload.get("joints", [])
    joint_buf = bytearray()
    for j in joints:
        j_type = _JOINT_ENUM.get(j.get("type", "GENERIC_SPRING"), 1)
        flags = j_type & 0xFF
        if j.get("disableCollision", True):
            flags |= 1 << 8
        if j.get("isRootJoint", False):
            flags |= 1 << 9
        if any(j.get("linearLimit", {}).get("enabled", (False, False, False))):
            flags |= 1 << 10
        if any(j.get("angularLimit", {}).get("enabled", (False, False, False))):
            flags |= 1 << 11
        if any(j.get("linearSpring", {}).get("enabled", (False, False, False))):
            flags |= 1 << 12
        if any(j.get("angularSpring", {}).get("enabled", (False, False, False))):
            flags |= 1 << 13
        piv = j.get("pivotWorld", (0.0, 0.0, 0.0))
        rot = j.get("frameRotWorld", (1.0, 0.0, 0.0, 0.0))
        lo = j.get("linearLimit", {}).get("lower", (0.0, 0.0, 0.0))
        hi = j.get("linearLimit", {}).get("upper", (0.0, 0.0, 0.0))
        al = j.get("angularLimit", {})
        ls = j.get("linearSpring", {})
        aspr = j.get("angularSpring", {})
        lst = ls.get("bulletStiffness", (0.0, 0.0, 0.0))
        ldm = ls.get("bulletDamping", (0.0, 0.0, 0.0))
        ast = aspr.get("bulletStiffness", (0.0, 0.0, 0.0))
        joint_buf.extend(struct.pack(
            "<iiii 3f 4f 3f 3f 2f 3f 3f 3f",
            int(j.get("id", 0)),
            int(j.get("bodyAId", 0)),
            int(j.get("bodyBId", 0)),
            flags,
            float(piv[0]), float(piv[1]), float(piv[2]),
            float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3]),
            float(lo[0]), float(lo[1]), float(lo[2]),
            float(hi[0]), float(hi[1]), float(hi[2]),
            float(al.get("maxSwingRad", 0.0)),
            float(al.get("maxTwistRad", 0.0)),
            float(lst[0]), float(lst[1]), float(lst[2]),
            float(ldm[0]), float(ldm[1]), float(ldm[2]),
            float(ast[0]), float(ast[1]), float(ast[2]),
        ))

    pairs = payload.get("collisionIgnorePairs", [])
    pair_buf = bytearray()
    for p in pairs:
        pair_buf.extend(struct.pack("<II", int(p.get("a", 0)) & 0xFFFFFFFF, int(p.get("b", 0)) & 0xFFFFFFFF))

    sections = [
        (0x01, len(bones), 64, bytes(bone_buf)),
        (0x02, len(bodies), 96, bytes(body_buf)),
        (0x03, len(colliders), 64, bytes(col_buf)),
        (0x04, len(joints), 112, bytes(joint_buf)),
        (0x06, len(pairs), 8, bytes(pair_buf)),
    ]

    header_size = 16
    table_size = 16 * len(sections)
    cursor = _align16(header_size + table_size)
    table_bytes = bytearray()
    placed = []
    for sec_type, count, stride, blob in sections:
        cursor = _align16(cursor)
        table_bytes.extend(struct.pack("<IIII", sec_type, cursor, count, stride))
        placed.append((cursor, blob))
        cursor += len(blob)

    out = bytearray(struct.pack(
        "<4sHHII",
        RBSB_BINARY_MAGIC,
        RBSB_BINARY_VERSION,
        0,
        len(sections),
        0,
    ))
    out.extend(table_bytes)
    for offset, blob in placed:
        if offset > len(out):
            out.extend(bytes(offset - len(out)))
        out.extend(blob)
    return bytes(out)


def validate_rig_payload(payload, extra_issues=None):
    """Validate an exported ``.rbsb`` dict and return structured issue items."""
    issues = list(extra_issues or [])

    def report(level, code, message, name=""):
        issues.append({
            "level": level,
            "code": code,
            "message": message,
            "objectName": str(name or ""),
        })

    bones = payload.get("skeleton", {}).get("bones", [])
    seen_bones = set()
    for bone in bones:
        bname = bone.get("name", "")
        if not bname:
            report("ERROR", "EMPTY_BONE_NAME", "Skeleton contains a bone with an empty name.")
        elif bname in seen_bones:
            report("ERROR", "DUPLICATE_BONE_NAME", f"Duplicate bone name: {bname}", bname)
        seen_bones.add(bname)

    bodies = payload.get("bodies", [])
    body_ids = {b.get("id") for b in bodies}
    if not bodies:
        report("WARNING", "NO_RIGID_BODIES", "No rigid bodies collected for this armature.")

    for joint in payload.get("joints", []):
        jname = joint.get("name", "")
        for key in ("bodyAId", "bodyBId"):
            if joint.get(key) not in body_ids:
                report(
                    "ERROR",
                    "DANGLING_JOINT_BODY",
                    f"Joint '{jname}' references missing {key}={joint.get(key)}",
                    jname,
                )
        if joint.get("bodyAId") == joint.get("bodyBId"):
            report("ERROR", "SELF_JOINT", f"Joint '{jname}' connects a body to itself.", jname)

    for dl in (payload.get("auxiliaryConstraints") or {}).get("distanceLimits", ()) or ():
        dl_name = dl.get("name", "")
        for key in ("bodyAId", "bodyBId"):
            if dl.get(key) not in body_ids:
                report(
                    "ERROR",
                    "DANGLING_DISTANCE_LIMIT_BODY",
                    f"Distance limit '{dl_name}' references missing {key}={dl.get(key)}",
                    dl_name,
                )
        if dl.get("bodyAId") == dl.get("bodyBId"):
            report("ERROR", "SELF_DISTANCE_LIMIT", f"Distance limit '{dl_name}' connects a body to itself.", dl_name)

    chain_masses = {}
    for body in bodies:
        if body.get("motionType") != "DYNAMIC":
            continue
        mass = float(body.get("mass", 0.0) or 0.0)
        if mass < 0.001:
            report(
                "WARNING",
                "TINY_MASS",
                f"Dynamic body '{body.get('name', '')}' has mass {mass:.6f} < 0.001.",
                body.get("name", ""),
            )
        else:
            cid = body.get("chainIndex", -1)
            chain_masses.setdefault(cid, []).append(mass)

    for cid, masses in chain_masses.items():
        if len(masses) >= 2 and (max(masses) / min(masses)) > 50.0:
            report(
                "WARNING",
                "HIGH_MASS_RATIO",
                f"Chain {cid} dynamic mass ratio {max(masses) / min(masses):.1f}:1 exceeds 50:1.",
                f"chain:{cid}",
            )

    # Approximate initial body-vs-collider sphere overlap check (fast heuristic)
    colliders = payload.get("colliders", [])
    for body in bodies:
        if body.get("motionType") != "DYNAMIC":
            continue
        cmask = int(body.get("collisionCollideMask", 0) or 0) & int(body.get("collisionLayerMask", 0) or 0)
        if cmask == 0:
            continue
        pa = body.get("initialPosWorld", (0.0, 0.0, 0.0))
        ra = float(body.get("shape", {}).get("radius", 0.0) or 0.0)
        if ra <= 0.0:
            continue
        for col in colliders:
            if (body.get("kind") == "BODY") != (col.get("kind") == "COLLIDER"):
                continue
            if (cmask & int(col.get("collisionLayerMask", 0) or 0)) == 0:
                continue
            if col.get("boneIndex", -1) >= 0 and col["boneIndex"] == body.get("boneIndex"):
                continue
            pb = col.get("initialPosWorld", (0.0, 0.0, 0.0))
            rb = float(col.get("shape", {}).get("radius", 0.0) or 0.0)
            if rb <= 0.0:
                continue
            dx = float(pa[0]) - float(pb[0])
            dy = float(pa[1]) - float(pb[1])
            dz = float(pa[2]) - float(pb[2])
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            pen = (ra + rb) - dist
            if pen > 0.3 * min(ra, rb):
                report(
                    "WARNING",
                    "INITIAL_OVERLAP",
                    f"Initial overlap ({pen:.4f} m) between '{body.get('name', '')}' and '{col.get('name', '')}'.",
                    body.get("name", ""),
                )

    return issues


def _infer_group_tag(root_bone_name):
    lower = str(root_bone_name or "").lower()
    if any(tok in lower for tok in ("hair", "bang", "tail", "ponytail", "发", "辫")):
        return "Hair"
    if any(tok in lower for tok in ("skirt", "dress", "cape", "cloth", "coat", "裙", "披风")):
        return "Skirt"
    if any(tok in lower for tok in ("ribbon", "tie", "scarf", "sleeve", "带", "袖")):
        return "Ribbon"
    if any(tok in lower for tok in ("breast", "chest", "boob", "bust", "胸")):
        return "Breast"
    return "Default"


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Blender-dependent collectors, model exporter & Operators
# ---------------------------------------------------------------------------

try:
    import bpy
    from mathutils import Matrix, Quaternion, Vector
except ImportError:
    bpy = None
    Matrix = None
    Quaternion = None
    Vector = None


if bpy is not None:
    try:
        from .core import (
            DAMPED_FOLLOW_PREFIX,
            PREFIX,
            RBS_COLLISION_BIT,
            ROOT_COLLECTION,
            ROTATION_TRANSFER_PREFIX,
            SIMULATION_LIMIT_ROTATION_NAME,
            _matrix_from_flat,
            _ui_text,
        )
    except ImportError:
        PREFIX = "RBS_"
        ROOT_COLLECTION = "RBS_Physics"
        DAMPED_FOLLOW_PREFIX = "RBS_DAMPED_FOLLOW_"
        ROTATION_TRANSFER_PREFIX = "RBS_ROTATION_TRANSFER_"
        SIMULATION_LIMIT_ROTATION_NAME = "RBS_SIMULATION_LIMIT_ROTATION"
        RBS_COLLISION_BIT = 19

        def _ui_text(_context, chinese, english):
            return chinese or english

    _DEFAULT_MASK = 1 << RBS_COLLISION_BIT

    def _vec3_list(v):
        return [float(v[0]), float(v[1]), float(v[2])]

    def _quat_list_wxyz(q):
        return quat_normalize_wxyz((q.w, q.x, q.y, q.z))

    def _mat4_row_major(m):
        return [float(val) for row in m for val in row]

    def _matrix_from_rbs_initial(obj):
        values = obj.get("rbs_initial_world_matrix")
        if values is not None and len(values) == 16:
            return Matrix((
                (float(values[0]), float(values[1]), float(values[2]), float(values[3])),
                (float(values[4]), float(values[5]), float(values[6]), float(values[7])),
                (float(values[8]), float(values[9]), float(values[10]), float(values[11])),
                (float(values[12]), float(values[13]), float(values[14]), float(values[15])),
            ))
        return obj.matrix_world.copy()

    def _world_matrix_for_source(obj, depsgraph, pose_source):
        if pose_source == "INITIAL":
            if obj.get("rbs_initial_world_matrix") is not None:
                return _matrix_from_rbs_initial(obj)
            # Never read Bullet's simulated obj_eval.matrix_world for INITIAL/rest pose!
            return obj.matrix_world.copy()
        if depsgraph is not None:
            obj_eval = obj.evaluated_get(depsgraph)
            if obj_eval is not None:
                return obj_eval.matrix_world.copy()
        return obj.matrix_world.copy()

    def _rbs_bone_rest_anchor_matrix(arm_world, bone, bone_rest_mat):
        rot = bone_rest_mat.decompose()[1].normalized().to_matrix().to_4x4()
        rot.translation = arm_world @ bone.tail_local
        return rot

    def _rbs_bone_rest_body_matrix(arm_world, bone, bone_rest_mat):
        rot = bone_rest_mat.decompose()[1].normalized().to_matrix().to_4x4()
        rot.translation = arm_world @ ((bone.head_local + bone.tail_local) * 0.5)
        return rot

    def _xpbd_collider_bind_matrix(obj, armature, arm_world, bone, bone_rest_mat):
        # A hidden proxy's world matrix can be stale. Use its bone-parent
        # transform instead, retaining edits to the proxy's local offset.
        if obj.parent == armature and obj.parent_type == "BONE" and obj.parent_bone == bone.name:
            parent = arm_world if bone.use_relative_parent else (
                bone_rest_mat @ Matrix.Translation((0.0, bone.length, 0.0))
            )
            return parent @ obj.matrix_parent_inverse @ obj.matrix_basis
        # Cycle protection detaches colliders from simulated bones. Recreate
        # their generated geometry for the initial snap only.
        mat = _rbs_bone_rest_body_matrix(arm_world, bone, bone_rest_mat)
        if obj.get("rbs_collision_shape") == "CAPSULE":
            mat = mat @ Matrix.Rotation(-math.pi * 0.5, 4, "X")
        return mat

    def _has_bad_scale(obj):
        sx, sy, sz = float(obj.scale[0]), float(obj.scale[1]), float(obj.scale[2])
        if sx <= 0.0 or sy <= 0.0 or sz <= 0.0:
            return "NEGATIVE_SCALE", f"Object '{obj.name}' has zero or negative scale ({sx:.3f}, {sy:.3f}, {sz:.3f})."
        hi = max(sx, sy, sz)
        lo = min(sx, sy, sz)
        if lo > 0.0 and (hi / lo) > 1.05 and obj.type == "ARMATURE":
            return "NON_UNIFORM_SCALE", f"Armature '{obj.name}' has non-uniform scale ({sx:.3f}, {sy:.3f}, {sz:.3f})."
        return None

    def _is_rbs_proxy_object(obj):
        if obj.get("rbs_generated") or obj.get("rbs_ik_generated"):
            return True
        if obj.get("rbs_kind") in {
            "BODY", "ANCHOR", "CONSTRAINT", "DRIVER", "LIMIT_TARGET",
            "ROOT_FOLLOW", "COLLIDER", "REFERENCE_ARMATURE", "IK_SHAPE",
        }:
            return True
        root_coll = bpy.data.collections.get(ROOT_COLLECTION)
        if root_coll is not None:
            rbs_colls = {root_coll} | set(root_coll.children_recursive)
            if any(c in rbs_colls for c in obj.users_collection):
                return True
        return False

    def resolve_target_armature(context):
        """Resolve the target Armature from active object, parent, or ``rbs_armature``."""
        obj = getattr(context, "active_object", None) or getattr(context, "object", None)
        if obj is not None:
            if obj.type == "ARMATURE":
                return obj
            arm_name = obj.get("rbs_armature")
            if arm_name:
                arm = bpy.data.objects.get(str(arm_name))
                if arm is not None and arm.type == "ARMATURE":
                    return arm
            if obj.parent is not None and obj.parent.type == "ARMATURE":
                return obj.parent
            for mod in getattr(obj, "modifiers", ()):
                if mod.type == "ARMATURE" and mod.object is not None:
                    return mod.object
        for sel in getattr(context, "selected_objects", ()):
            if sel.type == "ARMATURE":
                return sel
        return None

    class _SceneExportSnapshot(AbstractContextManager):
        """Safely restore frame, pose mode, selection, active object, and mute flags."""

        def __init__(self, context, armature):
            self.context = context
            self.armature = armature
            self.frame = context.scene.frame_current
            self.pose_position = armature.data.pose_position
            self.active = context.view_layer.objects.active
            self.mode = getattr(self.active, "mode", "OBJECT") if self.active is not None else "OBJECT"
            self.selected = [obj for obj in context.selected_objects]
            self.rbw = getattr(context.scene, "rigidbody_world", None)
            self.rbw_enabled = bool(self.rbw.enabled) if self.rbw is not None else None
            self.excluded_layer_cols = []
            self._follow_ctx = None
            self.mutes = []
            if armature.pose is not None:
                for pb in armature.pose.bones:
                    for con in pb.constraints:
                        if con.name.startswith((f"{PREFIX}SIMULATION", DAMPED_FOLLOW_PREFIX)):
                            self.mutes.append((con, bool(con.mute)))

        def mute_simulation_constraints(self, muted=True):
            for con, _orig in self.mutes:
                con.mute = bool(muted)

        def disable_rigidbody_world(self):
            """Pause Bullet stepping and exclude RBS_Physics from depsgraph during multi-frame export."""
            if self.rbw is not None:
                try:
                    self.rbw.enabled = False
                except (AttributeError, ReferenceError, RuntimeError):
                    pass
            root_lc = getattr(self.context.view_layer, "layer_collection", None)
            if root_lc is not None:
                stack = [root_lc]
                while stack:
                    lc = stack.pop()
                    if lc.collection.name == ROOT_COLLECTION:
                        if not lc.exclude:
                            self.excluded_layer_cols.append((lc, False))
                            lc.exclude = True
                        continue
                    stack.extend(lc.children)

        def __enter__(self):
            try:
                from .core import _suspend_follow_handlers
                self._follow_ctx = _suspend_follow_handlers()
                self._follow_ctx.__enter__()
            except Exception:
                self._follow_ctx = None
            return self

        def __exit__(self, *exc):
            if self._follow_ctx is not None:
                try:
                    self._follow_ctx.__exit__(*exc)
                finally:
                    self._follow_ctx = None
            for lc, orig_exclude in reversed(self.excluded_layer_cols):
                try:
                    lc.exclude = orig_exclude
                except (AttributeError, ReferenceError, RuntimeError):
                    pass
            self.excluded_layer_cols.clear()
            if self.rbw is not None and self.rbw_enabled is not None:
                try:
                    self.rbw.enabled = self.rbw_enabled
                except (AttributeError, ReferenceError, RuntimeError):
                    pass
            for con, orig_mute in self.mutes:
                try:
                    con.mute = orig_mute
                except ReferenceError:
                    pass
            try:
                self.armature.data.pose_position = self.pose_position
            except ReferenceError:
                pass
            if self.context.scene.frame_current != self.frame:
                self.context.scene.frame_set(self.frame)
            try:
                if self.context.view_layer.objects.active is not None and self.context.view_layer.objects.active.mode != "OBJECT":
                    bpy.ops.object.mode_set(mode="OBJECT")
            except (RuntimeError, TypeError):
                pass
            for obj in list(self.context.selected_objects):
                try:
                    obj.select_set(False)
                except (RuntimeError, ReferenceError):
                    pass
            for obj in self.selected:
                try:
                    if obj.name in self.context.view_layer.objects:
                        obj.select_set(True)
                except (RuntimeError, ReferenceError):
                    pass
            try:
                if self.active is not None and self.active.name in self.context.view_layer.objects:
                    self.context.view_layer.objects.active = self.active
                    if self.mode in {"POSE", "EDIT", "OBJECT"} and self.active.mode != self.mode:
                        bpy.ops.object.mode_set(mode=self.mode)
            except (RuntimeError, TypeError, ReferenceError):
                pass
            self.context.view_layer.update()
            return False

    def _compute_bone_local_offset(bone_world_mat, obj_world_mat):
        inv = bone_world_mat.inverted_safe()
        rel = inv @ obj_world_mat
        loc, rot, _scale = rel.decompose()
        return _vec3_list(loc), _quat_list_wxyz(rot)

    def _make_shape_dict(
        shape_type,
        radius,
        half_extents,
        cylinder_height=0.0,
        margin=0.0,
        source_axis_was_z=False,
        length_scale=1.0,
        full_length=0.0,
    ):
        return {
            "type": shape_type,
            "radius": float(max(radius, 0.0)),
            "halfExtents": [float(max(half_extents[0], 0.0)), float(max(half_extents[1], 0.0)), float(max(half_extents[2], 0.0))],
            "cylinderHeight": float(max(cylinder_height, 0.0)),
            "capsuleAxis": "Y",
            "margin": float(max(margin, 0.0)),
            "sourceAxisWasZ": bool(source_axis_was_z),
            "lengthScale": float(max(length_scale, 0.0)),
            "fullLength": float(max(full_length, 0.0)),
        }

    def _read_collision_mask(obj, rb, fallback=_DEFAULT_MASK):
        if rb is not None and hasattr(rb, "collision_collections"):
            return bits_to_collision_mask(rb.collision_collections, 20)
        raw = obj.get("rbs_collision_layers")
        if raw is not None:
            return bits_to_collision_mask(raw, 20)
        return fallback

    def _extract_shape_and_rot(obj, rb, world_mat, extra_issues, is_rbs_body=False):
        loc, rot, scale = world_mat.decompose()
        raw_shape = str(obj.get("rbs_collision_shape") or (rb.collision_shape if rb is not None else "BOX"))
        margin = float(rb.collision_margin) if (rb is not None and getattr(rb, "use_margin", False)) else 0.0

        if is_rbs_body and obj.get("rbs_radius") is not None and obj.get("rbs_full_length") is not None:
            radius = max(float(obj.get("rbs_radius")), 0.0005)
            full_len = max(float(obj.get("rbs_full_length")), 0.001)
            len_scale = min(max(float(obj.get("rbs_length_scale", 0.85)), 0.05), 2.0)
            half_len = max(full_len * len_scale * 0.5, 0.0005)
            shape = _make_shape_dict(
                "BOX",
                radius=radius,
                half_extents=(radius, half_len, radius),
                margin=margin,
                length_scale=len_scale,
                full_length=full_len,
            )
            return loc, _quat_list_wxyz(rot), shape

        dims = obj.get("rbs_collision_dimensions")
        if dims is not None and len(dims) == 3:
            dx, dy, dz = abs(float(dims[0])), abs(float(dims[1])), abs(float(dims[2]))
        else:
            dx, dy, dz = abs(float(obj.dimensions[0])), abs(float(obj.dimensions[1])), abs(float(obj.dimensions[2]))
        dx = max(dx, 0.001)
        dy = max(dy, 0.001)
        dz = max(dz, 0.001)

        rot_wxyz = _quat_list_wxyz(rot)
        if raw_shape == "SPHERE":
            r = max(dx, dy, dz) * 0.5
            shape = _make_shape_dict("SPHERE", radius=r, half_extents=(r, r, r), margin=margin, full_length=2.0 * r)
            return loc, rot_wxyz, shape

        if raw_shape == "CAPSULE":
            # Blender Bullet CAPSULE is aligned to local +Z; canonicalize to +Y
            r = max(dx, dy) * 0.5
            cyl_h = max(dz - 2.0 * r, 0.0)
            total_half = r + cyl_h * 0.5
            canon_rot = canonicalize_capsule_quat_wxyz(rot_wxyz)
            shape = _make_shape_dict(
                "CAPSULE",
                radius=r,
                half_extents=(r, total_half, r),
                cylinder_height=cyl_h,
                margin=margin,
                source_axis_was_z=True,
                full_length=dz,
            )
            return loc, canon_rot, shape

        if raw_shape in {"CYLINDER", "CONE", "CONVEX_HULL", "MESH", "COMPOUND"}:
            extra_issues.append({
                "level": "WARNING",
                "code": "SHAPE_DOWNGRADED",
                "message": f"Object '{obj.name}' shape '{raw_shape}' downgraded to BOX/CAPSULE for GPU solver MVP.",
                "objectName": obj.name,
            })
            if raw_shape == "CYLINDER":
                r = max(dx, dy) * 0.5
                cyl_h = max(dz - 2.0 * r, 0.0)
                canon_rot = canonicalize_capsule_quat_wxyz(rot_wxyz)
                shape = _make_shape_dict(
                    "CAPSULE",
                    radius=r,
                    half_extents=(r, r + cyl_h * 0.5, r),
                    cylinder_height=cyl_h,
                    margin=margin,
                    source_axis_was_z=True,
                    full_length=dz,
                )
                return loc, canon_rot, shape

        # Default BOX (local Y length convention for RBS boxes)
        hx, hy, hz = dx * 0.5, dy * 0.5, dz * 0.5
        r_min = max(min(hx, hz), 0.0005)
        shape = _make_shape_dict("BOX", radius=r_min, half_extents=(hx, hy, hz), margin=margin, full_length=dy)
        return loc, rot_wxyz, shape

    def _collect_joint_record(joint_id, joint_obj, con, body_a_id, body_b_id, chain_index, world_mat):
        loc, rot, _scale = world_mat.decompose()
        ctype = str(getattr(con, "type", "GENERIC_SPRING"))
        if ctype not in _JOINT_ENUM:
            ctype = "GENERIC"

        if ctype == "FIXED":
            lin_en = [True, True, True]
            lin_lo = [0.0, 0.0, 0.0]
            lin_hi = [0.0, 0.0, 0.0]
            ang_en = [True, True, True]
            ang_lo = [0.0, 0.0, 0.0]
            ang_hi = [0.0, 0.0, 0.0]
            max_swing, max_twist = 0.0, 0.0
            ls_en = [False, False, False]
            as_en = [False, False, False]
        elif ctype == "POINT":
            lin_en = [True, True, True]
            lin_lo = [0.0, 0.0, 0.0]
            lin_hi = [0.0, 0.0, 0.0]
            ang_en = [False, False, False]
            ang_lo = [-math.pi, -math.pi, -math.pi]
            ang_hi = [math.pi, math.pi, math.pi]
            max_swing, max_twist = math.pi, math.pi
            ls_en = [False, False, False]
            as_en = [False, False, False]
        elif ctype == "HINGE":
            lin_en = [True, True, True]
            lin_lo = [0.0, 0.0, 0.0]
            lin_hi = [0.0, 0.0, 0.0]
            use_z = bool(getattr(con, "use_limit_ang_z", False))
            z_lo = float(getattr(con, "limit_ang_z_lower", -math.pi))
            z_hi = float(getattr(con, "limit_ang_z_upper", math.pi))
            ang_en = [True, True, use_z]
            ang_lo = [0.0, 0.0, z_lo]
            ang_hi = [0.0, 0.0, z_hi]
            max_swing = max(abs(z_lo), abs(z_hi)) if use_z else math.pi
            max_twist = 0.0
            ls_en = [False, False, False]
            as_en = [False, False, False]
        else:
            lin_en = [bool(getattr(con, f"use_limit_lin_{ax}", False)) for ax in "xyz"]
            lin_lo = [float(getattr(con, f"limit_lin_{ax}_lower", 0.0)) for ax in "xyz"]
            lin_hi = [float(getattr(con, f"limit_lin_{ax}_upper", 0.0)) for ax in "xyz"]
            ang_en = [bool(getattr(con, f"use_limit_ang_{ax}", False)) for ax in "xyz"]
            ang_lo = [float(getattr(con, f"limit_ang_{ax}_lower", 0.0)) for ax in "xyz"]
            ang_hi = [float(getattr(con, f"limit_ang_{ax}_upper", 0.0)) for ax in "xyz"]
            if joint_obj.get("rbs_max_swing_rad") is not None:
                max_swing = max(float(joint_obj.get("rbs_max_swing_rad")), 0.0)
            else:
                max_swing = max(abs(ang_lo[0]), abs(ang_hi[0]), abs(ang_lo[2]), abs(ang_hi[2]))
            if joint_obj.get("rbs_max_twist_rad") is not None:
                max_twist = max(float(joint_obj.get("rbs_max_twist_rad")), 0.0)
            else:
                max_twist = max(abs(ang_lo[1]), abs(ang_hi[1]))
            is_spring = ctype == "GENERIC_SPRING"
            ls_en = [bool(is_spring and getattr(con, f"use_spring_{ax}", False)) for ax in "xyz"]
            as_en = [bool(is_spring and getattr(con, f"use_spring_ang_{ax}", False)) for ax in "xyz"]

        ls_stiff = [float(getattr(con, f"spring_stiffness_{ax}", 0.0)) for ax in "xyz"]
        ls_damp = [float(getattr(con, f"spring_damping_{ax}", 0.0)) for ax in "xyz"]
        # The XPBD and Unity converters apply their own angular calibration.
        from .core import _original_joint_angles
        angles = _original_joint_angles(joint_obj)
        as_stiff, as_damp = angles[:3], angles[3:]

        return {
            "id": joint_id,
            "name": joint_obj.name,
            "type": ctype,
            "chainIndex": chain_index,
            "isRootJoint": bool(joint_obj.get("rbs_is_root_joint", False)),
            "bodyAId": body_a_id,
            "bodyBId": body_b_id,
            "disableCollision": bool(getattr(con, "disable_collisions", True)),
            "pivotWorld": _vec3_list(loc),
            "frameRotWorld": _quat_list_wxyz(rot),
            "jointAligned": bool(joint_obj.get("rbs_joint_aligned", True)),
            "linearLimit": {"enabled": lin_en, "lower": lin_lo, "upper": lin_hi},
            "angularLimit": {
                "enabled": ang_en,
                "mode": "SWING_TWIST_CONIC" if joint_obj.get("rbs_generated") else "EULER_BOX",
                "maxSwingRad": float(max_swing),
                "maxTwistRad": float(max_twist),
                "lowerEulerRad": ang_lo,
                "upperEulerRad": ang_hi,
            },
            "linearSpring": {"enabled": ls_en, "bulletStiffness": ls_stiff, "bulletDamping": ls_damp},
            "angularSpring": {"enabled": as_en, "bulletStiffness": as_stiff, "bulletDamping": as_damp},
        }

    def _resolve_driver_point_source(target_obj, subtarget, head_tail, armature, bone_name_to_idx, body_obj_to_id, body_world_mats, body_raw_mats=None):
        if target_obj is None:
            return {"kind": "NONE", "bodyId": -1, "boneIndex": -1, "headTail": 0.0, "localOffset": [0.0, 0.0, 0.0]}
        if target_obj == armature and subtarget in bone_name_to_idx:
            return {
                "kind": "BONE_POINT",
                "bodyId": -1,
                "boneIndex": bone_name_to_idx[subtarget],
                "headTail": float(head_tail),
                "localOffset": [0.0, 0.0, 0.0],
            }
        if target_obj in body_obj_to_id:
            return {
                "kind": "BODY_LOCAL_POINT",
                "bodyId": body_obj_to_id[target_obj],
                "boneIndex": -1,
                "headTail": 0.0,
                "localOffset": [0.0, 0.0, 0.0],
            }
        # DRIVER empty parented to or tagged with rbs_source_body
        src_body = None
        src_name = target_obj.get("rbs_source_body")
        if src_name:
            cand = bpy.data.objects.get(str(src_name))
            if cand in body_obj_to_id:
                src_body = cand
        if src_body is None and target_obj.parent in body_obj_to_id:
            src_body = target_obj.parent
        if src_body is not None:
            bid = body_obj_to_id[src_body]
            bmat = body_world_mats[bid]
            if target_obj.parent == src_body and target_obj.get("rbs_initial_world_matrix") is None:
                raw_bmat = body_raw_mats[bid] if (body_raw_mats is not None and bid in body_raw_mats) else bmat
                rel_mat = target_obj.matrix_parent_inverse @ target_obj.matrix_basis
                world_pt = raw_bmat @ rel_mat.translation
                local_pt = bmat.inverted_safe() @ world_pt
            else:
                tmat = _matrix_from_rbs_initial(target_obj)
                local_pt = bmat.inverted_safe() @ tmat.translation
            return {
                "kind": "BODY_LOCAL_POINT",
                "bodyId": bid,
                "boneIndex": -1,
                "headTail": 0.0,
                "localOffset": _vec3_list(local_pt),
            }
        return {"kind": "NONE", "bodyId": -1, "boneIndex": -1, "headTail": 0.0, "localOffset": [0.0, 0.0, 0.0]}

    def _resolve_damped_follow_body_id(target_obj, body_obj_to_id):
        if target_obj is None:
            return -1
        bid = body_obj_to_id.get(target_obj, -1)
        if bid >= 0:
            return bid
        src_name = target_obj.get("rbs_source_body")
        if src_name:
            cand = bpy.data.objects.get(str(src_name))
            if cand in body_obj_to_id:
                return body_obj_to_id[cand]
        if target_obj.parent in body_obj_to_id:
            return body_obj_to_id[target_obj.parent]
        return -1

    def collect_armature_rbsb(
        context,
        armature,
        include_vanilla=False,
        pose_source="INITIAL",
        convention="GLTF_FRONT_MINUS_Y",
        linked_model_rel="",
        model_format="NONE",
        linked_model_sha256="",
        validate=True,
        xpbd_bind=False,
    ):
        """Collect the ``.rbsb`` payload and issues for ``armature``.

        Internal solver callers can skip export preflight with ``validate=False``.
        ``xpbd_bind`` derives offsets in one rest space before sampling animation.
        Issues found while collecting objects are always returned.
        """
        if armature is None or armature.type != "ARMATURE":
            raise ValueError("Target object must be an Armature.")

        extra_issues = []
        scale_issue = _has_bad_scale(armature)
        if scale_issue is not None:
            extra_issues.append({
                "level": "ERROR" if scale_issue[0] == "NEGATIVE_SCALE" else "WARNING",
                "code": scale_issue[0],
                "message": scale_issue[1],
                "objectName": armature.name,
            })
        if armature.get("rbs_physics_muted"):
            extra_issues.append({
                "level": "WARNING",
                "code": "PHYSICS_MUTED",
                "message": f"Armature '{armature.name}' has rbs_physics_muted=True (baked keyframes may already contain physics).",
                "objectName": armature.name,
            })

        scene = context.scene
        settings = getattr(scene, "rbs_settings", None)
        rbw = getattr(scene, "rigidbody_world", None)

        with _SceneExportSnapshot(context, armature):
            if pose_source == "START_FRAME" and settings is not None:
                scene.frame_set(int(getattr(settings, "bake_frame_start", scene.frame_start)))
            context.view_layer.update()
            depsgraph = context.evaluated_depsgraph_get()
            arm_eval = armature.evaluated_get(depsgraph)
            arm_world = (arm_eval if xpbd_bind else armature).matrix_world.copy()

            # 1. Skeleton hierarchy (topological parent-first ordering)
            ordered_bones = []
            visited = set()

            def _visit_bone(bone):
                if bone.name in visited:
                    return
                if bone.parent is not None:
                    _visit_bone(bone.parent)
                visited.add(bone.name)
                ordered_bones.append(bone)

            for b in armature.data.bones:
                _visit_bone(b)

            bone_name_to_idx = {}
            bone_rest_mats = {}
            bone_sim_mats = {}
            bones_out = []
            for idx, bone in enumerate(ordered_bones):
                bone_name_to_idx[bone.name] = idx
                parent_idx = bone_name_to_idx[bone.parent.name] if bone.parent is not None else -1
                path = bones_out[parent_idx]["path"] + "/" + bone.name if parent_idx >= 0 else bone.name

                rest_mat = arm_world @ bone.matrix_local
                rest_head = arm_world @ bone.head_local
                rest_tail = arm_world @ bone.tail_local
                _rl, rest_rot, _rs = rest_mat.decompose()
                bone_rest_mats[idx] = rest_mat

                pb_eval = arm_eval.pose.bones.get(bone.name) if arm_eval.pose is not None else None
                if pb_eval is not None:
                    sim_mat = arm_eval.matrix_world @ pb_eval.matrix
                    sim_head = arm_eval.matrix_world @ pb_eval.head
                    _sl, sim_rot, _ss = sim_mat.decompose()
                    bone_sim_mats[idx] = sim_mat
                else:
                    sim_head, sim_rot = rest_head, rest_rot
                    bone_sim_mats[idx] = rest_mat

                bones_out.append({
                    "index": idx,
                    "name": bone.name,
                    "parentIndex": parent_idx,
                    "path": path,
                    "useConnect": bool(bone.use_connect),
                    "length": float((rest_tail - rest_head).length),
                    "restHeadWorld": _vec3_list(rest_head),
                    "restTailWorld": _vec3_list(rest_tail),
                    "restRotWorld": _quat_list_wxyz(rest_rot),
                    "simPoseHeadWorld": _vec3_list(sim_head),
                    "simPoseRotWorld": _quat_list_wxyz(sim_rot),
                })

            # 2. Partition RBS objects owned by this armature
            rbs_anchors = []
            rbs_distance_anchors = []
            rbs_bodies = []
            rbs_colliders = []
            rbs_joints = []
            rbs_distance_sliders = []
            rbs_distance_points = {}
            rbs_owned_set = set()

            arm_name = armature.name
            owned_objects = (
                obj for obj in bpy.data.objects
                if obj.get("rbs_generated") and str(obj.get("rbs_armature", "")) == arm_name
            )
            for obj in sorted(owned_objects, key=lambda o: o.name):
                kind = str(obj.get("rbs_kind", ""))
                rbs_owned_set.add(obj)
                if kind == "ANCHOR":
                    rbs_anchors.append(obj)
                elif kind == "DISTANCE_ANCHOR":
                    rbs_distance_anchors.append(obj)
                elif kind == "BODY":
                    rbs_bodies.append(obj)
                elif kind == "COLLIDER":
                    # A deleted bone / removed passive rigid body must not leave a
                    # world-space obstacle at its last transform.
                    if (obj.get("rbs_bone") in bone_name_to_idx
                            and obj.rigid_body is not None and obj.rigid_body.type == "PASSIVE"):
                        rbs_colliders.append(obj)
                    else:
                        extra_issues.append({"level": "WARNING", "code": "INVALID_BONE_COLLIDER",
                                             "message": f"Skipping unbound collider '{obj.name}'.",
                                             "objectName": obj.name})
                elif kind == "CONSTRAINT" and obj.rigid_body_constraint is not None:
                    rbs_joints.append(obj)
                elif kind == "DISTANCE_CONSTRAINT" and obj.rigid_body_constraint is not None:
                    role = str(obj.get("rbs_dist_role", "") or "")
                    if role == "SLIDER_LIMIT":
                        rbs_distance_sliders.append(obj)
                    elif role == "ANCHOR_POINT":
                        did = str(obj.get("rbs_dist_id", "") or "")
                        if did:
                            rbs_distance_points[did] = obj

            # 3. Build chains registry from rbs_chain_id
            chain_id_to_idx = {}
            chain_bodies_map = {}
            for obj in rbs_bodies:
                cid = str(obj.get("rbs_chain_id", "") or "")
                if cid:
                    chain_bodies_map.setdefault(cid, []).append(obj)
            # Objects are name-sorted. Keep the same first match as the old per-chain scans.
            anchor_follow_by_chain = {}
            for obj in rbs_anchors:
                cid = str(obj.get("rbs_chain_id", "") or "")
                if cid:
                    chain_bodies_map.setdefault(cid, [])
                    follow = obj.get("rbs_follow_strength")
                    if follow is not None:
                        anchor_follow_by_chain.setdefault(cid, follow)
            first_joint_by_chain = {}
            for obj in rbs_joints:
                first_joint_by_chain.setdefault(str(obj.get("rbs_chain_id", "")), obj)

            chains_out = []
            for cid in sorted(chain_bodies_map.keys()):
                c_idx = len(chains_out)
                chain_id_to_idx[cid] = c_idx
                members = sorted(chain_bodies_map[cid], key=lambda o: int(o.get("rbs_chain_index", 0) or 0))
                b_indices = []
                for m in members:
                    bi = bone_name_to_idx.get(str(m.get("rbs_bone", "")), -1)
                    if bi >= 0:
                        b_indices.append(bi)
                root_bi = b_indices[0] if b_indices else -1
                root_name = bones_out[root_bi]["name"] if root_bi >= 0 else ""
                sample = members[0] if members else None
                sample_rb = sample.rigid_body if sample is not None else None
                sample_joint = first_joint_by_chain.get(cid)

                follow_str = float(sample.get("rbs_follow_strength", 0.5)) if sample is not None else 0.5
                follow_str = float(anchor_follow_by_chain.get(cid, follow_str))

                chains_out.append({
                    "chainId": cid,
                    "groupTag": _infer_group_tag(root_name),
                    "rootBoneIndex": root_bi,
                    "boneIndices": b_indices,
                    "followStrength": follow_str,
                    "dampedFollowStrength": float(getattr(settings, "damped_follow_strength", 0.5)) if settings is not None else 0.5,
                    "collisionMask": _read_collision_mask(sample, sample_rb, _DEFAULT_MASK) if sample is not None else _DEFAULT_MASK,
                    "taper": {
                        "radiusTip": float(sample.get("rbs_taper_radius_tip", 1.0)) if sample is not None else 1.0,
                        "massTip": float(sample.get("rbs_taper_mass_tip", 1.0)) if sample is not None else 1.0,
                        "stiffnessTip": float(sample.get("rbs_taper_stiffness_tip", 1.0)) if sample is not None else 1.0,
                        "swingTip": float(sample.get("rbs_taper_swing_tip", 1.0)) if sample is not None else 1.0,
                    },
                    "uiParams": {
                        "springStiffnessUi": float(sample_joint.get("rbs_spring_stiffness_ui", getattr(settings, "spring_stiffness", 10.0))) if sample_joint is not None else 10.0,
                        "springDampingUi": float(sample_joint.get("rbs_spring_damping_ui", getattr(settings, "spring_damping", 7.5))) if sample_joint is not None else 7.5,
                        "angularSpringScale": float(sample_joint.get("rbs_angular_spring_scale", getattr(settings, "angular_spring_scale", 1.0))) if sample_joint is not None else 1.0,
                        "useAngleLimit": bool(sample_joint.get("rbs_use_angle_limit", True)) if sample_joint is not None else True,
                        "usePoseAngleClamp": bool(sample.get("rbs_use_pose_angle_clamp", False)) if sample is not None else False,
                    },
                })

            # 4. Collect bodies (ANCHOR first, then BODY, then optional vanilla)
            bodies_out = []
            body_obj_to_id = {}
            body_world_mats = {}
            body_raw_mats = {}
            ref_bone_mats = bone_rest_mats if pose_source == "INITIAL" else bone_sim_mats

            def _add_body(obj, kind, motion_type, is_rbs_body=False):
                si = _has_bad_scale(obj)
                if si is not None and si[0] == "NEGATIVE_SCALE":
                    extra_issues.append({"level": "ERROR", "code": si[0], "message": si[1], "objectName": obj.name})
                bid = len(bodies_out)
                body_obj_to_id[obj] = bid
                bname = str(obj.get("rbs_bone", "") or obj.get("rbs_follow_bone", "") or "")
                if not bname and obj.parent == armature and obj.parent_type == "BONE":
                    bname = obj.parent_bone
                bone_idx = bone_name_to_idx.get(bname, -1)

                wmat = _world_matrix_for_source(obj, depsgraph, pose_source)
                # Bullet proxies can remain at the creation frame after the
                # one-shot follow flags expire. Their world poses must never
                # cancel out keyed armature motion in the XPBD local offsets.
                if pose_source == "INITIAL" and bone_idx >= 0 and (xpbd_bind or obj.get("rbs_initial_world_matrix") is None):
                    if xpbd_bind and obj.get("rbs_kind") == "DISTANCE_ANCHOR":
                        local = _matrix_from_flat(obj.get("rbs_root_follow_matrix"))
                        if local is not None:
                            wmat = bone_rest_mats[bone_idx] @ local
                    elif kind == "ANCHOR":
                        # _update_dynamic_root_anchors() mutates ANCHOR.matrix_world on every frame;
                        # reconstruct its exact rest pose from the owning bone's rest tail & rotation.
                        wmat = _rbs_bone_rest_anchor_matrix(arm_world, ordered_bones[bone_idx], bone_rest_mats[bone_idx])
                    elif kind == "BODY" and (xpbd_bind or obj.get("rbs_initial_follow_frame") is not None):
                        # reset_body_positions() may have relocated BODY.matrix_world on a non-rest frame.
                        wmat = _rbs_bone_rest_body_matrix(arm_world, ordered_bones[bone_idx], bone_rest_mats[bone_idx])

                body_raw_mats[bid] = wmat
                rb = obj.rigid_body
                loc, rot_wxyz, shape = _extract_shape_and_rot(obj, rb, wmat, extra_issues, is_rbs_body=is_rbs_body)
                canonical_mat = Matrix.Translation(loc) @ Quaternion(rot_wxyz).to_matrix().to_4x4()
                body_world_mats[bid] = canonical_mat

                if bone_idx >= 0:
                    off_pos, off_rot = _compute_bone_local_offset(ref_bone_mats[bone_idx], canonical_mat)
                else:
                    off_pos, off_rot = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]

                cid = str(obj.get("rbs_chain_id", "") or "")
                chain_idx = chain_id_to_idx.get(cid, -1)
                node_idx = int(obj.get("rbs_chain_index", -1)) if is_rbs_body else -1

                lim_dict = {"enabled": False, "targetBoneIndex": -1, "headTail": 0.5, "maxDistance": 0.0}
                for con in obj.constraints:
                    if con.type == "LIMIT_DISTANCE" and not con.mute:
                        tb_idx = bone_idx
                        ht = float(obj.get("rbs_limit_head_tail", getattr(con, "head_tail", 0.5)))
                        if con.target == armature and con.subtarget in bone_name_to_idx:
                            tb_idx = bone_name_to_idx[con.subtarget]
                        elif con.target is not None and con.target.get("rbs_bone") in bone_name_to_idx:
                            tb_idx = bone_name_to_idx[str(con.target.get("rbs_bone"))]
                        dist_val = float(obj.get("rbs_limit_distance", getattr(con, "distance", 0.0)))
                        lim_dict = {
                            "enabled": True,
                            "targetBoneIndex": tb_idx,
                            "headTail": ht,
                            "maxDistance": max(dist_val, 0.0),
                        }
                        break

                mask = 0 if kind == "ANCHOR" else _read_collision_mask(obj, rb, _DEFAULT_MASK)
                if is_rbs_body and (chain_idx < 0 or bone_idx < 0 or rb is None):
                    mask = 0
                mass = 0.0 if motion_type != "DYNAMIC" else float(rb.mass if rb is not None else 0.5)
                bodies_out.append({
                    "id": bid,
                    "name": obj.name,
                    "kind": kind,
                    "chainIndex": chain_idx,
                    "nodeIndexInChain": node_idx,
                    "boneIndex": bone_idx,
                    "motionType": motion_type,
                    "followMode": str(obj.get("rbs_follow_mode", "NONE" if motion_type == "DYNAMIC" else "BONE")),
                    "followStrength": float(obj.get("rbs_follow_strength", 1.0 if motion_type == "KINEMATIC" else 0.0)),
                    "shape": shape,
                    "mass": mass,
                    "linearDamping": float(rb.linear_damping if (rb is not None and motion_type == "DYNAMIC") else 0.0),
                    "angularDamping": float(rb.angular_damping if (rb is not None and motion_type == "DYNAMIC") else 0.0),
                    "friction": float(rb.friction if rb is not None else 0.5),
                    "restitution": float(rb.restitution if rb is not None else 0.0),
                    "collisionLayerMask": mask,
                    "collisionCollideMask": mask,
                    "initialPosWorld": _vec3_list(loc),
                    "initialRotWorld": rot_wxyz,
                    "boneLocalOffsetPos": off_pos,
                    "boneLocalOffsetRot": off_rot,
                    "limitDistance": lim_dict,
                })

            for anc in rbs_anchors:
                _add_body(anc, "ANCHOR", "KINEMATIC", is_rbs_body=False)
            for danc in rbs_distance_anchors:
                _add_body(danc, "ANCHOR", "KINEMATIC", is_rbs_body=False)
            for body in sorted(rbs_bodies, key=lambda o: (str(o.get("rbs_chain_id", "")), int(o.get("rbs_chain_index", 0) or 0), o.name)):
                _add_body(body, "BODY", "DYNAMIC", is_rbs_body=True)

            # 5. Collect RBS colliders
            colliders_out = []

            def _add_collider(obj, kind):
                si = _has_bad_scale(obj)
                if si is not None and si[0] == "NEGATIVE_SCALE":
                    extra_issues.append({"level": "ERROR", "code": si[0], "message": si[1], "objectName": obj.name})
                cid_num = len(colliders_out)
                wmat = _world_matrix_for_source(obj, depsgraph, pose_source)
                rb = obj.rigid_body
                bname = str(obj.get("rbs_bone", "") or "")
                if not bname and obj.parent == armature and obj.parent_type == "BONE":
                    bname = obj.parent_bone
                bone_idx = bone_name_to_idx.get(bname, -1)
                fmode = str(obj.get("rbs_follow_mode", "BONE" if bone_idx >= 0 else "WORLD_STATIC"))
                if fmode not in _FOLLOW_ENUM:
                    fmode = "BONE" if bone_idx >= 0 else "WORLD_STATIC"
                if xpbd_bind and kind == "COLLIDER" and bone_idx >= 0 and fmode != "WORLD_STATIC":
                    wmat = _xpbd_collider_bind_matrix(
                        obj, armature, arm_world, ordered_bones[bone_idx], bone_rest_mats[bone_idx],
                    )
                loc, rot_wxyz, shape = _extract_shape_and_rot(obj, rb, wmat, extra_issues, is_rbs_body=False)
                if bone_idx >= 0:
                    canonical_mat = Matrix.Translation(loc) @ Quaternion(rot_wxyz).to_matrix().to_4x4()
                    off_pos, off_rot = _compute_bone_local_offset(ref_bone_mats[bone_idx], canonical_mat)
                else:
                    off_pos, off_rot = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
                colliders_out.append({
                    "id": cid_num,
                    "name": obj.name,
                    "kind": kind,
                    "boneIndex": bone_idx,
                    "followMode": fmode,
                    "shape": shape,
                    "friction": float(rb.friction if rb is not None else 0.7),
                    "restitution": float(rb.restitution if rb is not None else 0.0),
                    "collisionLayerMask": _read_collision_mask(obj, rb, _DEFAULT_MASK),
                    "initialPosWorld": _vec3_list(loc),
                    "initialRotWorld": rot_wxyz,
                    "boneLocalOffsetPos": off_pos,
                    "boneLocalOffsetRot": off_rot,
                })

            for col in rbs_colliders:
                _add_collider(col, "COLLIDER")

            # 6. Optional vanilla Blender rigid-body fallback
            vanilla_joints = []
            if include_vanilla:
                referenced_objs = set()
                if armature.pose is not None:
                    for pb in armature.pose.bones:
                        for con in pb.constraints:
                            tgt = getattr(con, "target", None)
                            if tgt is not None and tgt != armature and tgt not in rbs_owned_set and not tgt.get("rbs_generated"):
                                if tgt.rigid_body is not None:
                                    referenced_objs.add(tgt)
                for obj in bpy.data.objects:
                    if obj in rbs_owned_set or obj.get("rbs_generated") or obj.rigid_body is None:
                        continue
                    if obj.parent == armature:
                        referenced_objs.add(obj)
                # Expand through connected rigid_body_constraints
                all_vanilla_cons = [
                    o for o in bpy.data.objects
                    if o not in rbs_owned_set and not o.get("rbs_generated") and o.rigid_body_constraint is not None
                ]
                changed = True
                while changed:
                    changed = False
                    for jc in all_vanilla_cons:
                        con = jc.rigid_body_constraint
                        o1, o2 = con.object1, con.object2
                        if (o1 in referenced_objs or o2 in referenced_objs) and o1 is not None and o2 is not None:
                            for o in (o1, o2):
                                if o not in referenced_objs and not o.get("rbs_generated") and o.rigid_body is not None:
                                    referenced_objs.add(o)
                                    changed = True

                for obj in sorted(referenced_objs, key=lambda o: o.name):
                    rb = obj.rigid_body
                    if rb.type == "PASSIVE":
                        _add_collider(obj, "VANILLA_PASSIVE")
                    elif rb.kinematic:
                        _add_body(obj, "VANILLA_KINEMATIC", "KINEMATIC")
                    else:
                        _add_body(obj, "VANILLA_DYNAMIC", "DYNAMIC")

                for jc in sorted(all_vanilla_cons, key=lambda o: o.name):
                    con = jc.rigid_body_constraint
                    if con.object1 in body_obj_to_id or con.object2 in body_obj_to_id:
                        vanilla_joints.append(jc)

            # 7. Collect joints & ignore pairs
            joints_out = []
            ignore_set = set()
            for j_obj in rbs_joints + vanilla_joints:
                con = j_obj.rigid_body_constraint
                if con is None:
                    continue
                o1, o2 = con.object1, con.object2
                if o1 not in body_obj_to_id or o2 not in body_obj_to_id:
                    extra_issues.append({
                        "level": "ERROR",
                        "code": "MISSING_JOINT_ENDPOINT",
                        "message": f"Joint '{j_obj.name}' endpoint missing or not exported (object1={getattr(o1, 'name', None)}, object2={getattr(o2, 'name', None)}).",
                        "objectName": j_obj.name,
                    })
                    continue
                id_a = body_obj_to_id[o1]
                id_b = body_obj_to_id[o2]
                cid = str(j_obj.get("rbs_chain_id", "") or o2.get("rbs_chain_id", "") or "")
                c_idx = chain_id_to_idx.get(cid, -1)
                wmat = _world_matrix_for_source(j_obj, depsgraph, pose_source)
                if pose_source == "INITIAL" and j_obj.get("rbs_initial_world_matrix") is None:
                    if j_obj.parent in body_obj_to_id:
                        p_bid = body_obj_to_id[j_obj.parent]
                        wmat = body_raw_mats[p_bid] @ j_obj.matrix_parent_inverse @ j_obj.matrix_basis
                    elif j_obj.get("rbs_generated") and (xpbd_bind or o2.get("rbs_initial_follow_frame") is not None):
                        c_bname = str(o2.get("rbs_bone", "") or "")
                        c_bi = bone_name_to_idx.get(c_bname, -1)
                        if c_bi >= 0:
                            c_bone = ordered_bones[c_bi]
                            wmat = bone_rest_mats[c_bi].decompose()[1].normalized().to_matrix().to_4x4()
                            wmat.translation = arm_world @ c_bone.head_local
                rec = _collect_joint_record(len(joints_out), j_obj, con, id_a, id_b, c_idx, wmat)
                joints_out.append(rec)
                if rec["disableCollision"] and id_a != id_b:
                    ignore_set.add((min(id_a, id_b), max(id_a, id_b)))

            # 7b. Collect two-bone distance limits
            distance_limits_out = []
            tail_guard_on = bool(getattr(settings, "distance_limit_tail_guard", True)) if settings is not None else True
            for sl in rbs_distance_sliders:
                did = str(sl.get("rbs_dist_id", "") or "")
                ep_a_name = str(sl.get("rbs_endpoint_a", "") or "")
                ep_b_name = str(sl.get("rbs_endpoint_b", "") or "")
                obj_a = bpy.data.objects.get(ep_a_name) if ep_a_name else None
                if obj_a is None and did in rbs_distance_points:
                    obj_a = rbs_distance_points[did].rigid_body_constraint.object1
                obj_b = sl.rigid_body_constraint.object2
                if obj_b is None and ep_b_name:
                    obj_b = bpy.data.objects.get(ep_b_name)
                if obj_a not in body_obj_to_id or obj_b not in body_obj_to_id or obj_a == obj_b:
                    continue
                ba = str(sl.get("rbs_bone_a", "") or "")
                bb = str(sl.get("rbs_bone_b", "") or "")
                id_a = body_obj_to_id[obj_a]
                id_b = body_obj_to_id[obj_b]
                mult = max(float(sl.get("rbs_dist_multiplier", 1.2)), 0.1)
                min_mult = max(0.0, min(float(sl.get("rbs_dist_min_multiplier", 0.0)), mult))
                init_d = max(float(sl.get("rbs_initial_distance", 0.0)), 0.0)
                max_d = max(float(sl.get("rbs_max_distance", 0.0)), 0.0)
                min_d = min(max(float(sl.get("rbs_min_distance", init_d * min_mult)), 0.0), max_d)
                rec = {
                    "id": len(distance_limits_out),
                    "name": sl.name,
                    "distId": did,
                    "boneAName": ba,
                    "boneBName": bb,
                    "boneAIndex": bone_name_to_idx.get(ba, -1),
                    "boneBIndex": bone_name_to_idx.get(bb, -1),
                    "bodyAId": id_a,
                    "bodyBId": id_b,
                    "localAnchorA": [0.0, 0.0, 0.0],
                    "localAnchorB": [0.0, 0.0, 0.0],
                    "initialDistance": init_d,
                    "multiplier": mult,
                    "minMultiplier": min_mult,
                    "maxDistance": max_d,
                    "minDistance": min_d,
                    "compliance": 0.0,
                }
                if (
                    tail_guard_on
                    and obj_a.get("rbs_kind") == "BODY"
                    and obj_b.get("rbs_kind") == "BODY"
                ):
                    bi_a = bone_name_to_idx.get(ba, -1)
                    bi_b = bone_name_to_idx.get(bb, -1)
                    if bi_a >= 0 and bi_b >= 0:
                        tail_a_w = ref_bone_mats[bi_a] @ Vector((0.0, float(ordered_bones[bi_a].length), 0.0))
                        tail_b_w = ref_bone_mats[bi_b] @ Vector((0.0, float(ordered_bones[bi_b].length), 0.0))
                        la_tail = body_world_mats[id_a].inverted_safe() @ tail_a_w
                        lb_tail = body_world_mats[id_b].inverted_safe() @ tail_b_w
                        d_tail0 = (tail_b_w - tail_a_w).length
                        if d_tail0 > 1e-4 and (la_tail.length > 1e-4 or lb_tail.length > 1e-4):
                            rec["tailAnchorA"] = _vec3_list(la_tail)
                            rec["tailAnchorB"] = _vec3_list(lb_tail)
                            rec["tailInitialDistance"] = float(d_tail0)
                            rec["tailMaxDistance"] = float(d_tail0 * mult)
                            rec["tailMinDistance"] = float(d_tail0 * min_mult)
                distance_limits_out.append(rec)
                ignore_set.add((min(id_a, id_b), max(id_a, id_b)))

            # 8. Collect boneDrivers & auxiliary constraints
            bone_drivers_out = []
            rot_transfers = []
            ik_chains = []
            if armature.pose is not None:
                for bone in ordered_bones:
                    pb = armature.pose.bones.get(bone.name)
                    if pb is None:
                        continue
                    b_idx = bone_name_to_idx[bone.name]
                    sim_loc = pb.constraints.get(f"{PREFIX}SIMULATION_LOCATION")
                    sim_rot = pb.constraints.get(f"{PREFIX}SIMULATION_ROTATION")
                    sim_lim = pb.constraints.get(SIMULATION_LIMIT_ROTATION_NAME)
                    damped_con = None
                    damped_bid = -1
                    for c in pb.constraints:
                        if c.type == "DAMPED_TRACK" and c.name.startswith(DAMPED_FOLLOW_PREFIX):
                            cand_bid = _resolve_damped_follow_body_id(getattr(c, "target", None), body_obj_to_id)
                            if cand_bid >= 0:
                                damped_con = c
                                damped_bid = cand_bid
                                break

                    clamp_dict = {"enabled": False, "maxSwingRad": 0.0, "maxTwistRad": 0.0}
                    if sim_lim is not None and not sim_lim.mute:
                        clamp_dict = {
                            "enabled": True,
                            "maxSwingRad": float(max(abs(sim_lim.min_x), abs(sim_lim.max_x), abs(sim_lim.min_z), abs(sim_lim.max_z))),
                            "maxTwistRad": float(max(abs(sim_lim.min_y), abs(sim_lim.max_y))),
                        }

                    damped_inf = float(damped_con.influence) if damped_con is not None else 0.0

                    if sim_loc is not None or sim_rot is not None:
                        head_src = _resolve_driver_point_source(
                            sim_loc.target if sim_loc else None,
                            getattr(sim_loc, "subtarget", "") if sim_loc else "",
                            getattr(sim_loc, "head_tail", 0.0) if sim_loc else 0.0,
                            armature, bone_name_to_idx, body_obj_to_id, body_world_mats, body_raw_mats,
                        )
                        tail_src = _resolve_driver_point_source(
                            sim_rot.target if sim_rot else None,
                            getattr(sim_rot, "subtarget", "") if sim_rot else "",
                            getattr(sim_rot, "head_tail", 0.0) if sim_rot else 0.0,
                            armature, bone_name_to_idx, body_obj_to_id, body_world_mats, body_raw_mats,
                        )
                        keep_conn = bool(
                            bone.use_connect
                            or (
                                sim_loc is not None
                                and sim_loc.target == armature
                                and bone.parent is not None
                                and sim_loc.subtarget == bone.parent.name
                            )
                        )
                        inf = float(sim_rot.influence if sim_rot is not None else sim_loc.influence)
                        bone_drivers_out.append({
                            "boneIndex": b_idx,
                            "mode": "HEAD_LOC_TAIL_TRACK",
                            "headSource": head_src,
                            "tailSource": tail_src,
                            "keepConnectedToParent": keep_conn,
                            "influence": max(0.0, min(inf, 1.0)),
                            "dampedFollowBodyId": damped_bid,
                            "dampedFollowInfluence": max(0.0, min(damped_inf, 1.0)),
                            "poseAngleClamp": clamp_dict,
                        })
                    elif damped_bid >= 0:
                        bone_drivers_out.append({
                            "boneIndex": b_idx,
                            "mode": "DAMPED_TRACK_ONLY",
                            "headSource": {"kind": "NONE", "bodyId": -1, "boneIndex": -1, "headTail": 0.0, "localOffset": [0.0, 0.0, 0.0]},
                            "tailSource": {"kind": "BODY_LOCAL_POINT", "bodyId": damped_bid, "boneIndex": -1, "headTail": 0.0, "localOffset": [0.0, 0.0, 0.0]},
                            "keepConnectedToParent": bool(bone.use_connect),
                            "influence": max(0.0, min(damped_inf, 1.0)),
                            "dampedFollowBodyId": damped_bid,
                            "dampedFollowInfluence": max(0.0, min(damped_inf, 1.0)),
                            "poseAngleClamp": clamp_dict,
                        })
                    elif include_vanilla:
                        for con in pb.constraints:
                            tgt = getattr(con, "target", None)
                            if tgt not in body_obj_to_id or con.mute:
                                continue
                            bid = body_obj_to_id[tgt]
                            if con.type == "COPY_TRANSFORMS":
                                mode = "FULL_TRANSFORM"
                            elif con.type == "COPY_ROTATION":
                                mode = "ROTATION_ONLY"
                            elif con.type in {"DAMPED_TRACK", "TRACK_TO"}:
                                mode = "DAMPED_TRACK_ONLY"
                            else:
                                continue
                            bone_drivers_out.append({
                                "boneIndex": b_idx,
                                "mode": mode,
                                "headSource": {"kind": "BODY_LOCAL_POINT", "bodyId": bid, "boneIndex": -1, "headTail": 0.0, "localOffset": [0.0, 0.0, 0.0]},
                                "tailSource": {"kind": "BODY_LOCAL_POINT", "bodyId": bid, "boneIndex": -1, "headTail": 0.0, "localOffset": [0.0, 0.0, 0.0]},
                                "keepConnectedToParent": bool(bone.use_connect),
                                "influence": max(0.0, min(float(con.influence), 1.0)),
                                "dampedFollowBodyId": bid if mode == "DAMPED_TRACK_ONLY" else -1,
                                "dampedFollowInfluence": float(con.influence) if mode == "DAMPED_TRACK_ONLY" else 0.0,
                                "poseAngleClamp": clamp_dict,
                            })
                            break

                    for con in pb.constraints:
                        if con.type == "COPY_ROTATION" and con.name.startswith(ROTATION_TRANSFER_PREFIX):
                            t_idx = bone_name_to_idx.get(con.subtarget, -1) if con.target == armature else -1
                            if t_idx >= 0:
                                rot_transfers.append({
                                    "ownerBoneIndex": b_idx,
                                    "targetBoneIndex": t_idx,
                                    "influence": float(con.influence),
                                    "useAxes": [bool(con.use_x), bool(con.use_y), bool(con.use_z)],
                                    "invertAxes": [bool(con.invert_x), bool(con.invert_y), bool(con.invert_z)],
                                })
                        elif con.type == "IK" and not con.mute:
                            ik_chains.append({
                                "solverBoneIndex": b_idx,
                                "chainLength": int(con.chain_count),
                                "targetName": con.target.name if con.target is not None else "",
                            })

            # 9. Assemble raw Blender-space payload (alreadyConvertedToUnity = False)
            fps = float(scene.render.fps) / max(float(scene.render.fps_base), 1e-6)
            substeps = int(getattr(rbw, "substeps_per_frame", 0) or 0) if rbw is not None else 0
            iters = int(getattr(rbw, "solver_iterations", 0) or 0) if rbw is not None else 0
            if substeps <= 0 and settings is not None:
                substeps = int(getattr(settings, "bake_substeps_per_frame", 20))
            if iters <= 0 and settings is not None:
                iters = int(getattr(settings, "bake_solver_iterations", 20))

            solver_backend = str(getattr(settings, "solver_backend", "BULLET_CPU")) if settings is not None else "BULLET_CPU"
            if solver_backend not in {"BULLET_CPU", "XPBD_GPU"}:
                solver_backend = "BULLET_CPU"
            use_direct_xpbd = solver_backend == "XPBD_GPU"
            xpbd_lin = float(getattr(settings, "gpu_lin_stiff_scale", 1.0)) if settings is not None else 1.0
            xpbd_ang = float(getattr(settings, "gpu_ang_stiff_scale", 0.005)) if settings is not None else 0.005
            xpbd_dmp = float(getattr(settings, "gpu_damping_scale", 1.0)) if settings is not None else 1.0
            xpbd_inf = float(getattr(settings, "gpu_inertia_inflation", 0.25)) if settings is not None else 0.25
            if use_direct_xpbd and settings is not None:
                preset_key = str(getattr(settings, "gpu_quality_preset", "BALANCED"))
                preset_subs = {"PERFORMANCE": 6, "BALANCED": 10, "ACCURACY": 16}
                substeps = int(preset_subs.get(preset_key, getattr(settings, "gpu_substeps", 10)))

            model_fmt_schema = "GLTF" if model_format in {"GLB", "GLTF"} else ("FBX" if model_format == "FBX" else "NONE")
            payload = {
                "schemaVersion": RBSB_SCHEMA_VERSION,
                "exporter": {
                    "plugin": "rigid_body_simulation",
                    "pluginVersion": RBSB_PLUGIN_VERSION,
                    "blenderVersion": bpy.app.version_string,
                    "sourceAddon": "rigid_body_simulation",
                    "sourceAddonVersion": RBSB_PLUGIN_VERSION,
                    "exportedAtUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                },
                "space": {
                    "sourceAxis": "BLENDER_RH_Z_UP",
                    "targetConvention": convention,
                    "unitScale": float(scene.unit_settings.scale_length or 1.0),
                    "alreadyConvertedToUnity": False,
                },
                "linkedModel": {
                    "relativePath": linked_model_rel,
                    "format": model_fmt_schema,
                    "armatureName": armature.name,
                    "contentHashSha256": linked_model_sha256,
                },
                "worldSettings": {
                    "solverBackend": solver_backend,
                    "gravity": _vec3_list(scene.gravity),
                    "sceneFps": fps,
                    "timeScale": float(getattr(rbw, "time_scale", 1.0)) if rbw is not None else 1.0,
                    "substepsPerFrame": max(substeps, 1),
                    "solverIterations": max(iters, 1),
                    "splitImpulse": bool(getattr(rbw, "use_split_impulse", True)) if rbw is not None else True,
                    "collisionLayerCount": 20,
                    "defaultCollisionMask": _DEFAULT_MASK,
                    "xpbdParams": {
                        "enabled": use_direct_xpbd,
                        "linStiffnessScale": xpbd_lin,
                        "angStiffnessScale": xpbd_ang,
                        "dampingScale": xpbd_dmp,
                        "inertiaInflation": xpbd_inf,
                    },
                },
                "skeleton": {
                    "armatureWorldMatrix": _mat4_row_major(arm_world),
                    "bones": bones_out,
                },
                "chains": chains_out,
                "bodies": bodies_out,
                "colliders": colliders_out,
                "joints": joints_out,
                "boneDrivers": bone_drivers_out,
                "collisionIgnorePairs": [{"a": a, "b": b} for a, b in sorted(ignore_set)],
                "auxiliaryConstraints": {
                    "rotationTransfers": rot_transfers,
                    "ikChains": ik_chains,
                    "distanceLimits": distance_limits_out,
                },
                "binaryPayload": {
                    "enabled": False,
                    "relativePath": "",
                    "byteLength": 0,
                    "sha256": "",
                },
            }

        issues = validate_rig_payload(payload, extra_issues) if validate else extra_issues
        return payload, issues

    def _collect_exportable_rig_objects(context, armature):
        """Return ``armature`` plus skinned/parented non-proxy meshes."""
        objs = [armature]
        for obj in context.view_layer.objects:
            if obj == armature or _is_rbs_proxy_object(obj):
                continue
            if obj.type != "MESH":
                continue
            linked = obj.parent == armature or any(
                mod.type == "ARMATURE" and mod.object == armature for mod in obj.modifiers
            )
            if linked:
                objs.append(obj)
        return objs

    def export_linked_model(
        context,
        armature,
        out_path,
        model_format="GLB",
        export_animations=True,
        material_mode="TEXTURE_OR_BAKE",
        texture_dir="",
        bake_resolution=2048,
        bake_margin=8,
        bake_type="AUTO",
        embed_textures=False,
        material_report_out=None,
    ):
        """Export ``armature`` and its meshes as GLB or FBX, excluding RBS proxies.

        When ``material_mode != 'KEEP_ORIGINAL'``, temporarily replaces mesh shaders
        with clean white-tinted ``Image Texture -> Principled BSDF`` materials
        (preferring existing textures and optionally auto-baking procedural shaders
        via Cycles) and restores the original ``.blend`` materials immediately after.
        """
        from .unity_materials import MaterialExportContext

        out_dir = os.path.dirname(os.path.abspath(out_path))
        os.makedirs(out_dir, exist_ok=True)
        with _SceneExportSnapshot(context, armature) as snap:
            snap.mute_simulation_constraints(True)
            snap.disable_rigidbody_world()
            context.view_layer.update()
            try:
                if context.view_layer.objects.active is not None and context.view_layer.objects.active.mode != "OBJECT":
                    bpy.ops.object.mode_set(mode="OBJECT")
            except (RuntimeError, TypeError):
                pass
            export_objs = _collect_exportable_rig_objects(context, armature)
            mesh_objs = [o for o in export_objs if o.type == "MESH"]

            with MaterialExportContext(
                context,
                mesh_objs,
                out_dir=out_dir,
                material_mode=material_mode,
                texture_dir=texture_dir,
                bake_resolution=bake_resolution,
                bake_margin=bake_margin,
                bake_type=bake_type,
            ) as mat_ctx:
                for obj in list(context.selected_objects):
                    obj.select_set(False)
                for obj in export_objs:
                    obj.select_set(True)
                context.view_layer.objects.active = armature
                context.view_layer.update()

                fmt = str(model_format).upper()
                if fmt in {"GLB", "GLTF"}:
                    op = bpy.ops.export_scene.gltf
                    rna_props = {p.identifier for p in op.get_rna_type().properties}
                    desired = {
                        "filepath": os.fspath(out_path),
                        "export_format": "GLB",
                        "use_selection": True,
                        "export_yup": True,
                        "export_apply": False,
                        "export_def_bones": False,
                        "export_skins": True,
                        "export_materials": "EXPORT",
                        "export_animations": bool(export_animations),
                    }
                elif fmt == "FBX":
                    op = bpy.ops.export_scene.fbx
                    rna_props = {p.identifier for p in op.get_rna_type().properties}
                    desired = {
                        "filepath": os.fspath(out_path),
                        "use_selection": True,
                        "use_mesh_modifiers": True,
                        "add_leaf_bones": False,
                        "bake_anim": bool(export_animations),
                        "bake_anim_use_all_bones": bool(export_animations),
                        "bake_anim_use_nla_strips": False,
                        "bake_anim_use_all_actions": False,
                        "bake_anim_simplify_factor": 1.0,
                        "apply_scale_options": "FBX_SCALE_ALL",
                        "object_types": {"ARMATURE", "MESH"},
                        "path_mode": "COPY" if embed_textures else "RELATIVE",
                        "embed_textures": bool(embed_textures),
                    }
                else:
                    raise ValueError(f"Unsupported model format: {model_format!r}")

                kwargs = {k: v for k, v in desired.items() if k in rna_props}
                op(**kwargs)

                if isinstance(material_report_out, dict):
                    material_report_out["materials"] = list(mat_ctx.manifest)
                    material_report_out["issues"] = list(mat_ctx.issues)

        return _file_sha256(out_path)

    def export_unity_bridge(
        context,
        armature,
        out_dir,
        base_name="",
        export_model=True,
        model_format="GLB",
        convention="GLTF_FRONT_MINUS_Y",
        include_vanilla=False,
        export_animations=True,
        pose_source="INITIAL",
        binary_threshold=2000,
        material_mode="TEXTURE_OR_BAKE",
        texture_dir="",
        bake_resolution=2048,
        bake_margin=8,
        bake_type="AUTO",
        embed_textures=False,
    ):
        """Export ``<name>.rbsb`` (UTF-8 JSON), optional ``.rbsb.bin``, and model."""
        resolved_dir = bpy.path.abspath(out_dir) if out_dir else ""
        if not resolved_dir:
            blend_dir = os.path.dirname(bpy.data.filepath) if bpy.data.filepath else tempfile.gettempdir()
            resolved_dir = os.path.join(blend_dir, "RbsUnityExport")
        os.makedirs(resolved_dir, exist_ok=True)

        clean_name = (base_name or armature.name or "rig").strip()
        for ch in '<>:"/\\|?*':
            clean_name = clean_name.replace(ch, "_")
        if not clean_name:
            clean_name = "rig"

        fmt = str(model_format or "GLB").upper()
        do_model = bool(export_model) and fmt in {"GLB", "GLTF", "FBX"}
        model_path = ""
        model_rel = ""
        model_sha = ""
        mat_report = {}
        if do_model:
            ext = ".glb" if fmt in {"GLB", "GLTF"} else ".fbx"
            model_rel = clean_name + ext
            model_path = os.path.join(resolved_dir, model_rel)
            model_sha = export_linked_model(
                context,
                armature,
                model_path,
                model_format=fmt,
                export_animations=export_animations,
                material_mode=material_mode,
                texture_dir=texture_dir,
                bake_resolution=bake_resolution,
                bake_margin=bake_margin,
                bake_type=bake_type,
                embed_textures=embed_textures,
                material_report_out=mat_report,
            )

        payload, issues = collect_armature_rbsb(
            context,
            armature,
            include_vanilla=include_vanilla,
            pose_source=pose_source,
            convention=convention,
            linked_model_rel=model_rel,
            model_format=fmt if do_model else "NONE",
            linked_model_sha256=model_sha,
        )
        if mat_report.get("materials"):
            payload["materials"] = mat_report["materials"]
        if mat_report.get("issues"):
            issues.extend(mat_report["issues"])

        record_total = len(payload["bodies"]) + len(payload["colliders"]) + len(payload["joints"])
        binary_path = ""
        if int(binary_threshold) > 0 and record_total >= int(binary_threshold):
            blob = pack_rbsb_binary(payload)
            bin_rel = clean_name + ".rbsb.bin"
            binary_path = os.path.join(resolved_dir, bin_rel)
            atomic_write_bytes(binary_path, blob)
            payload["binaryPayload"] = {
                "enabled": True,
                "relativePath": bin_rel,
                "byteLength": len(blob),
                "sha256": hashlib.sha256(blob).hexdigest(),
            }

        rbsb_path = os.path.join(resolved_dir, clean_name + ".rbsb")
        atomic_write_json(rbsb_path, payload)

        return {
            "rbsbPath": rbsb_path,
            "binaryPath": binary_path,
            "modelPath": model_path,
            "materials": mat_report.get("materials", []),
            "issues": issues,
            "counts": {
                "bones": len(payload["skeleton"]["bones"]),
                "chains": len(payload["chains"]),
                "bodies": len(payload["bodies"]),
                "colliders": len(payload["colliders"]),
                "joints": len(payload["joints"]),
                "boneDrivers": len(payload["boneDrivers"]),
                "materials": len(mat_report.get("materials", [])),
            },
        }

    def _store_report_on_settings(settings, issues, extra_prefix=""):
        errors = sum(1 for i in issues if i.get("level") == "ERROR")
        warnings = sum(1 for i in issues if i.get("level") == "WARNING")
        settings.unity_last_report_errors = errors
        settings.unity_last_report_warnings = warnings
        base = f"E:{errors} W:{warnings}"
        settings.unity_last_report_summary = f"{extra_prefix} ({base})" if extra_prefix else base
        return errors, warnings

    class AYARBS_OT_validate_unity_bridge(bpy.types.Operator):
        bl_idname = "rbs.validate_unity_bridge"
        bl_label = "Validate Unity Bridge"
        bl_description = "Run preflight checks on the target armature and rigid-body bindings before exporting to Unity"

        def execute(self, context):
            arm = resolve_target_armature(context)
            if arm is None:
                self.report({"ERROR"}, _ui_text(context, "请先选中骨架或其关联刚体/网格。", "Select an armature or linked object first."))
                return {"CANCELLED"}
            settings = context.scene.rbs_settings
            payload, issues = collect_armature_rbsb(
                context,
                arm,
                include_vanilla=bool(settings.unity_include_vanilla),
                pose_source=str(settings.unity_pose_source),
                convention=str(settings.unity_convention),
            )
            errors, warnings = _store_report_on_settings(
                settings,
                issues,
                f"{len(payload['bodies'])}B/{len(payload['colliders'])}C/{len(payload['joints'])}J",
            )
            level = "ERROR" if errors else ("WARNING" if warnings else "INFO")
            self.report({level}, f"Unity Bridge Preflight: {settings.unity_last_report_summary}")
            return {"FINISHED"}

    class AYARBS_OT_export_unity_bridge(bpy.types.Operator):
        bl_idname = "rbs.export_unity_bridge"
        bl_label = "Export Unity Bridge"
        bl_description = "Export linked model (.glb/.fbx) and .rbsb GPU physics sidecar for Unity"

        export_model: bpy.props.BoolProperty(default=True, options={"SKIP_SAVE"})

        def execute(self, context):
            arm = resolve_target_armature(context)
            if arm is None:
                self.report({"ERROR"}, _ui_text(context, "请先选中骨架或其关联刚体/网格。", "Select an armature or linked object first."))
                return {"CANCELLED"}
            settings = context.scene.rbs_settings
            base_name = settings.unity_base_name.strip() or arm.name
            result = export_unity_bridge(
                context,
                arm,
                out_dir=settings.unity_export_dir,
                base_name=base_name,
                export_model=bool(self.export_model),
                model_format=str(settings.unity_model_format),
                convention=str(settings.unity_convention),
                include_vanilla=bool(settings.unity_include_vanilla),
                export_animations=bool(settings.unity_export_animations),
                pose_source=str(settings.unity_pose_source),
                binary_threshold=int(settings.unity_binary_threshold),
                material_mode=str(getattr(settings, "unity_material_mode", "TEXTURE_OR_BAKE")),
                texture_dir=str(getattr(settings, "unity_texture_dir", "")),
                bake_resolution=int(getattr(settings, "unity_bake_resolution", "2048")),
                bake_margin=int(getattr(settings, "unity_bake_margin", 8)),
                bake_type=str(getattr(settings, "unity_bake_type", "AUTO")),
                embed_textures=bool(getattr(settings, "unity_embed_textures", False)),
            )
            c = result["counts"]
            mat_tag = f"/{c['materials']}M" if c.get("materials", 0) > 0 else ""
            errors, warnings = _store_report_on_settings(
                settings,
                result["issues"],
                f"{c['bodies']}B/{c['colliders']}C/{c['joints']}J{mat_tag}",
            )
            settings.unity_last_export_path = result["rbsbPath"]
            level = "WARNING" if (errors or warnings) else "INFO"
            self.report({level}, f"Exported {result['rbsbPath']} ({settings.unity_last_report_summary})")
            return {"FINISHED"}

    class AYARBS_OT_export_unity_physics_only(bpy.types.Operator):
        bl_idname = "rbs.export_unity_physics_only"
        bl_label = "Export .rbsb Only"
        bl_description = "Fast re-export of the .rbsb physics sidecar without re-exporting mesh/model"

        def execute(self, context):
            return bpy.ops.rbs.export_unity_bridge(export_model=False)

    class AYARBS_OT_convert_unity_materials(bpy.types.Operator):
        bl_idname = "rbs.convert_unity_materials"
        bl_label = "Bake / Convert to Unity Texture Materials"
        bl_description = (
            "Replace meshes' Blender shaders in-scene with clean white-tinted "
            "Image Texture -> Principled BSDF materials (supports existing textures "
            "and Cycles auto-baking; undoable with Ctrl+Z)"
        )
        bl_options = {"REGISTER", "UNDO"}

        def execute(self, context):
            from .unity_materials import convert_rig_materials_in_scene

            arm = resolve_target_armature(context)
            if arm is None:
                self.report({"ERROR"}, _ui_text(context, "请先选中骨架或其关联网格。", "Select an armature or linked mesh first."))
                return {"CANCELLED"}
            settings = context.scene.rbs_settings
            out_dir = bpy.path.abspath(settings.unity_export_dir) if settings.unity_export_dir else ""
            if not out_dir:
                blend_dir = os.path.dirname(bpy.data.filepath) if bpy.data.filepath else tempfile.gettempdir()
                out_dir = os.path.join(blend_dir, "RbsUnityExport")
            mesh_objs = [o for o in _collect_exportable_rig_objects(context, arm) if o.type == "MESH"]
            if not mesh_objs:
                self.report({"WARNING"}, _ui_text(context, "未找到关联网格。", "No linked meshes found."))
                return {"CANCELLED"}
            with _SceneExportSnapshot(context, arm) as snap:
                snap.mute_simulation_constraints(True)
                snap.disable_rigidbody_world()
                manifest, issues = convert_rig_materials_in_scene(
                    context,
                    mesh_objs,
                    out_dir=out_dir,
                    material_mode=str(getattr(settings, "unity_material_mode", "TEXTURE_OR_BAKE")),
                    texture_dir=str(getattr(settings, "unity_texture_dir", "")),
                    bake_resolution=int(getattr(settings, "unity_bake_resolution", "2048")),
                    bake_margin=int(getattr(settings, "unity_bake_margin", 8)),
                    bake_type=str(getattr(settings, "unity_bake_type", "AUTO")),
                )
            baked_n = sum(1 for m in manifest if m.get("source") == "BAKED")
            tex_n = sum(1 for m in manifest if m.get("baseColorTexture"))
            level = "WARNING" if issues else "INFO"
            self.report(
                {level},
                _ui_text(
                    context,
                    f"已转换 {len(manifest)} 个 Unity 贴图材质（含贴图 {tex_n}，新烘焙 {baked_n}），可 Ctrl+Z 撤销。",
                    f"Converted {len(manifest)} Unity materials ({tex_n} textured, {baked_n} baked). Ctrl+Z to undo.",
                ),
            )
            return {"FINISHED"}
