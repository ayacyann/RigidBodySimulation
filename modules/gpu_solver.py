"""Native GPU XPBD real-time rigid-body solver for Rigid Body Simulation v1.3.1.

Uses Blender's built-in ``gpu.compute.dispatch`` + ``GPUShaderCreateInfo`` +
2D ``GPUTexture`` (RGBA32F data and an optional R32UI contact grid, up to
5 images per kernel). No Python access to GPUStorageBuf is required.

Runs the exact same XPBD equations, Swing-Twist conic limits, Bullet-to-XPBD
compliance conversion, and joint relative velocity damping as Unity's
``RbsXpbdSolver.compute`` so Blender preview and Unity runtime match 1:1.

Automatically falls back to an identical vectorized NumPy XPBD engine when no
GPU compute context is available in the current Blender session.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

TEX_W = 1024
TEX_MASK = TEX_W - 1
TEX_SHIFT = 10

SHAPE_BOX = 0
SHAPE_CAPSULE = 1
SHAPE_SPHERE = 2

# A second dispatch and image clear cost more than a short contiguous scan.
_GPU_GRID_MIN_BODIES = 160
_CPU_GRID_MIN_BODIES = 32

JOINT_LIN_LIMIT = 1
JOINT_ANG_LIMIT = 2
JOINT_LIN_SPRING = 4
JOINT_ANG_SPRING = 8
JOINT_IS_ROOT = 16
JOINT_DIST_LIMIT = 32

GPU_QUALITY_PRESETS = {
    "PERFORMANCE": {
        "substeps": 6,
        "constraint_iters": 1,
        "joint_damping": False,
        "gyroscopic": False,
        "box_manifold": False,
    },
    "BALANCED": {
        "substeps": 10,
        "constraint_iters": 1,
        "joint_damping": True,
        "gyroscopic": True,
        "box_manifold": True,
    },
    "ACCURACY": {
        "substeps": 16,
        "constraint_iters": 2,
        "joint_damping": True,
        "gyroscopic": True,
        "box_manifold": True,
    },
}


# ---------------------------------------------------------------------------
# Pure-Python / NumPy helpers (no bpy required)
# ---------------------------------------------------------------------------

def color_joints_dsatur(edges):
    """DSatur greedy edge coloring ignoring shared kinematic anchors.

    ``edges`` is a sequence of ``(bodyA, bodyB, chainIdx, isAKin, isBKin)``.
    Returns ``(colors, sorted_indices, batches)`` where ``batches`` is a list
    of ``(color_idx, offset, count)`` tuples.
    """
    n = len(edges)
    if n == 0:
        return [], [], []

    incidence = {}
    for idx, (a, b, _chain, kin_a, kin_b) in enumerate(edges):
        if not kin_a:
            incidence.setdefault(a, []).append(idx)
        if not kin_b and b != a:
            incidence.setdefault(b, []).append(idx)

    neighbors = [[] for _ in range(n)]
    for lst in incidence.values():
        m = len(lst)
        for i in range(m):
            ea = lst[i]
            for j in range(i + 1, m):
                eb = lst[j]
                neighbors[ea].append(eb)
                neighbors[eb].append(ea)

    colors = [-1] * n
    used = [set() for _ in range(n)]
    done = [False] * n
    for _ in range(n):
        best = -1
        best_sat = -1
        best_deg = -1
        for i in range(n):
            if done[i]:
                continue
            sat = len(used[i])
            deg = len(neighbors[i])
            if sat > best_sat or (sat == best_sat and deg > best_deg):
                best = i
                best_sat = sat
                best_deg = deg
        chosen = 0
        forb = used[best]
        while chosen in forb:
            chosen += 1
        colors[best] = chosen
        done[best] = True
        for nb in neighbors[best]:
            if not done[nb]:
                used[nb].add(chosen)

    order = sorted(range(n), key=lambda i: (colors[i], edges[i][2], i))
    batches = []
    start = 0
    while start < n:
        c = colors[order[start]]
        end = start + 1
        while end < n and colors[order[end]] == c:
            end += 1
        batches.append((c, start, end - start))
        start = end
    return colors, order, batches


def compute_box_inv_inertia(mass, hx, hy, hz, inflation=0.25):
    if mass <= 0.0:
        return (0.0, 0.0, 0.0)
    ax, ay, az = max(hx, 1e-4), max(hy, 1e-4), max(hz, 1e-4)
    ix = (mass / 3.0) * (ay * ay + az * az)
    iy = (mass / 3.0) * (ax * ax + az * az)
    iz = (mass / 3.0) * (ax * ax + ay * ay)
    floor = max(max(ix, iy, iz) * max(0.0, min(inflation, 1.0)), 1e-9)
    return (1.0 / max(ix, floor), 1.0 / max(iy, floor), 1.0 / max(iz, floor))


def compute_sphere_inv_inertia(mass, radius):
    if mass <= 0.0:
        return (0.0, 0.0, 0.0)
    r = max(radius, 1e-4)
    inv = 1.0 / max(0.4 * mass * r * r, 1e-9)
    return (inv, inv, inv)


def compute_capsule_inv_inertia_y(mass, radius, cyl_h, inflation=0.25):
    if mass <= 0.0:
        return (0.0, 0.0, 0.0)
    r = max(radius, 1e-4)
    h = max(cyl_h, 0.0)
    vc = math.pi * r * r * h
    vs = (4.0 / 3.0) * math.pi * r * r * r
    tv = max(vc + vs, 1e-12)
    mc = mass * (vc / tv)
    ms = mass * (vs / tv)
    iy = mc * 0.5 * r * r + ms * 0.4 * r * r
    off = 0.5 * h + 0.375 * r
    ix = mc * (h * h / 12.0 + r * r / 4.0) + ms * (0.4 * r * r - 0.140625 * r * r + off * off)
    floor = max(max(ix, iy) * max(0.0, min(inflation, 1.0)), 1e-9)
    return (1.0 / max(ix, floor), 1.0 / max(iy, floor), 1.0 / max(ix, floor))


def bullet_stiffness_to_compliance(k, scale=1.0):
    if k < 0.0 or math.isinf(k):
        return 0.0
    s = k * max(scale, 0.0)
    return 1e6 if s <= 1e-8 else (1.0 / s)


def bullet_damping_to_ratio(d, k, eff_mass, scale=1.0):
    if d <= 0.0:
        return 0.0
    crit = 2.0 * math.sqrt(max(k, 1e-6) * max(eff_mass, 1e-5))
    return max(0.0, min(1.0, (d / crit) * max(scale, 0.0)))


def _tex_height(count, stride_vec4):
    total = max(int(count) * int(stride_vec4), 1)
    return (total + TEX_W - 1) // TEX_W


def _pad_to_tex(arr_vec4, count, stride_vec4):
    h = _tex_height(count, stride_vec4)
    flat = np.zeros((h * TEX_W, 4), dtype=np.float32)
    n = min(arr_vec4.shape[0], flat.shape[0])
    if n > 0:
        flat[:n] = arr_vec4[:n]
    return flat.reshape((h, TEX_W, 4)), h


def _wxyz_to_xyzw(q):
    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float32)


def _q_norm(q):
    n = float(np.linalg.norm(q))
    return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32) if n < 1e-12 else (q / n).astype(np.float32)


def _q_conj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float32)


def _q_mul(a, b):
    return np.array([
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ], dtype=np.float32)


def _q_rot(q, v):
    t = 2.0 * np.cross(q[:3], v)
    return v + q[3] * t + np.cross(q[:3], t)


def _q_inv_rot(q, v):
    return _q_rot(_q_conj(q), v)


def _q_nlerp(a, b, t):
    if float(np.dot(a, b)) < 0.0:
        b = -b
    return _q_norm(a * (1.0 - t) + b * t)


def _q_apply_ang(q, dtheta):
    l = float(np.linalg.norm(dtheta))
    if l > 0.5:
        dtheta = dtheta * (0.5 / l)
    dq = 0.5 * _q_mul(np.array([dtheta[0], dtheta[1], dtheta[2], 0.0], dtype=np.float32), q)
    return _q_norm(q + dq)


def _extract_pose_out(body_state_vec4, body_count):
    nb = max(int(body_count), 1)
    src = body_state_vec4.reshape((nb, 6, 4))
    out = np.zeros((nb, 2, 4), dtype=np.float32)
    out[:, 0] = src[:, 0]
    out[:, 1] = src[:, 1]
    return out.reshape((-1, 4))


def _apply_inv_i(q, inv_i, v):
    return _q_rot(q, inv_i * _q_inv_rot(q, v))


def _swing_twist_y(q_rel):
    if q_rel[3] < 0.0:
        q_rel = -q_rel
    tl2 = float(q_rel[1] * q_rel[1] + q_rel[3] * q_rel[3])
    if tl2 > 1e-12:
        inv_l = 1.0 / math.sqrt(tl2)
        qt = np.array([0.0, q_rel[1] * inv_l, 0.0, q_rel[3] * inv_l], dtype=np.float32)
    else:
        qt = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    qs = _q_norm(_q_mul(q_rel, _q_conj(qt)))
    if qs[3] < 0.0:
        qs = -qs
    return qs, qt


def _collide_sphere_sphere(pa, ra, pb, rb):
    d = pa - pb
    d2 = float(np.dot(d, d))
    rs = ra + rb
    if d2 >= rs * rs:
        return False, None, 0.0, None
    dist = math.sqrt(max(d2, 0.0))
    n = (d / dist) if dist > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return True, n.astype(np.float32), rs - dist, (pa - n * ra).astype(np.float32)


def _collide_sphere_capsule(pa, ra, pb, qb, rb, half_h):
    ax = _q_rot(qb, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    t = max(-half_h, min(half_h, float(np.dot(pa - pb, ax))))
    return _collide_sphere_sphere(pa, ra, pb + ax * t, rb)


def _collide_sphere_box(pa, ra, pb, qb, ext):
    loc = _q_inv_rot(qb, pa - pb)
    cl = np.clip(loc, -ext, ext)
    diff = loc - cl
    d2 = float(np.dot(diff, diff))
    if d2 >= ra * ra:
        return False, None, 0.0, None
    if d2 > 1e-12:
        dist = math.sqrt(d2)
        ln = diff / dist
        depth = ra - dist
    else:
        pen = ext - np.abs(loc)
        axis_i = int(np.argmin(pen))
        ln = np.zeros(3, dtype=np.float32)
        ln[axis_i] = 1.0 if loc[axis_i] >= 0.0 else -1.0
        depth = float(pen[axis_i]) + ra
    n = _q_rot(qb, ln).astype(np.float32)
    return True, n, depth, (pa - n * ra).astype(np.float32)


def _collide_shapes_np(ta, pa, qa, spa, ma, tb, pb, qb, spb, mb):
    if ta == SHAPE_SPHERE:
        ra = float(spa[0]) + ma
        if tb == SHAPE_SPHERE:
            return _collide_sphere_sphere(pa, ra, pb, float(spb[0]) + mb)
        if tb == SHAPE_CAPSULE:
            return _collide_sphere_capsule(pa, ra, pb, qb, float(spb[0]) + mb, float(spb[1]))
        return _collide_sphere_box(pa, ra, pb, qb, spb[:3] + mb)
    # Approximate dynamic capsule/box against collider using representative segment sample points
    if ta == SHAPE_CAPSULE:
        ra = float(spa[0]) + ma
        hh = float(spa[1])
        ax = _q_rot(qa, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    else:
        ext = spa[:3] + ma
        ra = float(min(ext[0], ext[2]))
        hh = max(float(ext[1]) - ra, 0.0)
        ax = _q_rot(qa, np.array([0.0, 1.0, 0.0], dtype=np.float32))

    sum_n = np.zeros(3, dtype=np.float32)
    sum_pt = np.zeros(3, dtype=np.float32)
    sum_w = 0.0
    max_d = 0.0
    for frac in (-1.0, -0.5, 0.0, 0.5, 1.0):
        pt = pa + ax * (hh * frac)
        if tb == SHAPE_SPHERE:
            c = _collide_sphere_sphere(pt, ra, pb, float(spb[0]) + mb)
        elif tb == SHAPE_CAPSULE:
            c = _collide_sphere_capsule(pt, ra, pb, qb, float(spb[0]) + mb, float(spb[1]))
        else:
            c = _collide_sphere_box(pt, ra, pb, qb, spb[:3] + mb)
        if c[0] and c[2] > 0.0:
            w = float(c[2])
            sum_n += c[1] * w
            sum_pt += c[3] * w
            sum_w += w
            if w > max_d:
                max_d = w
    if sum_w <= 1e-12:
        return False, None, 0.0, None
    nl = float(np.linalg.norm(sum_n))
    avg_n = (sum_n / nl).astype(np.float32) if nl > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
    avg_pt = (sum_pt / sum_w).astype(np.float32)
    return True, avg_n, max_d, avg_pt


@dataclass
class XpbdProblemData:
    """Flat float32 SoA arrays shared between Blender GLSL GPU & NumPy backends."""

    body_count: int
    collider_count: int
    joint_count: int
    body_state: np.ndarray        # (body_count * 6, 4) float32
    body_static: np.ndarray       # (body_count * 4, 4) float32
    kin_target: np.ndarray        # (body_count * 4, 4) float32
    colliders: np.ndarray         # (max(collider_count,1) * 6, 4) float32
    joints: np.ndarray            # (max(joint_count,1) * 7, 4) float32
    joint_batches: list = field(default_factory=list)  # [(color, offset, count)]
    gravity: tuple = (0.0, 0.0, -9.81)
    dist_batch_start: int = 0
    body_ignore: np.ndarray = field(default_factory=lambda: np.zeros((1, 4), dtype=np.float32))
    has_body_collisions: bool = False


def _closest_pts_seg_seg_np(p1, q1, p2, q2):
    """Exact symmetric segment-segment closest points (parallel-safe, matches GLSL)."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))
    if a <= 1e-10 and e <= 1e-10:
        return p1.copy(), p2.copy()
    if a <= 1e-10:
        s = 0.0
        t = max(0.0, min(1.0, f / e))
    else:
        c = float(np.dot(d1, r))
        if e <= 1e-10:
            t = 0.0
            s = max(0.0, min(1.0, -c / a))
        else:
            b = float(np.dot(d1, d2))
            denom = a * e - b * b
            if denom <= 1e-5 * a * e:
                s0 = max(0.0, min(1.0, float(np.dot(p2 - p1, d1)) / a))
                s1 = max(0.0, min(1.0, float(np.dot(q2 - p1, d1)) / a))
                s = 0.5 * (s0 + s1)
                t = max(0.0, min(1.0, (b * s + f) / e))
                s = max(0.0, min(1.0, (b * t - c) / a))
            else:
                s = max(0.0, min(1.0, (b * f - c * e) / denom))
                t = (b * s + f) / e
                if t < 0.0:
                    t = 0.0
                    s = max(0.0, min(1.0, -c / a))
                elif t > 1.0:
                    t = 1.0
                    s = max(0.0, min(1.0, (b - c) / a))
    return p1 + d1 * s, p2 + d2 * t


def _unpack_body_ignore_csr(body_ignore, body_count):
    """Unpack flat CSR ``(offset, count, 0, 0)`` vec4 array into Python frozensets."""
    nb = max(int(body_count), 0)
    if body_ignore is None or len(body_ignore) < nb:
        return [frozenset() for _ in range(nb)]
    arr = np.asarray(body_ignore, dtype=np.float32).reshape((-1, 4))
    out = []
    n_tot = arr.shape[0]
    for i in range(nb):
        off = int(arr[i, 0] + 0.5)
        cnt = int(arr[i, 1] + 0.5)
        if cnt <= 0 or off < nb or off >= n_tot:
            out.append(frozenset())
            continue
        end = min(off + cnt, n_tot)
        out.append(frozenset(int(arr[k, 0] + 0.5) for k in range(off, end)))
    return out


def _body_contact_bounds(rows):
    """Effective masks and conservative radii of the solver's axial segments."""
    shape, meta = rows[:, 1], rows[:, 2]
    masks = meta[:, 1].astype(np.uint32) & meta[:, 2].astype(np.uint32) & 0xFFFFF
    box_reach = np.maximum(shape[:, 1], np.minimum(shape[:, 0], shape[:, 2]))
    reach = np.where(meta[:, 0] == SHAPE_BOX, box_reach,
                     np.where(meta[:, 0] == SHAPE_CAPSULE, shape[:, 0] + shape[:, 1], shape[:, 0]))
    return masks, reach + rows[:, 0, 3]


def _contact_grid_scale(masks, bounds):
    # Contacts are closer than half a cell, so the nearest 2 cells per axis
    # always suffice. Pad for float32 rounding at the half-cell boundary.
    radius = float(np.max(bounds, where=masks != 0, initial=0.0))
    return 0.25 / (radius * 1.001) if math.isfinite(radius) and radius > 0 else 0.0


def _grid_candidates_np(positions, rows):
    """Return a deterministic nearby-body iterator per particle, or scan small sets."""
    if len(positions) < _CPU_GRID_MIN_BODIES:
        return None
    masks, bounds = _body_contact_bounds(rows)
    scale = _contact_grid_scale(masks, bounds)
    if not scale:
        return None
    scaled = positions.astype(np.float64) * scale
    cells = {}
    for i, xyz in enumerate(np.floor(scaled).astype(np.int64).tolist()):
        if masks[i]:
            cells.setdefault(tuple(xyz), []).append(i)
    lower = np.floor(scaled - 0.5).astype(np.int64).tolist()

    def candidates(i):
        x, y, z = lower[i]
        return sorted(j for u in (x, x + 1) for v in (y, y + 1) for w in (z, z + 1)
                      for j in cells.get((u, v, w), ()))

    return candidates


# ---------------------------------------------------------------------------
# NumPy CPU XPBD solver for headless sessions without a GPU context
# ---------------------------------------------------------------------------

class NumpyXpbdSolver:
    """Identical XPBD solver in NumPy for fallback & GPU parity testing."""

    backend_name = "NUMPY_CPU"

    def __init__(self, problem: XpbdProblemData):
        self.p = problem
        self.state = problem.body_state.reshape((problem.body_count, 6, 4)).copy()
        self.static = problem.body_static.reshape((problem.body_count, 4, 4)).copy()
        self.kin = problem.kin_target.reshape((problem.body_count, 4, 4)).copy()
        self.cols = problem.colliders.reshape((max(problem.collider_count, 1), 6, 4)).copy()
        self.joints = problem.joints.reshape((max(problem.joint_count, 1), 7, 4)).copy()
        self.batches = list(problem.joint_batches)
        self.dist_batch_start = max(0, min(int(getattr(problem, "dist_batch_start", len(self.batches))), len(self.batches)))
        self.ignore_sets = _unpack_body_ignore_csr(getattr(problem, "body_ignore", None), problem.body_count)
        self.has_body_collisions = bool(getattr(problem, "has_body_collisions", False))
        self.gravity = np.array(problem.gravity, dtype=np.float32)

    def update_kinematics(self, kin_target_vec4, colliders_vec4=None):
        self.kin[:] = kin_target_vec4.reshape((self.p.body_count, 4, 4))
        if colliders_vec4 is not None and self.p.collider_count > 0:
            self.cols[: self.p.collider_count] = colliders_vec4.reshape((self.p.collider_count, 6, 4))

    def reset_state(self, body_state_vec4):
        self.state[:] = body_state_vec4.reshape((self.p.body_count, 6, 4))

    def read_state(self):
        return self.state.reshape((-1, 4)).copy()

    def update_static_and_joints(self, body_static_vec4, joints_vec4, joint_batches, dist_batch_start=None, has_body_collisions=None):
        self.static[:] = body_static_vec4.reshape((self.p.body_count, 4, 4))
        self.joints = joints_vec4.reshape((max(self.p.joint_count, 1), 7, 4)).copy()
        self.batches = list(joint_batches)
        if dist_batch_start is not None:
            self.dist_batch_start = max(0, min(int(dist_batch_start), len(self.batches)))
        else:
            self.dist_batch_start = min(self.dist_batch_start, len(self.batches))
        if has_body_collisions is not None:
            self.has_body_collisions = bool(has_body_collisions)

    def step(
        self,
        frame_dt,
        substeps=10,
        constraint_iters=1,
        stiffness_scale=1.0,
        damping_scale=1.0,
        joint_damping=True,
        gyroscopic=True,
        box_manifold=True,
        ground_enabled=False,
        ground_z=0.0,
        max_lin=25.0,
        max_ang=40.0,
        static_fric_ratio=1.25,
        body_collisions=True,
    ):
        steps = max(int(substeps), 1)
        iters = max(int(constraint_iters), 1)
        dt = max(float(frame_dt), 1e-6) / steps
        inv_dt = 1.0 / dt
        inv_dt_sq = inv_dt * inv_dt
        stiff_s = max(float(stiffness_scale), 1e-4)
        damp_s = max(float(damping_scale), 0.0)
        inv_fdt = 1.0 / max(float(frame_dt), 1e-5)
        n_b = self.p.body_count
        n_c = self.p.collider_count
        n_j = self.p.joint_count

        for s in range(steps):
            alpha = (s + 1) / float(steps)
            acc_n = np.zeros((n_b, 4), dtype=np.float32)
            acc_sv = np.zeros((n_b, 4), dtype=np.float32)
            acc_arm = np.zeros((n_b, 3), dtype=np.float32)

            # Predict & integrate
            for i in range(n_b):
                inv_m = float(self.state[i, 0, 3])
                if inv_m <= 0.0:
                    sp = self.kin[i, 0, :3]
                    sr = self.kin[i, 1]
                    tp = self.kin[i, 2, :3]
                    tr = self.kin[i, 3]
                    self.state[i, 0, :3] = sp * (1.0 - alpha) + tp * alpha
                    self.state[i, 1] = _q_nlerp(sr, tr, alpha)
                    continue
                self.state[i, 2, :3] = self.state[i, 0, :3]
                self.state[i, 3] = self.state[i, 1]
                v = self.state[i, 4, :3] + self.gravity * dt
                w = self.state[i, 5, :3].copy()
                if gyroscopic and float(np.dot(w, w)) > 1e-4:
                    inv_i = self.static[i, 0, :3]
                    i_loc = np.where(inv_i > 1e-8, 1.0 / np.maximum(inv_i, 1e-8), 0.0).astype(np.float32)
                    iw = _q_rot(self.state[i, 1], i_loc * _q_inv_rot(self.state[i, 1], w))
                    gyro = -_apply_inv_i(self.state[i, 1], inv_i, np.cross(w, iw)) * dt
                    gl = float(np.linalg.norm(gyro))
                    mw = 0.25 * float(np.linalg.norm(w))
                    if gl > mw and gl > 1e-6:
                        gyro *= mw / gl
                    w += gyro
                self.state[i, 0, :3] += v * dt
                self.state[i, 1] = _q_apply_ang(self.state[i, 1], w * dt)
                self.state[i, 4, :3] = v
                self.state[i, 5, :3] = w

            lambdas = np.zeros((max(n_j, 1), 4), dtype=np.float32)
            chain_batches = self.batches[: self.dist_batch_start]
            dist_batches = self.batches[self.dist_batch_start :]

            def _solve_joint_batches_np(batch_list, post_contact):
                for _c, off, cnt in batch_list:
                    for j_idx in range(off, off + cnt):
                        j = self.joints[j_idx]
                        ia = int(j[0, 0] + 0.5)
                        ib = int(j[0, 1] + 0.5)
                        flags = int(j[0, 2] + 0.5)
                        ima = float(self.state[ia, 0, 3])
                        imb = float(self.state[ib, 0, 3])
                        if ima <= 0.0 and imb <= 0.0:
                            continue
                        iia = self.static[ia, 0, :3]
                        iib = self.static[ib, 0, :3]
                        pa = self.state[ia, 0, :3].copy()
                        qa = self.state[ia, 1].copy()
                        pb = self.state[ib, 0, :3].copy()
                        qb = self.state[ib, 1].copy()

                        if flags & JOINT_LIN_SPRING:
                            ra = _q_rot(qa, j[1, :3])
                            rb = _q_rot(qb, j[2, :3])
                            d = (pa + ra) - (pb + rb)
                            dist = float(np.linalg.norm(d))
                            if dist > 1e-7:
                                nd = d / dist
                                rxna, rxnb = np.cross(ra, nd), np.cross(rb, nd)
                                wa = (ima + float(np.dot(rxna, _apply_inv_i(qa, iia, rxna)))) if ima > 0 else 0.0
                                wb = (imb + float(np.dot(rxnb, _apply_inv_i(qb, iib, rxnb)))) if imb > 0 else 0.0
                                at = (float(j[1, 3]) / stiff_s) * inv_dt_sq
                                den = wa + wb + at
                                if den > 1e-12:
                                    dl = (-dist - at * float(lambdas[j_idx, 0])) / den
                                    lambdas[j_idx, 0] += dl
                                    imp = nd * dl
                                    if ima > 0:
                                        pa += imp * ima
                                        qa = _q_apply_ang(qa, _apply_inv_i(qa, iia, np.cross(ra, imp)))
                                    if imb > 0:
                                        pb -= imp * imb
                                        qb = _q_apply_ang(qb, -_apply_inv_i(qb, iib, np.cross(rb, imp)))

                        if flags & JOINT_LIN_LIMIT:
                            ra = _q_rot(qa, j[1, :3])
                            rb = _q_rot(qb, j[2, :3])
                            qfa = _q_norm(_q_mul(qa, j[3]))
                            dl_v = _q_inv_rot(qfa, (pa + ra) - (pb + rb))
                            lim = np.maximum(j[5, :3], 0.0)
                            ex = dl_v - np.clip(dl_v, -lim, lim)
                            exl = float(np.linalg.norm(ex))
                            if exl > 1e-7:
                                nd = _q_rot(qfa, ex / exl)
                                rxna, rxnb = np.cross(ra, nd), np.cross(rb, nd)
                                wa = (ima + float(np.dot(rxna, _apply_inv_i(qa, iia, rxna)))) if ima > 0 else 0.0
                                wb = (imb + float(np.dot(rxnb, _apply_inv_i(qb, iib, rxnb)))) if imb > 0 else 0.0
                                den = wa + wb
                                if den > 1e-12:
                                    imp = nd * (-exl / den)
                                    if ima > 0:
                                        pa += imp * ima
                                        qa = _q_apply_ang(qa, _apply_inv_i(qa, iia, np.cross(ra, imp)))
                                    if imb > 0:
                                        pb -= imp * imb
                                        qb = _q_apply_ang(qb, -_apply_inv_i(qb, iib, np.cross(rb, imp)))

                        if flags & JOINT_ANG_SPRING:
                            qfa = _q_norm(_q_mul(qa, j[3]))
                            qfb = _q_norm(_q_mul(qb, j[4]))
                            qrel = _q_mul(_q_conj(qfb), qfa)
                            if qrel[3] < 0.0:
                                qrel = -qrel
                            sh = float(np.linalg.norm(qrel[:3]))
                            if sh > 1e-6:
                                ang = 2.0 * math.atan2(sh, float(qrel[3]))
                                ax = _q_rot(qfb, qrel[:3] / sh)
                                wa = float(np.dot(ax, _apply_inv_i(qa, iia, ax))) if ima > 0 else 0.0
                                wb = float(np.dot(ax, _apply_inv_i(qb, iib, ax))) if imb > 0 else 0.0
                                at = (float(j[2, 3]) / stiff_s) * inv_dt_sq
                                den = wa + wb + at
                                if den > 1e-12:
                                    dl = (-ang - at * float(lambdas[j_idx, 3])) / den
                                    lambdas[j_idx, 3] += dl
                                    imp = ax * dl
                                    if ima > 0:
                                        qa = _q_apply_ang(qa, _apply_inv_i(qa, iia, imp))
                                    if imb > 0:
                                        qb = _q_apply_ang(qb, -_apply_inv_i(qb, iib, imp))

                        if flags & JOINT_ANG_LIMIT:
                            qfa = _q_norm(_q_mul(qa, j[3]))
                            qfb = _q_norm(_q_mul(qb, j[4]))
                            qs, qt = _swing_twist_y(_q_mul(_q_conj(qfa), qfb))
                            tang = 2.0 * math.atan2(float(qt[1]), float(qt[3]))
                            mtw = max(float(j[6, 2]), 0.0)
                            if abs(tang) > mtw:
                                ex = tang - max(-mtw, min(mtw, tang))
                                ax = _q_rot(qfa, np.array([0.0, 1.0, 0.0], dtype=np.float32))
                                wa = float(np.dot(ax, _apply_inv_i(qa, iia, ax))) if ima > 0 else 0.0
                                wb = float(np.dot(ax, _apply_inv_i(qb, iib, ax))) if imb > 0 else 0.0
                                if wa + wb > 1e-12:
                                    imp = ax * (ex / (wa + wb))
                                    if ima > 0:
                                        qa = _q_apply_ang(qa, _apply_inv_i(qa, iia, imp))
                                    if imb > 0:
                                        qb = _q_apply_ang(qb, -_apply_inv_i(qb, iib, imp))

                            qfa = _q_norm(_q_mul(qa, j[3]))
                            qfb = _q_norm(_q_mul(qb, j[4]))
                            qs, qt = _swing_twist_y(_q_mul(_q_conj(qfa), qfb))
                            ss = float(np.linalg.norm(qs[:3]))
                            if ss > 1e-6:
                                sang = 2.0 * math.atan2(ss, float(qs[3]))
                                sax_l = qs[:3] / ss
                                lx, lz = max(float(j[6, 0]), 1e-4), max(float(j[6, 1]), 1e-4)
                                ei = math.hypot(float(sax_l[0]) / lx, float(sax_l[2]) / lz)
                                msw = (1.0 / ei) if ei > 1e-6 else min(lx, lz)
                                if sang > msw:
                                    ax = _q_rot(qfa, sax_l)
                                    wa = float(np.dot(ax, _apply_inv_i(qa, iia, ax))) if ima > 0 else 0.0
                                    wb = float(np.dot(ax, _apply_inv_i(qb, iib, ax))) if imb > 0 else 0.0
                                    if wa + wb > 1e-12:
                                        imp = ax * ((sang - msw) / (wa + wb))
                                        if ima > 0:
                                            qa = _q_apply_ang(qa, _apply_inv_i(qa, iia, imp))
                                        if imb > 0:
                                            qb = _q_apply_ang(qb, -_apply_inv_i(qb, iib, imp))

                        if flags & JOINT_DIST_LIMIT:
                            s_a = 1.0
                            s_b = 1.0
                            if post_contact:
                                ca = float(acc_n[ia, 3])
                                cb = float(acc_n[ib, 3])
                                if ca > 1e-6 and cb <= 1e-6:
                                    s_a = 0.15
                                elif cb > 1e-6 and ca <= 1e-6:
                                    s_b = 0.15
                            eff_ima = ima * s_a
                            eff_imb = imb * s_b
                            eff_iia = iia * s_a
                            eff_iib = iib * s_b
                            ra = _q_rot(qa, j[1, :3])
                            rb = _q_rot(qb, j[2, :3])
                            d = (pa + ra) - (pb + rb)
                            dist = float(np.linalg.norm(d))
                            max_dist = max(float(j[5, 0]), 0.0)
                            min_dist = min(max(float(j[6, 0]), 0.0), max_dist)
                            if dist > max_dist and dist > 1e-7:
                                excess = dist - max_dist
                                nd = d / dist
                                rxna, rxnb = np.cross(ra, nd), np.cross(rb, nd)
                                wa = (eff_ima + float(np.dot(rxna, _apply_inv_i(qa, eff_iia, rxna)))) if ima > 0 else 0.0
                                wb = (eff_imb + float(np.dot(rxnb, _apply_inv_i(qb, eff_iib, rxnb)))) if imb > 0 else 0.0
                                at = (max(float(j[1, 3]), 0.0) / stiff_s) * inv_dt_sq
                                den = wa + wb + at
                                if den > 1e-12:
                                    dl = (-excess - at * float(lambdas[j_idx, 1])) / den
                                    new_lam = min(float(lambdas[j_idx, 1]) + dl, 0.0)
                                    dl = new_lam - float(lambdas[j_idx, 1])
                                    lambdas[j_idx, 1] = new_lam
                                    imp = nd * dl
                                    if ima > 0:
                                        pa += imp * eff_ima
                                        qa = _q_apply_ang(qa, _apply_inv_i(qa, eff_iia, np.cross(ra, imp)))
                                    if imb > 0:
                                        pb -= imp * eff_imb
                                        qb = _q_apply_ang(qb, -_apply_inv_i(qb, eff_iib, np.cross(rb, imp)))
                            elif min_dist > 1e-6 and dist < min_dist:
                                deficit = min_dist - dist
                                nd = (d / dist) if dist > 1e-7 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
                                rxna, rxnb = np.cross(ra, nd), np.cross(rb, nd)
                                wa = (eff_ima + float(np.dot(rxna, _apply_inv_i(qa, eff_iia, rxna)))) if ima > 0 else 0.0
                                wb = (eff_imb + float(np.dot(rxnb, _apply_inv_i(qb, eff_iib, rxnb)))) if imb > 0 else 0.0
                                at = (max(float(j[1, 3]), 0.0) / stiff_s) * inv_dt_sq
                                den = wa + wb + at
                                if den > 1e-12:
                                    dl = (deficit - at * float(lambdas[j_idx, 2])) / den
                                    new_lam = max(float(lambdas[j_idx, 2]) + dl, 0.0)
                                    dl = new_lam - float(lambdas[j_idx, 2])
                                    lambdas[j_idx, 2] = new_lam
                                    imp = nd * dl
                                    if ima > 0:
                                        pa += imp * eff_ima
                                        qa = _q_apply_ang(qa, _apply_inv_i(qa, eff_iia, np.cross(ra, imp)))
                                    if imb > 0:
                                        pb -= imp * eff_imb
                                        qb = _q_apply_ang(qb, -_apply_inv_i(qb, eff_iib, np.cross(rb, imp)))

                        self.state[ia, 0, :3], self.state[ia, 1] = pa, qa
                        self.state[ib, 0, :3], self.state[ib, 1] = pb, qb

            def _solve_contacts_np():
                # Static / bone colliders + optional ground Z plane (Blender Z-up!)
                if not n_c and not ground_enabled:
                    return
                for i in range(n_b):
                    inv_m = float(self.state[i, 0, 3])
                    if inv_m <= 0.0:
                        continue
                    pa = self.state[i, 0, :3].copy()
                    qa = self.state[i, 1].copy()
                    iia = self.static[i, 0, :3]
                    ma = float(self.static[i, 0, 3])
                    spa = self.static[i, 1]
                    ta = int(self.static[i, 2, 0] + 0.5)
                    cmask = int(self.static[i, 2, 2] + 0.5)
                    fa = float(self.static[i, 3, 0])

                    if ground_enabled:
                        r_eff = (float(spa[0]) + ma) if ta == SHAPE_SPHERE else (float(np.linalg.norm(spa[:3])) + ma)
                        if pa[2] - r_eff < ground_z:
                            pts = [pa - np.array([0.0, 0.0, float(spa[0]) + ma], dtype=np.float32)] if ta == SHAPE_SPHERE else []
                            if ta == SHAPE_CAPSULE:
                                hax = _q_rot(qa, np.array([0.0, float(spa[1]), 0.0], dtype=np.float32))
                                r = float(spa[0]) + ma
                                pts = [pa + hax - np.array([0, 0, r], np.float32), pa - hax - np.array([0, 0, r], np.float32)]
                            elif ta == SHAPE_BOX:
                                ext = spa[:3] + ma
                                ax0 = _q_rot(qa, np.array([ext[0], 0, 0], np.float32))
                                ax1 = _q_rot(qa, np.array([0, ext[1], 0], np.float32))
                                ax2 = _q_rot(qa, np.array([0, 0, ext[2]], np.float32))
                                if box_manifold:
                                    for c_i in range(8):
                                        sx = 1.0 if (c_i & 1) else -1.0
                                        sy = 1.0 if (c_i & 2) else -1.0
                                        sz = 1.0 if (c_i & 4) else -1.0
                                        pts.append(pa + ax0 * sx + ax1 * sy + ax2 * sz)
                                else:
                                    pts = [pa - ax0 * (1 if ax0[2] >= 0 else -1) - ax1 * (1 if ax1[2] >= 0 else -1) - ax2 * (1 if ax2[2] >= 0 else -1)]
                            n_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                            scale_pen = 0.5 if (ta == SHAPE_BOX and box_manifold) else 1.0
                            for pt in pts:
                                pen = ground_z - float(pt[2])
                                if pen > 0.0:
                                    r_arm = pt - pa
                                    rxn = np.cross(r_arm, n_up)
                                    w = inv_m + float(np.dot(rxn, _apply_inv_i(qa, iia, rxn)))
                                    if w > 1e-12:
                                        dl = (pen * scale_pen) / w
                                        imp = n_up * dl
                                        pa += imp * inv_m
                                        qa = _q_apply_ang(qa, _apply_inv_i(qa, iia, np.cross(r_arm, imp)))
                                        acc_n[i, :3] += n_up * dl
                                        acc_n[i, 3] += dl
                                        acc_arm[i] += r_arm * dl
                                        acc_sv[i, 3] = math.sqrt(max(fa * 0.6, 0.0))

                    if cmask != 0:
                        # Conservative radius of the axial samples. Reject distant
                        # colliders before interpolating rotation or sampling.
                        reach = float(spa[0]) + ma
                        if ta == SHAPE_CAPSULE:
                            reach += float(spa[1])
                        elif ta == SHAPE_BOX:
                            reach = max(float(spa[1]), min(float(spa[0]), float(spa[2]))) + ma
                        own_bone = self.static[i, 3, 3] + 1.0
                        for ci in range(n_c):
                            col = self.cols[ci]
                            lmask = int(col[5, 2] + 0.5)
                            if (cmask & lmask) == 0 or (own_bone > 0 and col[5, 3] == own_bone):
                                continue
                            pb = col[0, :3] * (1.0 - alpha) + col[2, :3] * alpha
                            tb = int(col[0, 3] + 0.5)
                            mb = float(col[2, 3])
                            bound = reach + mb + float(col[4, 0])
                            if tb == SHAPE_CAPSULE:
                                bound += float(col[4, 1])
                            elif tb == SHAPE_BOX:
                                bound = reach + float(np.linalg.norm(col[4, :3] + mb))
                            delta = pa - pb
                            if float(np.dot(delta, delta)) >= bound * bound:
                                continue
                            qb = _q_nlerp(col[1], col[3], alpha)
                            hit, n, depth, pt_a = _collide_shapes_np(ta, pa, qa, spa, ma, tb, pb, qb, col[4], mb)
                            if hit and depth > 0.0:
                                r_arm = pt_a - pa
                                rxn = np.cross(r_arm, n)
                                w = inv_m + float(np.dot(rxn, _apply_inv_i(qa, iia, rxn)))
                                if w > 1e-12:
                                    raw_d = float(depth)
                                    eff_depth = raw_d if raw_d <= 0.002 else (0.002 + min((raw_d - 0.002) * 0.25, 0.003))
                                    dl = eff_depth / w
                                    imp = n * dl
                                    dp = imp * inv_m
                                    dth = _apply_inv_i(qa, iia, np.cross(r_arm, imp))
                                    sv = (col[2, :3] - col[0, :3]) * inv_fdt
                                    closing = float(np.dot(self.state[i, 2, :3] - pa + sv * dt, n))
                                    split_frac = 1.0 - min(1.0, max(0.0, closing) / eff_depth)
                                    pa += dp
                                    qa = _q_apply_ang(qa, dth)
                                    if split_frac > 0.0:
                                        self.state[i, 2, :3] += dp * split_frac
                                        self.state[i, 3] = _q_apply_ang(self.state[i, 3], dth * split_frac)
                                    acc_n[i, :3] += n * dl
                                    acc_n[i, 3] += dl
                                    acc_sv[i, :3] += sv * dl
                                    acc_sv[i, 3] = math.sqrt(max(fa * float(col[5, 0]), 0.0))
                                    acc_arm[i] += r_arm * dl

                    self.state[i, 0, :3], self.state[i, 1] = pa, qa

            def _solve_body_contacts_np():
                # 2-pass race-free Jacobi body-vs-body capsule collision (matches GLSL exactly).
                snap_p = self.state[:, 0, :3].copy()
                snap_q = self.state[:, 1, :].copy()
                snap_im = self.state[:, 0, 3].copy()
                dp_acc = np.zeros((n_b, 3), dtype=np.float32)
                dth_acc = np.zeros((n_b, 3), dtype=np.float32)
                hit_cnt = np.zeros(n_b, dtype=np.float32)
                split_sum = np.zeros(n_b, dtype=np.float32)
                y_local = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                candidates = _grid_candidates_np(snap_p, self.static)

                for i in range(n_b):
                    ima = float(snap_im[i])
                    if ima <= 0.0:
                        continue
                    la_mask = int(self.static[i, 2, 1] + 0.5)
                    ca_mask = int(self.static[i, 2, 2] + 0.5)
                    if (la_mask & ca_mask) == 0:
                        continue
                    pa = snap_p[i]
                    qa = snap_q[i]
                    iia = self.static[i, 0, :3]
                    ma = float(self.static[i, 0, 3])
                    spa = self.static[i, 1]
                    ta = int(self.static[i, 2, 0] + 0.5)
                    chain_a = int(round(float(spa[3])))
                    ra = (min(float(spa[0]), float(spa[2])) + ma) if ta == SHAPE_BOX else (float(spa[0]) + ma)
                    hha = 0.0 if ta == SHAPE_SPHERE else (float(spa[1]) if ta == SHAPE_CAPSULE else max(float(spa[1]) + ma - ra, 0.0))
                    axa = _q_rot(qa, y_local) * hha
                    p1, q1 = pa - axa, pa + axa
                    ign_i = self.ignore_sets[i] if i < len(self.ignore_sets) else frozenset()

                    for j in (candidates(i) if candidates else range(n_b)):
                        if j == i:
                            continue
                        imb = float(snap_im[j])
                        if imb <= 0.0:
                            continue
                        spb = self.static[j, 1]
                        chain_b = int(round(float(spb[3])))
                        if chain_a < 0 or chain_b < 0 or chain_a == chain_b:
                            continue
                        lb_mask = int(self.static[j, 2, 1] + 0.5)
                        cb_mask = int(self.static[j, 2, 2] + 0.5)
                        if (la_mask & ca_mask & lb_mask & cb_mask) == 0:
                            continue
                        mb = float(self.static[j, 0, 3])
                        tb = int(self.static[j, 2, 0] + 0.5)
                        rb = (min(float(spb[0]), float(spb[2])) + mb) if tb == SHAPE_BOX else (float(spb[0]) + mb)
                        hhb = 0.0 if tb == SHAPE_SPHERE else (float(spb[1]) if tb == SHAPE_CAPSULE else max(float(spb[1]) + mb - rb, 0.0))
                        bound = ra + hha + rb + hhb
                        dc = pa - snap_p[j]
                        if float(np.dot(dc, dc)) >= bound * bound:
                            continue
                        if j in ign_i:
                            continue
                        pb = snap_p[j]
                        qb = snap_q[j]
                        iib = self.static[j, 0, :3]
                        axb = _q_rot(qb, y_local) * hhb
                        c1, c2 = _closest_pts_seg_seg_np(p1, q1, pb - axb, pb + axb)
                        d_vec = c1 - c2
                        rs = ra + rb
                        d2 = float(np.dot(d_vec, d_vec))
                        if d2 >= rs * rs:
                            continue
                        dist = math.sqrt(max(d2, 0.0))
                        if dist > 1e-6:
                            n = (d_vec / dist).astype(np.float32)
                        else:
                            n = np.array([1.0 if i < j else -1.0, 0.0, 0.0], dtype=np.float32)
                        depth = rs - dist
                        pt_a = c1 - n * ra
                        pt_b = c2 + n * rb
                        r_a = pt_a - pa
                        r_b = pt_b - pb
                        rxn_a = np.cross(r_a, n)
                        rxn_b = np.cross(r_b, n)
                        w_a = ima + float(np.dot(rxn_a, _apply_inv_i(qa, iia, rxn_a)))
                        w_b = imb + float(np.dot(rxn_b, _apply_inv_i(qb, iib, rxn_b)))
                        w_sum = w_a + w_b
                        if w_sum > 1e-12:
                            eff_d = depth if depth <= 0.002 else (0.002 + min((depth - 0.002) * 0.35, 0.006))
                            imp = n * (eff_d / w_sum)
                            dp_acc[i] += imp * ima
                            dth_acc[i] += _apply_inv_i(qa, iia, np.cross(r_a, imp))
                            hit_cnt[i] += 1.0
                            # Only cancel actual closing motion. Recovering an existing
                            # overlap as velocity would launch initially stationary strands.
                            prev_delta = self.state[i, 2, :3] - self.state[j, 2, :3]
                            closing = float(np.dot(prev_delta - dc, n))
                            split_sum[i] += 1.0 - min(1.0, max(0.0, closing) / eff_d)

                for i in range(n_b):
                    hc = float(hit_cnt[i])
                    if hc <= 0.5:
                        continue
                    scale = 0.90 if hc <= 1.5 else min(1.0, 1.15 / hc)
                    dp = dp_acc[i] * scale
                    dth = dth_acc[i] * scale
                    self.state[i, 0, :3] += dp
                    self.state[i, 1] = _q_apply_ang(self.state[i, 1], dth)
                    split_frac = float(split_sum[i]) / hc
                    if split_frac > 0.0:
                        self.state[i, 2, :3] += dp * split_frac
                        self.state[i, 3] = _q_apply_ang(self.state[i, 3], dth * split_frac)

            for _it in range(iters):
                _solve_joint_batches_np(chain_batches, False)
                _solve_joint_batches_np(dist_batches, False)
                _solve_contacts_np()
                if body_collisions and self.has_body_collisions:
                    _solve_body_contacts_np()

            if dist_batches:
                # Contact-aware post-contact projection pulls free neighbor bones instead of pushing colliding bones into the leg.
                _solve_joint_batches_np(dist_batches, True)
                _solve_joint_batches_np(chain_batches, False)
                _solve_contacts_np()
                _solve_joint_batches_np(dist_batches, True)
                if body_collisions and self.has_body_collisions:
                    _solve_body_contacts_np()
                _solve_contacts_np()

            # Velocity recovery + friction + exponential damping
            for i in range(n_b):
                inv_m = float(self.state[i, 0, 3])
                if inv_m <= 0.0:
                    continue
                v = (self.state[i, 0, :3] - self.state[i, 2, :3]) * inv_dt
                dq = _q_mul(self.state[i, 1], _q_conj(self.state[i, 3]))
                sgn = 1.0 if dq[3] >= 0.0 else -1.0
                w = (2.0 * inv_dt * sgn) * dq[:3]

                tlam = float(acc_n[i, 3])
                if tlam > 1e-7:
                    nl = float(np.linalg.norm(acc_n[i, :3]))
                    if nl > 1e-7:
                        n = acc_n[i, :3] / nl
                        sv = acc_sv[i, :3] / tlam
                        r_arm = acc_arm[i] / tlam
                        fd = float(acc_sv[i, 3])
                        vc = v + np.cross(w, r_arm) - sv
                        vt = vc - n * float(np.dot(vc, n))
                        vtl = float(np.linalg.norm(vt))
                        if vtl > 1e-6 and fd > 0.0:
                            td = vt / vtl
                            rxt = np.cross(r_arm, td)
                            iia = self.static[i, 0, :3]
                            wt = inv_m + float(np.dot(rxt, _apply_inv_i(self.state[i, 1], iia, rxt)))
                            if wt > 1e-12:
                                j_stop = vtl / wt
                                j_norm = tlam * inv_dt
                                j_mag = j_stop if j_stop <= fd * static_fric_ratio * j_norm else min(j_stop, fd * j_norm)
                                jt = -td * j_mag
                                v += jt * inv_m
                                w += _apply_inv_i(self.state[i, 1], iia, np.cross(r_arm, jt))

                dlin = max(0.0, min(float(self.state[i, 4, 3]) * damp_s, 0.9999))
                dang = max(0.0, min(float(self.state[i, 5, 3]) * damp_s, 0.9999))
                v *= math.pow(max(1.0 - dlin, 1e-4), dt)
                w *= math.pow(max(1.0 - dang, 1e-4), dt)
                vs = float(np.linalg.norm(v))
                if vs > max_lin:
                    v *= max_lin / vs
                ws = float(np.linalg.norm(w))
                if ws > max_ang:
                    w *= max_ang / ws
                self.state[i, 4, :3] = v
                self.state[i, 5, :3] = w

            # Joint relative velocity damping (distance-limit rows have zero damping so skip dist_batches)
            if joint_damping and chain_batches:
                for _c, off, cnt in chain_batches:
                    for j_idx in range(off, off + cnt):
                        j = self.joints[j_idx]
                        ld = max(0.0, min(float(j[5, 3]) * damp_s, 1.0))
                        ad = max(0.0, min(float(j[6, 3]) * damp_s, 1.0))
                        if ld <= 1e-5 and ad <= 1e-5:
                            continue
                        ia = int(j[0, 0] + 0.5)
                        ib = int(j[0, 1] + 0.5)
                        ima = float(self.state[ia, 0, 3])
                        imb = float(self.state[ib, 0, 3])
                        if ima <= 0.0 and imb <= 0.0:
                            continue
                        iia, iib = self.static[ia, 0, :3], self.static[ib, 0, :3]
                        qa, qb = self.state[ia, 1], self.state[ib, 1]
                        va = self.state[ia, 4, :3].copy() if ima > 0 else np.zeros(3, np.float32)
                        wa = self.state[ia, 5, :3].copy() if ima > 0 else np.zeros(3, np.float32)
                        vb = self.state[ib, 4, :3].copy() if imb > 0 else np.zeros(3, np.float32)
                        wb = self.state[ib, 5, :3].copy() if imb > 0 else np.zeros(3, np.float32)
                        if ld > 1e-5:
                            ra, rb = _q_rot(qa, j[1, :3]), _q_rot(qb, j[2, :3])
                            vr = (vb + np.cross(wb, rb)) - (va + np.cross(wa, ra))
                            sp = float(np.linalg.norm(vr))
                            if sp > 1e-5:
                                n = vr / sp
                                rxna, rxnb = np.cross(ra, n), np.cross(rb, n)
                                ws_ = (ima + float(np.dot(rxna, _apply_inv_i(qa, iia, rxna))) if ima > 0 else 0.0) + (
                                    imb + float(np.dot(rxnb, _apply_inv_i(qb, iib, rxnb))) if imb > 0 else 0.0
                                )
                                if ws_ > 1e-12:
                                    imp = n * (sp * min(ld * 0.35, 0.85) / ws_)
                                    if ima > 0:
                                        va += imp * ima
                                        wa += _apply_inv_i(qa, iia, np.cross(ra, imp))
                                    if imb > 0:
                                        vb -= imp * imb
                                        wb -= _apply_inv_i(qb, iib, np.cross(rb, imp))
                        if ad > 1e-5:
                            wr = wb - wa
                            wsp = float(np.linalg.norm(wr))
                            if wsp > 1e-5:
                                n = wr / wsp
                                ws_ = (float(np.dot(n, _apply_inv_i(qa, iia, n))) if ima > 0 else 0.0) + (
                                    float(np.dot(n, _apply_inv_i(qb, iib, n))) if imb > 0 else 0.0
                                )
                                if ws_ > 1e-12:
                                    imp = n * (wsp * min(ad * 0.25, 0.75) / ws_)
                                    if ima > 0:
                                        wa += _apply_inv_i(qa, iia, imp)
                                    if imb > 0:
                                        wb -= _apply_inv_i(qb, iib, imp)
                        if ima > 0:
                            self.state[ia, 4, :3], self.state[ia, 5, :3] = va, wa
                        if imb > 0:
                            self.state[ib, 4, :3], self.state[ib, 5, :3] = vb, wb

    def read_poses(self):
        """Return ``(positions (N,3), rotations_xyzw (N,4))`` float32 arrays."""
        return self.state[:, 0, :3].copy(), self.state[:, 1, :].copy()

    def dispose(self):
        pass


# ---------------------------------------------------------------------------
# Blender GLSL Compute Shaders (RGBA32F Texel SoA, optional R32UI contact grid)
# ---------------------------------------------------------------------------

_GLSL_COMMON = """
ivec2 tc(int id, int slot, int stride) {
    int lin = id * stride + slot;
    return ivec2(lin & 1023, lin >> 10);
}
vec4 qNorm(vec4 q) {
    float l2 = dot(q, q);
    if (l2 < 1e-16 || isnan(l2) || isinf(l2)) return vec4(0.0, 0.0, 0.0, 1.0);
    return q * inversesqrt(l2);
}
vec4 qConj(vec4 q) { return vec4(-q.xyz, q.w); }
vec4 qMul(vec4 a, vec4 b) {
    return vec4(
        a.w*b.x + a.x*b.w + a.y*b.z - a.z*b.y,
        a.w*b.y - a.x*b.z + a.y*b.w + a.z*b.x,
        a.w*b.z + a.x*b.y - a.y*b.x + a.z*b.w,
        a.w*b.w - a.x*b.x - a.y*b.y - a.z*b.z
    );
}
vec3 qRot(vec4 q, vec3 v) {
    vec3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}
vec3 qInvRot(vec4 q, vec3 v) { return qRot(qConj(q), v); }
vec4 qNlerp(vec4 a, vec4 b, float t) {
    if (dot(a, b) < 0.0) b = -b;
    return qNorm(mix(a, b, t));
}
vec4 qApplyAng(vec4 q, vec3 dth) {
    float l = length(dth);
    if (l > 0.5) dth *= (0.5 / l);
    return qNorm(q + 0.5 * qMul(vec4(dth, 0.0), q));
}
vec3 applyInvI(vec4 q, vec3 invI, vec3 v) {
    return qRot(q, invI * qInvRot(q, v));
}
void swingTwistY(vec4 qr, out vec4 qs, out vec4 qt) {
    if (qr.w < 0.0) qr = -qr;
    float tl2 = qr.y*qr.y + qr.w*qr.w;
    if (tl2 > 1e-12) {
        float il = inversesqrt(tl2);
        qt = vec4(0.0, qr.y * il, 0.0, qr.w * il);
    } else {
        qt = vec4(0.0, 0.0, 0.0, 1.0);
    }
    qs = qNorm(qMul(qr, qConj(qt)));
    if (qs.w < 0.0) qs = -qs;
}
"""

_GLSL_PREDICT = _GLSL_COMMON + """
void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= u_count) return;

    imageStore(u_contactAccum, tc(i, 0, 3), vec4(0.0));
    imageStore(u_contactAccum, tc(i, 1, 3), vec4(0.0));
    imageStore(u_contactAccum, tc(i, 2, 3), vec4(0.0));

    vec4 pm = imageLoad(u_bodyState, tc(i, 0, 6));
    if (pm.w <= 0.0) {
        vec3 sp = imageLoad(u_kinTarget, tc(i, 0, 4)).xyz;
        vec4 sr = imageLoad(u_kinTarget, tc(i, 1, 4));
        vec3 tp = imageLoad(u_kinTarget, tc(i, 2, 4)).xyz;
        vec4 tr = imageLoad(u_kinTarget, tc(i, 3, 4));
        imageStore(u_bodyState, tc(i, 0, 6), vec4(mix(sp, tp, u_alpha), 0.0));
        imageStore(u_bodyState, tc(i, 1, 6), qNlerp(sr, tr, u_alpha));
        return;
    }

    vec4 rot = imageLoad(u_bodyState, tc(i, 1, 6));
    vec4 prevSleep = imageLoad(u_bodyState, tc(i, 2, 6));
    vec4 vd = imageLoad(u_bodyState, tc(i, 4, 6));
    vec4 wd = imageLoad(u_bodyState, tc(i, 5, 6));

    imageStore(u_bodyState, tc(i, 2, 6), vec4(pm.xyz, prevSleep.w));
    imageStore(u_bodyState, tc(i, 3, 6), rot);

    vec3 v = vd.xyz + u_gravity.xyz * u_dt;
    vec3 w = wd.xyz;
    if (u_enableGyro != 0 && dot(w, w) > 1e-4) {
        vec3 invI = imageLoad(u_bodyStatic, tc(i, 0, 4)).xyz;
        vec3 iLoc = vec3(
            invI.x > 1e-8 ? 1.0 / invI.x : 0.0,
            invI.y > 1e-8 ? 1.0 / invI.y : 0.0,
            invI.z > 1e-8 ? 1.0 / invI.z : 0.0
        );
        vec3 iw = qRot(rot, iLoc * qInvRot(rot, w));
        vec3 gyro = -applyInvI(rot, invI, cross(w, iw)) * u_dt;
        float gl = length(gyro);
        float mw = 0.25 * length(w);
        if (gl > mw && gl > 1e-6) gyro *= mw / gl;
        w += gyro;
    }

    pm.xyz += v * u_dt;
    rot = qApplyAng(rot, w * u_dt);

    imageStore(u_bodyState, tc(i, 0, 6), pm);
    imageStore(u_bodyState, tc(i, 1, 6), rot);
    imageStore(u_bodyState, tc(i, 4, 6), vec4(v, vd.w));
    imageStore(u_bodyState, tc(i, 5, 6), vec4(w, wd.w));
}
"""

_GLSL_RESET_LAMBDA = _GLSL_COMMON + """
void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= u_count) return;
    imageStore(u_jointLambda, tc(i, 0, 1), vec4(0.0));
}
"""

_GLSL_SOLVE_JOINTS = _GLSL_COMMON + """
void main() {
    int local = int(gl_GlobalInvocationID.x);
    if (local >= u_batchCount) return;
    int jIdx = u_batchOffset + local;

    vec4 j0 = imageLoad(u_joints, tc(jIdx, 0, 7));
    int ia = int(j0.x + 0.5);
    int ib = int(j0.y + 0.5);
    int flags = int(j0.z + 0.5);

    vec4 pma = imageLoad(u_bodyState, tc(ia, 0, 6));
    vec4 pmb = imageLoad(u_bodyState, tc(ib, 0, 6));
    float ima = pma.w;
    float imb = pmb.w;
    if (ima <= 0.0 && imb <= 0.0) return;

    vec3 pa = pma.xyz; vec4 qa = imageLoad(u_bodyState, tc(ia, 1, 6));
    vec3 pb = pmb.xyz; vec4 qb = imageLoad(u_bodyState, tc(ib, 1, 6));
    vec3 iia = imageLoad(u_bodyStatic, tc(ia, 0, 4)).xyz;
    vec3 iib = imageLoad(u_bodyStatic, tc(ib, 0, 4)).xyz;

    vec4 j1 = imageLoad(u_joints, tc(jIdx, 1, 7));
    vec4 j2 = imageLoad(u_joints, tc(jIdx, 2, 7));
    vec4 j3 = imageLoad(u_joints, tc(jIdx, 3, 7));
    vec4 j4 = imageLoad(u_joints, tc(jIdx, 4, 7));
    vec4 j5 = imageLoad(u_joints, tc(jIdx, 5, 7));
    vec4 j6 = imageLoad(u_joints, tc(jIdx, 6, 7));
    vec4 lam = imageLoad(u_jointLambda, tc(jIdx, 0, 1));

    float invDtSq = 1.0 / max(u_dt * u_dt, 1e-10);
    float stiffS = max(u_stiffScale, 1e-4);

    // 1. Soft linear spring
    if ((flags & 4) != 0) {
        vec3 ra = qRot(qa, j1.xyz);
        vec3 rb = qRot(qb, j2.xyz);
        vec3 d = (pa + ra) - (pb + rb);
        float dist = length(d);
        if (dist > 1e-7) {
            vec3 nd = d / dist;
            vec3 rxna = cross(ra, nd); vec3 rxnb = cross(rb, nd);
            float wa = ima > 0.0 ? (ima + dot(rxna, applyInvI(qa, iia, rxna))) : 0.0;
            float wb = imb > 0.0 ? (imb + dot(rxnb, applyInvI(qb, iib, rxnb))) : 0.0;
            float at = (j1.w / stiffS) * invDtSq;
            float den = wa + wb + at;
            if (den > 1e-12) {
                float dl = (-dist - at * lam.x) / den;
                lam.x += dl;
                vec3 imp = nd * dl;
                if (ima > 0.0) { pa += imp * ima; qa = qApplyAng(qa, applyInvI(qa, iia, cross(ra, imp))); }
                if (imb > 0.0) { pb -= imp * imb; qb = qApplyAng(qb, -applyInvI(qb, iib, cross(rb, imp))); }
            }
        }
    }

    // 2. Hard linear box limit
    if ((flags & 1) != 0) {
        vec3 ra = qRot(qa, j1.xyz);
        vec3 rb = qRot(qb, j2.xyz);
        vec4 qfa = qNorm(qMul(qa, j3));
        vec3 dlv = qInvRot(qfa, (pa + ra) - (pb + rb));
        vec3 lim = max(j5.xyz, vec3(0.0));
        vec3 ex = dlv - clamp(dlv, -lim, lim);
        float exl = length(ex);
        if (exl > 1e-7) {
            vec3 nd = qRot(qfa, ex / exl);
            vec3 rxna = cross(ra, nd); vec3 rxnb = cross(rb, nd);
            float wa = ima > 0.0 ? (ima + dot(rxna, applyInvI(qa, iia, rxna))) : 0.0;
            float wb = imb > 0.0 ? (imb + dot(rxnb, applyInvI(qb, iib, rxnb))) : 0.0;
            float den = wa + wb;
            if (den > 1e-12) {
                vec3 imp = nd * (-exl / den);
                if (ima > 0.0) { pa += imp * ima; qa = qApplyAng(qa, applyInvI(qa, iia, cross(ra, imp))); }
                if (imb > 0.0) { pb -= imp * imb; qb = qApplyAng(qb, -applyInvI(qb, iib, cross(rb, imp))); }
            }
        }
    }

    // 3. Soft angular restoring spring
    if ((flags & 8) != 0) {
        vec4 qfa = qNorm(qMul(qa, j3));
        vec4 qfb = qNorm(qMul(qb, j4));
        vec4 qr = qMul(qConj(qfb), qfa);
        if (qr.w < 0.0) qr = -qr;
        float sh = length(qr.xyz);
        if (sh > 1e-6) {
            float ang = 2.0 * atan(sh, qr.w);
            vec3 ax = qRot(qfb, qr.xyz / sh);
            float wa = ima > 0.0 ? dot(ax, applyInvI(qa, iia, ax)) : 0.0;
            float wb = imb > 0.0 ? dot(ax, applyInvI(qb, iib, ax)) : 0.0;
            float at = (j2.w / stiffS) * invDtSq;
            float den = wa + wb + at;
            if (den > 1e-12) {
                float dl = (-ang - at * lam.w) / den;
                lam.w += dl;
                vec3 imp = ax * dl;
                if (ima > 0.0) qa = qApplyAng(qa, applyInvI(qa, iia, imp));
                if (imb > 0.0) qb = qApplyAng(qb, -applyInvI(qb, iib, imp));
            }
        }
    }

    // 4. Swing-Twist conic limit around canonical local +Y
    if ((flags & 2) != 0) {
        vec4 qfa = qNorm(qMul(qa, j3));
        vec4 qfb = qNorm(qMul(qb, j4));
        vec4 qs, qt;
        swingTwistY(qMul(qConj(qfa), qfb), qs, qt);
        float tang = 2.0 * atan(qt.y, qt.w);
        float mtw = max(j6.z, 0.0);
        if (abs(tang) > mtw) {
            float ex = tang - clamp(tang, -mtw, mtw);
            vec3 ax = qRot(qfa, vec3(0.0, 1.0, 0.0));
            float wa = ima > 0.0 ? dot(ax, applyInvI(qa, iia, ax)) : 0.0;
            float wb = imb > 0.0 ? dot(ax, applyInvI(qb, iib, ax)) : 0.0;
            if (wa + wb > 1e-12) {
                vec3 imp = ax * (ex / (wa + wb));
                if (ima > 0.0) qa = qApplyAng(qa, applyInvI(qa, iia, imp));
                if (imb > 0.0) qb = qApplyAng(qb, -applyInvI(qb, iib, imp));
            }
        }
        qfa = qNorm(qMul(qa, j3));
        qfb = qNorm(qMul(qb, j4));
        swingTwistY(qMul(qConj(qfa), qfb), qs, qt);
        float ss = length(qs.xyz);
        if (ss > 1e-6) {
            float sang = 2.0 * atan(ss, qs.w);
            vec3 saxL = qs.xyz / ss;
            float lx = max(j6.x, 1e-4);
            float lz = max(j6.y, 1e-4);
            float ei = length(vec2(saxL.x / lx, saxL.z / lz));
            float msw = ei > 1e-6 ? (1.0 / ei) : min(lx, lz);
            if (sang > msw) {
                vec3 ax = qRot(qfa, saxL);
                float wa = ima > 0.0 ? dot(ax, applyInvI(qa, iia, ax)) : 0.0;
                float wb = imb > 0.0 ? dot(ax, applyInvI(qb, iib, ax)) : 0.0;
                if (wa + wb > 1e-12) {
                    vec3 imp = ax * ((sang - msw) / (wa + wb));
                    if (ima > 0.0) qa = qApplyAng(qa, applyInvI(qa, iia, imp));
                    if (imb > 0.0) qb = qApplyAng(qb, -applyInvI(qb, iib, imp));
                }
            }
        }
    }

    // 5. Unilateral Euclidean max-distance limit (two-bone anti-split)
    if ((flags & 32) != 0) {
        float sA = 1.0;
        float sB = 1.0;
        if (u_postContact != 0) {
            float ca = imageLoad(u_contactAccum, tc(ia, 0, 3)).w;
            float cb = imageLoad(u_contactAccum, tc(ib, 0, 3)).w;
            if (ca > 1e-6 && cb <= 1e-6) sA = 0.15;
            else if (cb > 1e-6 && ca <= 1e-6) sB = 0.15;
        }
        float effIma = ima * sA;
        float effImb = imb * sB;
        vec3 effIia = iia * sA;
        vec3 effIib = iib * sB;
        vec3 ra = qRot(qa, j1.xyz);
        vec3 rb = qRot(qb, j2.xyz);
        vec3 d = (pa + ra) - (pb + rb);
        float dist = length(d);
        float maxDist = max(j5.x, 0.0);
        float minDist = min(max(j6.x, 0.0), maxDist);
        if (dist > maxDist && dist > 1e-7) {
            float excess = dist - maxDist;
            vec3 nd = d / dist;
            vec3 rxna = cross(ra, nd); vec3 rxnb = cross(rb, nd);
            float wa = ima > 0.0 ? (effIma + dot(rxna, applyInvI(qa, effIia, rxna))) : 0.0;
            float wb = imb > 0.0 ? (effImb + dot(rxnb, applyInvI(qb, effIib, rxnb))) : 0.0;
            float at = (max(j1.w, 0.0) / stiffS) * invDtSq;
            float den = wa + wb + at;
            if (den > 1e-12) {
                float dl = (-excess - at * lam.y) / den;
                float newLam = min(lam.y + dl, 0.0);
                dl = newLam - lam.y;
                lam.y = newLam;
                vec3 imp = nd * dl;
                if (ima > 0.0) { pa += imp * effIma; qa = qApplyAng(qa, applyInvI(qa, effIia, cross(ra, imp))); }
                if (imb > 0.0) { pb -= imp * effImb; qb = qApplyAng(qb, -applyInvI(qb, effIib, cross(rb, imp))); }
            }
        } else if (minDist > 1e-6 && dist < minDist) {
            float deficit = minDist - dist;
            vec3 nd = (dist > 1e-7) ? (d / dist) : vec3(1.0, 0.0, 0.0);
            vec3 rxna = cross(ra, nd); vec3 rxnb = cross(rb, nd);
            float wa = ima > 0.0 ? (effIma + dot(rxna, applyInvI(qa, effIia, rxna))) : 0.0;
            float wb = imb > 0.0 ? (effImb + dot(rxnb, applyInvI(qb, effIib, rxnb))) : 0.0;
            float at = (max(j1.w, 0.0) / stiffS) * invDtSq;
            float den = wa + wb + at;
            if (den > 1e-12) {
                float dl = (deficit - at * lam.z) / den;
                float newLam = max(lam.z + dl, 0.0);
                dl = newLam - lam.z;
                lam.z = newLam;
                vec3 imp = nd * dl;
                if (ima > 0.0) { pa += imp * effIma; qa = qApplyAng(qa, applyInvI(qa, effIia, cross(ra, imp))); }
                if (imb > 0.0) { pb -= imp * effImb; qb = qApplyAng(qb, -applyInvI(qb, effIib, cross(rb, imp))); }
            }
        }
    }

    imageStore(u_bodyState, tc(ia, 0, 6), vec4(pa, ima));
    imageStore(u_bodyState, tc(ia, 1, 6), qa);
    imageStore(u_bodyState, tc(ib, 0, 6), vec4(pb, imb));
    imageStore(u_bodyState, tc(ib, 1, 6), qb);
    imageStore(u_jointLambda, tc(jIdx, 0, 1), lam);
}
"""

_GLSL_SOLVE_CONTACTS = _GLSL_COMMON + """
bool hitSphSph(vec3 pa, float ra, vec3 pb, float rb, out vec3 n, out float depth, out vec3 ptA) {
    vec3 d = pa - pb;
    float d2 = dot(d, d);
    float rs = ra + rb;
    if (d2 >= rs * rs) return false;
    float dist = sqrt(max(d2, 0.0));
    n = dist > 1e-6 ? (d / dist) : vec3(0.0, 0.0, 1.0);
    depth = rs - dist;
    ptA = pa - n * ra;
    return true;
}
bool hitSphCap(vec3 pa, float ra, vec3 pb, vec4 qb, float rb, float hh, out vec3 n, out float depth, out vec3 ptA) {
    vec3 ax = qRot(qb, vec3(0.0, 1.0, 0.0));
    float t = clamp(dot(pa - pb, ax), -hh, hh);
    return hitSphSph(pa, ra, pb + ax * t, rb, n, depth, ptA);
}
bool hitSphBox(vec3 pa, float ra, vec3 pb, vec4 qb, vec3 ext, out vec3 n, out float depth, out vec3 ptA) {
    vec3 loc = qInvRot(qb, pa - pb);
    vec3 cl = clamp(loc, -ext, ext);
    vec3 diff = loc - cl;
    float d2 = dot(diff, diff);
    if (d2 >= ra * ra) return false;
    vec3 ln;
    if (d2 > 1e-12) {
        float dist = sqrt(d2);
        ln = diff / dist;
        depth = ra - dist;
    } else {
        vec3 pen = ext - abs(loc);
        if (pen.x <= pen.y && pen.x <= pen.z) { ln = vec3(loc.x >= 0.0 ? 1.0 : -1.0, 0.0, 0.0); depth = pen.x + ra; }
        else if (pen.y <= pen.z) { ln = vec3(0.0, loc.y >= 0.0 ? 1.0 : -1.0, 0.0); depth = pen.y + ra; }
        else { ln = vec3(0.0, 0.0, loc.z >= 0.0 ? 1.0 : -1.0); depth = pen.z + ra; }
    }
    n = qRot(qb, ln);
    ptA = pa - n * ra;
    return true;
}
void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= u_count) return;
    vec4 pm = imageLoad(u_bodyState, tc(i, 0, 6));
    float invM = pm.w;
    if (invM <= 0.0) return;

    vec3 pa = pm.xyz;
    vec4 qa = imageLoad(u_bodyState, tc(i, 1, 6));
    vec4 s0 = imageLoad(u_bodyStatic, tc(i, 0, 4));
    vec4 spa = imageLoad(u_bodyStatic, tc(i, 1, 4));
    vec4 s2 = imageLoad(u_bodyStatic, tc(i, 2, 4));
    vec4 s3 = imageLoad(u_bodyStatic, tc(i, 3, 4));

    vec3 iia = s0.xyz;
    float ma = s0.w;
    int ta = int(s2.x + 0.5);
    uint cmask = uint(max(s2.z, 0.0) + 0.5);
    float fa = s3.x;

    vec4 accN = imageLoad(u_contactAccum, tc(i, 0, 3));
    vec4 accSV = imageLoad(u_contactAccum, tc(i, 1, 3));
    vec4 accArm = imageLoad(u_contactAccum, tc(i, 2, 3));
    float invFdt = 1.0 / max(u_frameDt, 1e-5);

    // Optional Blender Z-up ground plane
    if (u_groundEnabled != 0) {
        vec3 nUp = vec3(0.0, 0.0, 1.0);
        if (ta == 2) {
            float r = spa.x + ma;
            float pen = u_groundZ - (pa.z - r);
            if (pen > 0.0) {
                vec3 rArm = vec3(0.0, 0.0, -r);
                float dl = pen / invM;
                pa += nUp * (dl * invM);
                accN += vec4(nUp * dl, dl);
                accArm.xyz += rArm * dl;
                accSV.w = sqrt(max(fa * 0.6, 0.0));
            }
        } else if (ta == 1) {
            vec3 hax = qRot(qa, vec3(0.0, spa.y, 0.0));
            float r = spa.x + ma;
            for (int e = -1; e <= 1; e += 2) {
                vec3 pt = pa + hax * float(e) - vec3(0.0, 0.0, r);
                float pen = u_groundZ - pt.z;
                if (pen > 0.0) {
                    vec3 rArm = pt - pa;
                    vec3 rxn = cross(rArm, nUp);
                    float w = invM + dot(rxn, applyInvI(qa, iia, rxn));
                    if (w > 1e-12) {
                        float dl = pen / w;
                        vec3 imp = nUp * dl;
                        pa += imp * invM;
                        qa = qApplyAng(qa, applyInvI(qa, iia, cross(rArm, imp)));
                        accN += vec4(nUp * dl, dl);
                        accArm.xyz += rArm * dl;
                        accSV.w = sqrt(max(fa * 0.6, 0.0));
                    }
                }
            }
        } else {
            vec3 ext = spa.xyz + ma;
            if (pa.z - length(ext) < u_groundZ) {
                int loopEnd = u_boxManifold != 0 ? 8 : 1;
                float pScale = u_boxManifold != 0 ? 0.5 : 1.0;
                for (int c = 0; c < loopEnd; ++c) {
                    vec3 ax0 = qRot(qa, vec3(ext.x, 0.0, 0.0));
                    vec3 ax1 = qRot(qa, vec3(0.0, ext.y, 0.0));
                    vec3 ax2 = qRot(qa, vec3(0.0, 0.0, ext.z));
                    vec3 pt;
                    if (u_boxManifold != 0) {
                        pt = pa + ax0 * ((c & 1) != 0 ? 1.0 : -1.0)
                                + ax1 * ((c & 2) != 0 ? 1.0 : -1.0)
                                + ax2 * ((c & 4) != 0 ? 1.0 : -1.0);
                    } else {
                        pt = pa - ax0 * (ax0.z >= 0.0 ? 1.0 : -1.0)
                                - ax1 * (ax1.z >= 0.0 ? 1.0 : -1.0)
                                - ax2 * (ax2.z >= 0.0 ? 1.0 : -1.0);
                    }
                    float pen = u_groundZ - pt.z;
                    if (pen > 0.0) {
                        vec3 rArm = pt - pa;
                        vec3 rxn = cross(rArm, nUp);
                        float w = invM + dot(rxn, applyInvI(qa, iia, rxn));
                        if (w > 1e-12) {
                            float dl = (pen * pScale) / w;
                            vec3 imp = nUp * dl;
                            pa += imp * invM;
                            qa = qApplyAng(qa, applyInvI(qa, iia, cross(rArm, imp)));
                            accN += vec4(nUp * dl, dl);
                            accArm.xyz += rArm * dl;
                            accSV.w = sqrt(max(fa * 0.6, 0.0));
                        }
                    }
                }
            }
        }
    }

    // Passive bone colliders
    if (cmask != 0u && u_colliderCount > 0) {
        float ra = (ta == 0) ? (min(spa.x, spa.z) + ma) : (spa.x + ma);
        float hh = (ta == 2) ? 0.0 : ((ta == 1) ? spa.y : max(spa.y + ma - ra, 0.0));
        int sampleCnt = (ta == 2) ? 1 : 5;
        for (int ci = 0; ci < u_colliderCount; ++ci) {
            vec4 c5 = imageLoad(u_colliders, tc(ci, 5, 6));
            uint lmask = uint(max(c5.z, 0.0) + 0.5);
            if ((cmask & lmask) == 0u || (s3.w >= 0.0 && c5.w == s3.w + 1.0)) continue;

            vec4 c0 = imageLoad(u_colliders, tc(ci, 0, 6));
            vec4 c2 = imageLoad(u_colliders, tc(ci, 2, 6));
            vec4 spb = imageLoad(u_colliders, tc(ci, 4, 6));
            vec3 pb = mix(c0.xyz, c2.xyz, u_alpha);
            float mb = c2.w;

            int tb = int(c0.w + 0.5);
            float rbBound = (tb == 2) ? (spb.x + mb) : ((tb == 1) ? (spb.x + spb.y + mb) : length(spb.xyz + mb));
            float bound = ra + hh + rbBound;
            vec3 dc = pa - pb;
            if (dot(dc, dc) >= bound * bound) continue;

            vec4 qb = qNlerp(imageLoad(u_colliders, tc(ci, 1, 6)), imageLoad(u_colliders, tc(ci, 3, 6)), u_alpha);
            vec3 axA = qRot(qa, vec3(0.0, 1.0, 0.0));

            vec3 sumN = vec3(0.0);
            vec3 sumPt = vec3(0.0);
            float sumW = 0.0;
            float maxD = 0.0;
            for (int k = 0; k < sampleCnt; ++k) {
                float frac = (sampleCnt == 1) ? 0.0 : (-1.0 + 0.5 * float(k));
                vec3 pt = pa + axA * (hh * frac);
                vec3 cn; float cd; vec3 cp;
                bool h = (tb == 2) ? hitSphSph(pt, ra, pb, spb.x + mb, cn, cd, cp)
                       : ((tb == 1) ? hitSphCap(pt, ra, pb, qb, spb.x + mb, spb.y, cn, cd, cp)
                                    : hitSphBox(pt, ra, pb, qb, spb.xyz + mb, cn, cd, cp));
                if (h && cd > 0.0) {
                    sumN += cn * cd;
                    sumPt += cp * cd;
                    sumW += cd;
                    if (cd > maxD) maxD = cd;
                }
            }
            if (sumW > 1e-12) {
                float nLen = length(sumN);
                vec3 bestN = nLen > 1e-8 ? (sumN / nLen) : vec3(0.0, 0.0, 1.0);
                vec3 bestPt = sumPt / sumW;
                vec3 rArm = bestPt - pa;
                vec3 rxn = cross(rArm, bestN);
                float w = invM + dot(rxn, applyInvI(qa, iia, rxn));
                if (w > 1e-12) {
                    float effDepth = (maxD <= 0.002) ? maxD : (0.002 + min((maxD - 0.002) * 0.25, 0.003));
                    float dl = effDepth / w;
                    vec3 imp = bestN * dl;
                    vec3 dp = imp * invM;
                    vec3 dth = applyInvI(qa, iia, cross(rArm, imp));
                    vec3 sv = (c2.xyz - c0.xyz) * invFdt;
                    vec4 pp = imageLoad(u_bodyState, tc(i, 2, 6));
                    float closing = dot(pp.xyz - pa + sv * u_dt, bestN);
                    float splitFrac = 1.0 - clamp(closing / effDepth, 0.0, 1.0);
                    pa += dp;
                    qa = qApplyAng(qa, dth);
                    if (splitFrac > 0.0) {
                        vec4 pr = imageLoad(u_bodyState, tc(i, 3, 6));
                        pp.xyz += dp * splitFrac;
                        pr = qApplyAng(pr, dth * splitFrac);
                        imageStore(u_bodyState, tc(i, 2, 6), pp);
                        imageStore(u_bodyState, tc(i, 3, 6), pr);
                    }
                    accN += vec4(bestN * dl, dl);
                    accSV.xyz += sv * dl;
                    accSV.w = sqrt(max(fa * c5.x, 0.0));
                    accArm.xyz += rArm * dl;
                }
            }
        }
    }

    imageStore(u_bodyState, tc(i, 0, 6), vec4(pa, invM));
    imageStore(u_bodyState, tc(i, 1, 6), qa);
    imageStore(u_contactAccum, tc(i, 0, 3), accN);
    imageStore(u_contactAccum, tc(i, 1, 3), accSV);
    imageStore(u_contactAccum, tc(i, 2, 3), accArm);
}
"""

_GLSL_GRID_HASH = """
// The parity bits are different in all eight cells of a query. Hash aliases
// may add distant candidates, but cannot visit any one particle twice.
ivec2 gridHead(ivec3 cell, uint layers) {
    uvec3 v = uvec3(cell);
    uint parity = (v.x & 1u) | ((v.y & 1u) << 1u) | ((v.z & 1u) << 2u);
    uint h = (v.x * 73856093u) ^ (v.y * 19349663u) ^ (v.z * 83492791u);
    uint salt = (layers & uint(u_gridLayers)) * 2654435769u;
    h ^= salt ^ (salt >> 16u);
    return tc(int(((h & ~7u) | parity) & uint(u_gridMask)), 0, 1);
}
ivec2 gridLink(int i) {
    return tc(u_gridMask + 1 + i, 0, 1);
}
"""

_GLSL_BUILD_GRID = _GLSL_COMMON + _GLSL_GRID_HASH + """
void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= u_count) return;
    vec4 p = imageLoad(u_bodyState, tc(i, 0, 6));
    uint layers = uint(imageLoad(u_bodyStatic, tc(i, 2, 4)).z + 0.5);
    if (p.w <= 0.0 || layers == 0u) return;
    ivec3 cell = ivec3(floor(p.xyz * u_gridScale));
    // Zero is the empty sentinel. One private link per body, no bucket cap.
    uint prev = imageAtomicExchange(u_grid, gridHead(cell, layers), uint(i) + 1u);
    imageStore(u_grid, gridLink(i), uvec4(prev, 0u, 0u, 0u));
}
"""

_GLSL_SOLVE_BODY_CONTACTS = _GLSL_COMMON + """
#ifdef RBS_CONTACT_GRID
""" + _GLSL_GRID_HASH + """
#endif
void closestPtsSegSeg(vec3 p1, vec3 q1, vec3 p2, vec3 q2, out vec3 c1, out vec3 c2) {
    vec3 d1 = q1 - p1;
    vec3 d2 = q2 - p2;
    vec3 r = p1 - p2;
    float a = dot(d1, d1);
    float e = dot(d2, d2);
    float f = dot(d2, r);
    float s = 0.0;
    float t = 0.0;
    if (a <= 1e-10 && e <= 1e-10) {
        c1 = p1; c2 = p2; return;
    }
    if (a <= 1e-10) {
        s = 0.0;
        t = clamp(f / e, 0.0, 1.0);
    } else {
        float c = dot(d1, r);
        if (e <= 1e-10) {
            t = 0.0;
            s = clamp(-c / a, 0.0, 1.0);
        } else {
            float b = dot(d1, d2);
            float denom = a * e - b * b;
            if (denom <= 1e-5 * a * e) {
                float s0 = clamp(dot(p2 - p1, d1) / a, 0.0, 1.0);
                float s1 = clamp(dot(q2 - p1, d1) / a, 0.0, 1.0);
                s = 0.5 * (s0 + s1);
                t = clamp((b * s + f) / e, 0.0, 1.0);
                s = clamp((b * t - c) / a, 0.0, 1.0);
            } else {
                s = clamp((b * f - c * e) / denom, 0.0, 1.0);
                t = (b * s + f) / e;
                if (t < 0.0) {
                    t = 0.0;
                    s = clamp(-c / a, 0.0, 1.0);
                } else if (t > 1.0) {
                    t = 1.0;
                    s = clamp((b - c) / a, 0.0, 1.0);
                }
            }
        }
    }
    c1 = p1 + d1 * s;
    c2 = p2 + d2 * t;
}
void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= u_count) return;
    vec4 pma = imageLoad(u_bodyState, tc(i, 0, 6));
    float ima = pma.w;
    vec4 s2a = imageLoad(u_bodyStatic, tc(i, 2, 4));
    uint colA = uint(max(s2a.z, 0.0) + 0.5);
    if (ima <= 0.0 || colA == 0u) {
        imageStore(u_bodyDelta, tc(i, 0, 2), vec4(0.0));
        imageStore(u_bodyDelta, tc(i, 1, 2), vec4(0.0));
        return;
    }

    vec3 pa = pma.xyz;
    vec4 qa = imageLoad(u_bodyState, tc(i, 1, 6));
    vec4 s0a = imageLoad(u_bodyStatic, tc(i, 0, 4));
    vec4 spa = imageLoad(u_bodyStatic, tc(i, 1, 4));
    vec3 iiA = s0a.xyz;
    float ma = s0a.w;
    int ta = int(s2a.x + 0.5);
    int chainA = int(round(spa.w));
    float rA = (ta == 0) ? (min(spa.x, spa.z) + ma) : (spa.x + ma);
    float hhA = (ta == 2) ? 0.0 : ((ta == 1) ? spa.y : max(spa.y + ma - rA, 0.0));
    vec3 axA = qRot(qa, vec3(0.0, 1.0, 0.0)) * hhA;
    vec3 p1 = pa - axA;
    vec3 q1 = pa + axA;

    vec4 ignMeta = imageLoad(u_bodyIgnore, tc(i, 0, 1));
    int ignOff = int(ignMeta.x + 0.5);
    int ignCnt = int(ignMeta.y + 0.5);

    vec3 sumDp = vec3(0.0);
    vec3 sumDth = vec3(0.0);
    float hitCount = 0.0;
    float splitSum = 0.0;

#ifdef RBS_CONTACT_GRID
    ivec3 origin = ivec3(floor(pa * u_gridScale - vec3(0.5)));
    int slot = 0;
    uint link = 0u;
    while (slot < 8 || link != 0u) {
        if (link == 0u) {
            ivec3 offset = ivec3(slot & 1, (slot >> 1) & 1, slot >> 2);
            link = imageLoad(u_grid, gridHead(origin + offset, colA)).x;
            ++slot;
            if (link == 0u) continue;
        }
        int j = int(link) - 1;
        link = imageLoad(u_grid, gridLink(j)).x;
#else
    for (int j = 0; j < u_count; ++j) {
#endif
        if (j == i) continue;
        vec4 s2b = imageLoad(u_bodyStatic, tc(j, 2, 4));
        uint colB = uint(max(s2b.z, 0.0) + 0.5);
        if ((colA & colB) == 0u) continue;
        vec4 pmb = imageLoad(u_bodyState, tc(j, 0, 6));
        float imb = pmb.w;
        vec3 dc = pa - pmb.xyz;
        float bound = s2a.y + s2b.y;
        if (imb <= 0.0 || dot(dc, dc) >= bound * bound) continue;
        vec4 spb = imageLoad(u_bodyStatic, tc(j, 1, 4));
        int chainB = int(round(spb.w));
        if (chainA < 0 || chainB < 0 || chainA == chainB) continue;
        vec4 s0b = imageLoad(u_bodyStatic, tc(j, 0, 4));
        float mb = s0b.w;
        int tb = int(s2b.x + 0.5);
        float rB = (tb == 0) ? (min(spb.x, spb.z) + mb) : (spb.x + mb);
        float hhB = (tb == 2) ? 0.0 : ((tb == 1) ? spb.y : max(spb.y + mb - rB, 0.0));

        bool ignored = false;
        for (int k = 0; k < ignCnt; ++k) {
            int bid = int(imageLoad(u_bodyIgnore, tc(ignOff + k, 0, 1)).x + 0.5);
            if (bid == j) { ignored = true; break; }
        }
        if (ignored) continue;

        vec4 qb = imageLoad(u_bodyState, tc(j, 1, 6));
        vec3 axB = qRot(qb, vec3(0.0, 1.0, 0.0)) * hhB;
        vec3 c1, c2;
        closestPtsSegSeg(p1, q1, pmb.xyz - axB, pmb.xyz + axB, c1, c2);
        vec3 dVec = c1 - c2;
        float rs = rA + rB;
        float d2 = dot(dVec, dVec);
        if (d2 >= rs * rs) continue;

        float dist = sqrt(max(d2, 0.0));
        vec3 n = dist > 1e-6 ? (dVec / dist) : vec3(i < j ? 1.0 : -1.0, 0.0, 0.0);
        float depth = rs - dist;
        vec3 ptA = c1 - n * rA;
        vec3 ptB = c2 + n * rB;
        vec3 rArmA = ptA - pa;
        vec3 rArmB = ptB - pmb.xyz;
        vec3 rxnA = cross(rArmA, n);
        vec3 rxnB = cross(rArmB, n);
        float wA = ima + dot(rxnA, applyInvI(qa, iiA, rxnA));
        float wB = imb + dot(rxnB, applyInvI(qb, s0b.xyz, rxnB));
        float wSum = wA + wB;
        if (wSum > 1e-12) {
            float effD = (depth <= 0.002) ? depth : (0.002 + min((depth - 0.002) * 0.35, 0.006));
            vec3 imp = n * (effD / wSum);
            sumDp += imp * ima;
            sumDth += applyInvI(qa, iiA, cross(rArmA, imp));
            hitCount += 1.0;
            vec3 prevDelta = imageLoad(u_bodyState, tc(i, 2, 6)).xyz - imageLoad(u_bodyState, tc(j, 2, 6)).xyz;
            float closing = dot(prevDelta - dc, n);
            splitSum += 1.0 - clamp(closing / max(effD, 1e-12), 0.0, 1.0);
        }
    }

    imageStore(u_bodyDelta, tc(i, 0, 2), vec4(sumDp, hitCount));
    imageStore(u_bodyDelta, tc(i, 1, 2), vec4(sumDth, splitSum));
}
"""

_GLSL_APPLY_BODY_CONTACTS = _GLSL_COMMON + """
void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= u_count) return;
    vec4 d0 = imageLoad(u_bodyDelta, tc(i, 0, 2));
    float hitCount = d0.w;
    if (hitCount <= 0.5) return;
    vec4 d1 = imageLoad(u_bodyDelta, tc(i, 1, 2));
    float splitFrac = d1.w / hitCount;
    float scale = (hitCount <= 1.5) ? 0.90 : min(1.0, 1.15 / hitCount);
    vec3 dp = d0.xyz * scale;
    vec3 dth = d1.xyz * scale;

    vec4 pma = imageLoad(u_bodyState, tc(i, 0, 6));
    vec4 qa = imageLoad(u_bodyState, tc(i, 1, 6));
    pma.xyz += dp;
    qa = qApplyAng(qa, dth);
    imageStore(u_bodyState, tc(i, 0, 6), pma);
    imageStore(u_bodyState, tc(i, 1, 6), qa);

    if (splitFrac > 0.0) {
        vec4 pp = imageLoad(u_bodyState, tc(i, 2, 6));
        vec4 pr = imageLoad(u_bodyState, tc(i, 3, 6));
        pp.xyz += dp * splitFrac;
        pr = qApplyAng(pr, dth * splitFrac);
        imageStore(u_bodyState, tc(i, 2, 6), pp);
        imageStore(u_bodyState, tc(i, 3, 6), pr);
    }
}
"""

_GLSL_VELOCITY = _GLSL_COMMON + """
void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= u_count) return;
    vec4 pm = imageLoad(u_bodyState, tc(i, 0, 6));
    vec4 rot = imageLoad(u_bodyState, tc(i, 1, 6));
    float invM = pm.w;
    if (invM <= 0.0) {
        imageStore(u_poseOut, tc(i, 0, 2), pm);
        imageStore(u_poseOut, tc(i, 1, 2), rot);
        return;
    }

    vec4 prevP = imageLoad(u_bodyState, tc(i, 2, 6));
    vec4 prevR = imageLoad(u_bodyState, tc(i, 3, 6));
    vec4 vd = imageLoad(u_bodyState, tc(i, 4, 6));
    vec4 wd = imageLoad(u_bodyState, tc(i, 5, 6));

    if (any(isnan(pm.xyz)) || any(isinf(pm.xyz)) || any(isnan(rot)) || any(isinf(rot))) {
        pm.xyz = prevP.xyz;
        rot = qNorm(prevR);
        imageStore(u_bodyState, tc(i, 0, 6), pm);
        imageStore(u_bodyState, tc(i, 1, 6), rot);
        imageStore(u_bodyState, tc(i, 4, 6), vec4(0.0, 0.0, 0.0, vd.w));
        imageStore(u_bodyState, tc(i, 5, 6), vec4(0.0, 0.0, 0.0, wd.w));
        imageStore(u_poseOut, tc(i, 0, 2), pm);
        imageStore(u_poseOut, tc(i, 1, 2), rot);
        return;
    }

    float invDt = 1.0 / max(u_dt, 1e-6);
    vec3 v = (pm.xyz - prevP.xyz) * invDt;
    vec4 dq = qMul(rot, qConj(prevR));
    float sgn = dq.w >= 0.0 ? 1.0 : -1.0;
    vec3 w = (2.0 * invDt * sgn) * dq.xyz;

    vec4 accN = imageLoad(u_contactAccum, tc(i, 0, 3));
    float tlam = accN.w;
    if (tlam > 1e-7) {
        float nl = length(accN.xyz);
        if (nl > 1e-7) {
            vec3 n = accN.xyz / nl;
            vec4 accSV = imageLoad(u_contactAccum, tc(i, 1, 3));
            vec3 sv = accSV.xyz / tlam;
            vec3 rArm = imageLoad(u_contactAccum, tc(i, 2, 3)).xyz / tlam;
            float fd = accSV.w;
            vec3 vc = v + cross(w, rArm) - sv;
            vec3 vt = vc - n * dot(vc, n);
            float vtl = length(vt);
            if (vtl > 1e-6 && fd > 0.0) {
                vec3 td = vt / vtl;
                vec3 rxt = cross(rArm, td);
                vec3 invI = imageLoad(u_bodyStatic, tc(i, 0, 4)).xyz;
                float wt = invM + dot(rxt, applyInvI(rot, invI, rxt));
                if (wt > 1e-12) {
                    float jStop = vtl / wt;
                    float jNorm = tlam * invDt;
                    float jMag = jStop <= (fd * u_staticFricRatio * jNorm) ? jStop : min(jStop, fd * jNorm);
                    vec3 jt = -td * jMag;
                    v += jt * invM;
                    w += applyInvI(rot, invI, cross(rArm, jt));
                }
            }
        }
    }

    float dLin = clamp(vd.w * u_dampScale, 0.0, 0.9999);
    float dAng = clamp(wd.w * u_dampScale, 0.0, 0.9999);
    v *= pow(max(1.0 - dLin, 1e-4), u_dt);
    w *= pow(max(1.0 - dAng, 1e-4), u_dt);

    float vs = length(v);
    if (vs > u_maxLin) v *= u_maxLin / vs;
    float ws = length(w);
    if (ws > u_maxAng) w *= u_maxAng / ws;

    imageStore(u_bodyState, tc(i, 4, 6), vec4(v, vd.w));
    imageStore(u_bodyState, tc(i, 5, 6), vec4(w, wd.w));
    imageStore(u_poseOut, tc(i, 0, 2), pm);
    imageStore(u_poseOut, tc(i, 1, 2), rot);
}
"""

_GLSL_JOINT_DAMP = _GLSL_COMMON + """
void main() {
    int local = int(gl_GlobalInvocationID.x);
    if (local >= u_batchCount) return;
    int jIdx = u_batchOffset + local;

    vec4 j5 = imageLoad(u_joints, tc(jIdx, 5, 7));
    vec4 j6 = imageLoad(u_joints, tc(jIdx, 6, 7));
    float ld = clamp(j5.w * u_dampScale, 0.0, 1.0);
    float ad = clamp(j6.w * u_dampScale, 0.0, 1.0);
    if (ld <= 1e-5 && ad <= 1e-5) return;

    vec4 j0 = imageLoad(u_joints, tc(jIdx, 0, 7));
    int ia = int(j0.x + 0.5);
    int ib = int(j0.y + 0.5);
    float ima = imageLoad(u_bodyState, tc(ia, 0, 6)).w;
    float imb = imageLoad(u_bodyState, tc(ib, 0, 6)).w;
    if (ima <= 0.0 && imb <= 0.0) return;

    vec4 qa = imageLoad(u_bodyState, tc(ia, 1, 6));
    vec4 qb = imageLoad(u_bodyState, tc(ib, 1, 6));
    vec3 iia = imageLoad(u_bodyStatic, tc(ia, 0, 4)).xyz;
    vec3 iib = imageLoad(u_bodyStatic, tc(ib, 0, 4)).xyz;

    vec4 vda = imageLoad(u_bodyState, tc(ia, 4, 6));
    vec4 wda = imageLoad(u_bodyState, tc(ia, 5, 6));
    vec4 vdb = imageLoad(u_bodyState, tc(ib, 4, 6));
    vec4 wdb = imageLoad(u_bodyState, tc(ib, 5, 6));

    vec3 va = ima > 0.0 ? vda.xyz : vec3(0.0);
    vec3 wa = ima > 0.0 ? wda.xyz : vec3(0.0);
    vec3 vb = imb > 0.0 ? vdb.xyz : vec3(0.0);
    vec3 wb = imb > 0.0 ? wdb.xyz : vec3(0.0);

    if (ld > 1e-5) {
        vec3 ra = qRot(qa, imageLoad(u_joints, tc(jIdx, 1, 7)).xyz);
        vec3 rb = qRot(qb, imageLoad(u_joints, tc(jIdx, 2, 7)).xyz);
        vec3 vr = (vb + cross(wb, rb)) - (va + cross(wa, ra));
        float sp = length(vr);
        if (sp > 1e-5) {
            vec3 n = vr / sp;
            vec3 rxna = cross(ra, n); vec3 rxnb = cross(rb, n);
            float ws = (ima > 0.0 ? (ima + dot(rxna, applyInvI(qa, iia, rxna))) : 0.0)
                     + (imb > 0.0 ? (imb + dot(rxnb, applyInvI(qb, iib, rxnb))) : 0.0);
            if (ws > 1e-12) {
                vec3 imp = n * (sp * min(ld * 0.35, 0.85) / ws);
                if (ima > 0.0) { va += imp * ima; wa += applyInvI(qa, iia, cross(ra, imp)); }
                if (imb > 0.0) { vb -= imp * imb; wb -= applyInvI(qb, iib, cross(rb, imp)); }
            }
        }
    }
    if (ad > 1e-5) {
        vec3 wr = wb - wa;
        float wsp = length(wr);
        if (wsp > 1e-5) {
            vec3 n = wr / wsp;
            float ws = (ima > 0.0 ? dot(n, applyInvI(qa, iia, n)) : 0.0)
                     + (imb > 0.0 ? dot(n, applyInvI(qb, iib, n)) : 0.0);
            if (ws > 1e-12) {
                vec3 imp = n * (wsp * min(ad * 0.25, 0.75) / ws);
                if (ima > 0.0) wa += applyInvI(qa, iia, imp);
                if (imb > 0.0) wb -= applyInvI(qb, iib, imp);
            }
        }
    }

    if (ima > 0.0) {
        imageStore(u_bodyState, tc(ia, 4, 6), vec4(va, vda.w));
        imageStore(u_bodyState, tc(ia, 5, 6), vec4(wa, wda.w));
    }
    if (imb > 0.0) {
        imageStore(u_bodyState, tc(ib, 4, 6), vec4(vb, vdb.w));
        imageStore(u_bodyState, tc(ib, 5, 6), vec4(wb, wdb.w));
    }
}
"""


# ---------------------------------------------------------------------------
# Blender-dependent GPU Compute Engine, Viewport Overlay & Operators
# ---------------------------------------------------------------------------

try:
    import bpy
    import gpu
    from mathutils import Matrix, Quaternion, Vector
except ImportError:
    bpy = None
    gpu = None
    Matrix = None
    Quaternion = None
    Vector = None


_GPU_SHADERS_CACHE = None
_OVERLAY_SHADER_CACHE = None
_OVERLAY_SHADER_FAILED = False
_ACTIVE_SESSION = None
_DRAW_HANDLE = None
_SUPPRESS_BACKEND_CB = False
_IN_FRAME_HANDLER = False
_LIVE_DRAG_TIMER_ACTIVE = False


def dispose_gpu_caches():
    """Release cached GPU shader objects cleanly (prevents exit memory warnings)."""
    global _GPU_SHADERS_CACHE, _OVERLAY_SHADER_CACHE, _OVERLAY_SHADER_FAILED
    _GPU_SHADERS_CACHE = None
    _OVERLAY_SHADER_CACHE = None
    _OVERLAY_SHADER_FAILED = False


def _compile_overlay_shader():
    """Zero-readback line shader reading solved world positions directly from ``tex_pose_out``."""
    global _OVERLAY_SHADER_CACHE, _OVERLAY_SHADER_FAILED
    if _OVERLAY_SHADER_CACHE is not None:
        return _OVERLAY_SHADER_CACHE
    if _OVERLAY_SHADER_FAILED or gpu is None:
        return None
    try:
        info = gpu.types.GPUShaderCreateInfo()
        info.vertex_in(0, "FLOAT", "in_body_id")
        info.sampler(0, "FLOAT_2D", "u_poseOut")
        info.push_constant("MAT4", "u_mvp")
        info.push_constant("VEC4", "u_color")
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(
            "void main() {\n"
            "    int id = int(in_body_id + 0.5);\n"
            "    int lin = id * 2;\n"
            "    vec3 p = texelFetch(u_poseOut, ivec2(lin & 1023, lin >> 10), 0).xyz;\n"
            "    gl_Position = u_mvp * vec4(p, 1.0);\n"
            "}\n"
        )
        info.fragment_source(
            "void main() {\n"
            "    fragColor = u_color;\n"
            "}\n"
        )
        _OVERLAY_SHADER_CACHE = gpu.shader.create_from_info(info)
        return _OVERLAY_SHADER_CACHE
    except Exception:
        _OVERLAY_SHADER_FAILED = True
        return None


def _ensure_gpu_context():
    if gpu is None:
        return False
    try:
        if hasattr(gpu, "init") and getattr(bpy.app, "background", False):
            try:
                gpu.init()
            except Exception:
                pass
        return bool(
            gpu.capabilities.compute_shader_support_get()
            and gpu.capabilities.shader_image_load_store_support_get()
        )
    except Exception:
        return False


def _compile_gpu_shaders():
    global _GPU_SHADERS_CACHE
    if _GPU_SHADERS_CACHE is not None:
        return _GPU_SHADERS_CACHE

    def _build(images, push_consts, source):
        info = gpu.types.GPUShaderCreateInfo()
        info.local_group_size(64, 1, 1)
        for slot, name, quals in images:
            info.image(slot, "RGBA32F", "FLOAT_2D", name, qualifiers=quals)
        for ptype, pname in push_consts:
            info.push_constant(ptype, pname)
        info.compute_source(source)
        return gpu.shader.create_from_info(info)

    rw = {"READ", "WRITE"}
    ro = {"READ"}
    wo = {"WRITE"}

    _GPU_SHADERS_CACHE = {
        "predict": _build(
            [(0, "u_bodyState", rw), (1, "u_bodyStatic", ro), (2, "u_kinTarget", ro), (3, "u_contactAccum", wo)],
            [("INT", "u_count"), ("FLOAT", "u_dt"), ("FLOAT", "u_alpha"), ("VEC4", "u_gravity"), ("INT", "u_enableGyro")],
            _GLSL_PREDICT,
        ),
        "reset_lambda": _build(
            [(0, "u_jointLambda", wo)],
            [("INT", "u_count")],
            _GLSL_RESET_LAMBDA,
        ),
        "solve_joints": _build(
            [(0, "u_bodyState", rw), (1, "u_bodyStatic", ro), (2, "u_joints", ro), (3, "u_jointLambda", rw), (4, "u_contactAccum", ro)],
            [("INT", "u_batchOffset"), ("INT", "u_batchCount"), ("FLOAT", "u_dt"), ("FLOAT", "u_stiffScale"), ("INT", "u_postContact")],
            _GLSL_SOLVE_JOINTS,
        ),
        "solve_contacts": _build(
            [(0, "u_bodyState", rw), (1, "u_bodyStatic", ro), (2, "u_colliders", ro), (3, "u_contactAccum", rw)],
            [
                ("INT", "u_count"), ("INT", "u_colliderCount"), ("FLOAT", "u_alpha"), ("FLOAT", "u_frameDt"),
                ("INT", "u_groundEnabled"), ("FLOAT", "u_groundZ"), ("INT", "u_boxManifold"), ("FLOAT", "u_dt"),
            ],
            _GLSL_SOLVE_CONTACTS,
        ),
        "solve_body_contacts": _build(
            [(0, "u_bodyState", ro), (1, "u_bodyStatic", ro), (2, "u_bodyIgnore", ro), (3, "u_bodyDelta", wo)],
            [("INT", "u_count")],
            _GLSL_SOLVE_BODY_CONTACTS,
        ),
        "apply_body_contacts": _build(
            [(0, "u_bodyState", rw), (1, "u_bodyDelta", ro)],
            [("INT", "u_count")],
            _GLSL_APPLY_BODY_CONTACTS,
        ),
        "velocity": _build(
            [(0, "u_bodyState", rw), (1, "u_bodyStatic", ro), (2, "u_contactAccum", ro), (3, "u_poseOut", wo)],
            [
                ("INT", "u_count"), ("FLOAT", "u_dt"), ("FLOAT", "u_dampScale"),
                ("FLOAT", "u_maxLin"), ("FLOAT", "u_maxAng"), ("FLOAT", "u_staticFricRatio"),
            ],
            _GLSL_VELOCITY,
        ),
        "joint_damp": _build(
            [(0, "u_bodyState", rw), (1, "u_bodyStatic", ro), (2, "u_joints", ro)],
            [("INT", "u_batchOffset"), ("INT", "u_batchCount"), ("FLOAT", "u_dampScale")],
            _GLSL_JOINT_DAMP,
        ),
    }
    return _GPU_SHADERS_CACHE


def _compile_contact_grid(shaders):
    """Keep the direct GPU scan available on backends without image atomics."""
    if "contact_grid" in shaders:
        return shaders["contact_grid"]

    def build(insert):
        info = gpu.types.GPUShaderCreateInfo()
        info.local_group_size(64, 1, 1)
        info.image(0, "RGBA32F", "FLOAT_2D", "u_bodyState", qualifiers={"READ"})
        info.image(1, "RGBA32F", "FLOAT_2D", "u_bodyStatic", qualifiers={"READ"})
        if not insert:
            info.define("RBS_CONTACT_GRID")
            info.image(2, "RGBA32F", "FLOAT_2D", "u_bodyIgnore", qualifiers={"READ"})
            info.image(3, "RGBA32F", "FLOAT_2D", "u_bodyDelta", qualifiers={"WRITE"})
        info.image(4, "R32UI", "UINT_2D", "u_grid", qualifiers={"READ", "WRITE"} if insert else {"READ"})
        info.push_constant("INT", "u_count")
        info.push_constant("INT", "u_gridMask")
        info.push_constant("FLOAT", "u_gridScale")
        info.push_constant("INT", "u_gridLayers")
        info.compute_source(_GLSL_BUILD_GRID if insert else _GLSL_SOLVE_BODY_CONTACTS)
        return gpu.shader.create_from_info(info)

    try:
        shaders["contact_grid"] = (build(True), build(False))
    except Exception as exc:
        print(f"[RBS] Contact grid unavailable, using direct GPU contacts: {exc}")
        shaders["contact_grid"] = None
    return shaders["contact_grid"]


def _make_tex(arr_vec4, count, stride_vec4):
    padded, h = _pad_to_tex(arr_vec4, count, stride_vec4)
    buf = gpu.types.Buffer("FLOAT", padded.size, padded.ravel())
    return gpu.types.GPUTexture((TEX_W, h), format="RGBA32F", data=buf)


def _make_body_static_tex(body_static, count):
    # Keep the public CPU layout intact. Pack the effective layer mask in z
    # and reuse y for the radius of the axial capsule used by body contacts.
    # This lets the GPU discard distant pairs without fetching inertia/shape.
    padded, h = _pad_to_tex(body_static, count, 4)
    rows = padded.reshape((-1, 4, 4))[:count]
    masks, bounds = _body_contact_bounds(rows)
    rows[:, 2, 2], rows[:, 2, 1] = masks, bounds
    buf = gpu.types.Buffer("FLOAT", padded.size, padded.ravel())
    # Only partition the grid by layer if each active body uses a single bit.
    # Multi-layer bodies share one grid with an exact mask test per candidate.
    grid_layers = 0 if np.any(masks & (masks - np.uint32(1))) else 0xFFFFF
    tex = gpu.types.GPUTexture((TEX_W, h), format="RGBA32F", data=buf)
    return tex, _contact_grid_scale(masks, bounds), grid_layers


def _make_tex_from_scratch(arr_vec4, count, stride_vec4, scratch):
    total = max(int(count), 1) * int(stride_vec4)
    src = np.asarray(arr_vec4, dtype=np.float32).reshape((-1, 4))
    n = min(len(src), total)
    flat = scratch.reshape((-1, 4))
    flat[:n] = src[:n]
    h = scratch.shape[0]
    buf = gpu.types.Buffer("FLOAT", scratch.size, scratch.ravel())
    return gpu.types.GPUTexture((TEX_W, h), format="RGBA32F", data=buf)


class BlenderGpuXpbdSolver:
    """Zero-dependency native Blender ``gpu.compute`` XPBD solver."""

    backend_name = "XPBD_GPU"

    def __init__(self, problem: XpbdProblemData):
        if not _ensure_gpu_context():
            raise RuntimeError("Blender GPU compute shaders unavailable in current context.")
        self.p = problem
        self.shaders = _compile_gpu_shaders()
        self.batches = list(problem.joint_batches)
        self.dist_batch_start = max(0, min(int(getattr(problem, "dist_batch_start", len(self.batches))), len(self.batches)))
        self.has_body_collisions = bool(getattr(problem, "has_body_collisions", False))
        self.gravity = (float(problem.gravity[0]), float(problem.gravity[1]), float(problem.gravity[2]), 0.0)

        nb = problem.body_count
        nc = max(problem.collider_count, 1)
        nj = max(problem.joint_count, 1)
        ign_arr = getattr(problem, "body_ignore", None)
        if ign_arr is None or len(ign_arr) == 0:
            ign_arr = np.zeros((max(nb, 1), 4), dtype=np.float32)

        self.tex_state = _make_tex(problem.body_state, nb, 6)
        self.tex_static, self.grid_scale, self.grid_layers = _make_body_static_tex(problem.body_static, nb)
        self.tex_grid = None
        self.grid_mask = 0
        self.tex_kin = _make_tex(problem.kin_target, nb, 4)
        self.tex_cols = _make_tex(problem.colliders, nc, 6)
        self.tex_joints = _make_tex(problem.joints, nj, 7)
        self.tex_lambda = _make_tex(np.zeros((nj, 4), dtype=np.float32), nj, 1)
        self.tex_contact = _make_tex(np.zeros((nb * 3, 4), dtype=np.float32), nb, 3)
        self.tex_body_ignore = _make_tex(ign_arr, max(len(ign_arr), 1), 1)
        self.tex_body_delta = _make_tex(np.zeros((nb * 2, 4), dtype=np.float32), nb, 2)
        self.tex_pose_out = _make_tex(_extract_pose_out(problem.body_state, nb), nb, 2)
        self._kin_pad, _kin_h = _pad_to_tex(problem.kin_target, nb, 4)
        self._col_pad, _col_h = _pad_to_tex(problem.colliders, nc, 6)
        self._last_kin = problem.kin_target.copy()
        self._last_cols = problem.colliders.copy()
        self.upload_count = 0

    def update_kinematics(self, kin_target_vec4, colliders_vec4=None):
        if self._last_kin is None or not np.array_equal(kin_target_vec4, self._last_kin):
            self.tex_kin = _make_tex_from_scratch(kin_target_vec4, self.p.body_count, 4, self._kin_pad)
            self._last_kin[:] = kin_target_vec4
            self.upload_count += 1
        if colliders_vec4 is not None and self.p.collider_count > 0:
            if self._last_cols is None or not np.array_equal(colliders_vec4, self._last_cols):
                self.tex_cols = _make_tex_from_scratch(
                    colliders_vec4, max(self.p.collider_count, 1), 6, self._col_pad
                )
                self._last_cols[:] = colliders_vec4
                self.upload_count += 1

    def reset_state(self, body_state_vec4):
        nb = self.p.body_count
        self.tex_state = _make_tex(body_state_vec4, nb, 6)
        self.tex_pose_out = _make_tex(_extract_pose_out(body_state_vec4, nb), nb, 2)

    def read_state(self):
        raw = np.asarray(self.tex_state.read(), dtype=np.float32).reshape((-1, 4))
        return raw[: self.p.body_count * 6].copy()

    def update_static_and_joints(self, body_static_vec4, joints_vec4, joint_batches, dist_batch_start=None, has_body_collisions=None):
        self.tex_static, self.grid_scale, self.grid_layers = _make_body_static_tex(body_static_vec4, self.p.body_count)
        self.tex_joints = _make_tex(joints_vec4, max(self.p.joint_count, 1), 7)
        self.batches = list(joint_batches)
        if dist_batch_start is not None:
            self.dist_batch_start = max(0, min(int(dist_batch_start), len(self.batches)))
        else:
            self.dist_batch_start = min(self.dist_batch_start, len(self.batches))
        if has_body_collisions is not None:
            self.has_body_collisions = bool(has_body_collisions)

    def step(
        self,
        frame_dt,
        substeps=10,
        constraint_iters=1,
        stiffness_scale=1.0,
        damping_scale=1.0,
        joint_damping=True,
        gyroscopic=True,
        box_manifold=True,
        ground_enabled=False,
        ground_z=0.0,
        max_lin=25.0,
        max_ang=40.0,
        static_fric_ratio=1.25,
        body_collisions=True,
    ):
        nb = self.p.body_count
        nj = self.p.joint_count
        nc = self.p.collider_count
        steps = max(int(substeps), 1)
        iters = max(int(constraint_iters), 1)
        dt = max(float(frame_dt), 1e-6) / steps
        grp_b = (nb + 63) // 64
        grp_j = (nj + 63) // 64

        sh_pred = self.shaders["predict"]
        sh_rlam = self.shaders["reset_lambda"]
        sh_jnt = self.shaders["solve_joints"]
        sh_col = self.shaders["solve_contacts"]
        grid = None
        if body_collisions and self.has_body_collisions and nb >= _GPU_GRID_MIN_BODIES and self.grid_scale:
            grid = _compile_contact_grid(self.shaders)
            if grid and self.tex_grid is None:
                heads = 1 << (nb * 4 - 1).bit_length()
                self.grid_mask = heads - 1
                try:
                    self.tex_grid = gpu.types.GPUTexture((TEX_W, _tex_height(heads + nb, 1)), format="R32UI")
                    self.tex_grid.clear(format="UINT", value=(0,))
                except Exception as exc:
                    print(f"[RBS] Contact grid allocation failed, using direct GPU contacts: {exc}")
                    self.tex_grid = None
                    self.grid_scale = 0.0
                    grid = None
        sh_bcol = grid[1] if grid else self.shaders["solve_body_contacts"]
        sh_bapp = self.shaders["apply_body_contacts"]
        sh_vel = self.shaders["velocity"]
        sh_jd = self.shaders["joint_damp"]

        chain_batches = self.batches[: self.dist_batch_start]
        dist_batches = self.batches[self.dist_batch_start :]

        def _dispatch_joint_batches(batch_list, post_contact):
            if not batch_list:
                return
            sh_jnt.bind()
            sh_jnt.image("u_bodyState", self.tex_state)
            sh_jnt.image("u_bodyStatic", self.tex_static)
            sh_jnt.image("u_joints", self.tex_joints)
            sh_jnt.image("u_jointLambda", self.tex_lambda)
            sh_jnt.image("u_contactAccum", self.tex_contact)
            sh_jnt.uniform_float("u_dt", dt)
            sh_jnt.uniform_float("u_stiffScale", float(stiffness_scale))
            sh_jnt.uniform_int("u_postContact", 1 if post_contact else 0)
            for _c, off, cnt in batch_list:
                if cnt <= 0:
                    continue
                sh_jnt.uniform_int("u_batchOffset", off)
                sh_jnt.uniform_int("u_batchCount", cnt)
                gpu.compute.dispatch(sh_jnt, (cnt + 63) // 64, 1, 1)

        def _dispatch_contacts():
            if nc == 0 and not ground_enabled:
                return
            sh_col.bind()
            sh_col.image("u_bodyState", self.tex_state)
            sh_col.image("u_bodyStatic", self.tex_static)
            sh_col.image("u_colliders", self.tex_cols)
            sh_col.image("u_contactAccum", self.tex_contact)
            sh_col.uniform_int("u_count", nb)
            sh_col.uniform_int("u_colliderCount", nc)
            sh_col.uniform_float("u_alpha", alpha)
            sh_col.uniform_float("u_frameDt", max(float(frame_dt), 1e-5))
            sh_col.uniform_float("u_dt", dt)
            sh_col.uniform_int("u_groundEnabled", 1 if ground_enabled else 0)
            sh_col.uniform_float("u_groundZ", float(ground_z))
            sh_col.uniform_int("u_boxManifold", 1 if box_manifold else 0)
            gpu.compute.dispatch(sh_col, grp_b, 1, 1)

        def _dispatch_body_contacts():
            # The preceding joints and proxy contacts can move a body to a new
            # cell. Always rebuild from this Jacobi pass's exact pose snapshot.
            if grid:
                self.tex_grid.clear(format="UINT", value=(0,))
                insert = grid[0]
                insert.bind()
                insert.image("u_bodyState", self.tex_state)
                insert.image("u_bodyStatic", self.tex_static)
                insert.image("u_grid", self.tex_grid)
                insert.uniform_int("u_count", nb)
                insert.uniform_int("u_gridMask", self.grid_mask)
                insert.uniform_float("u_gridScale", self.grid_scale)
                insert.uniform_int("u_gridLayers", self.grid_layers)
                gpu.compute.dispatch(insert, grp_b, 1, 1)

            sh_bcol.bind()
            if grid:
                sh_bcol.image("u_grid", self.tex_grid)
                sh_bcol.uniform_int("u_gridMask", self.grid_mask)
                sh_bcol.uniform_float("u_gridScale", self.grid_scale)
                sh_bcol.uniform_int("u_gridLayers", self.grid_layers)
            sh_bcol.image("u_bodyState", self.tex_state)
            sh_bcol.image("u_bodyStatic", self.tex_static)
            sh_bcol.image("u_bodyIgnore", self.tex_body_ignore)
            sh_bcol.image("u_bodyDelta", self.tex_body_delta)
            sh_bcol.uniform_int("u_count", nb)
            gpu.compute.dispatch(sh_bcol, grp_b, 1, 1)

            sh_bapp.bind()
            sh_bapp.image("u_bodyState", self.tex_state)
            sh_bapp.image("u_bodyDelta", self.tex_body_delta)
            sh_bapp.uniform_int("u_count", nb)
            gpu.compute.dispatch(sh_bapp, grp_b, 1, 1)

        for s in range(steps):
            alpha = (s + 1) / float(steps)

            sh_pred.bind()
            sh_pred.image("u_bodyState", self.tex_state)
            sh_pred.image("u_bodyStatic", self.tex_static)
            sh_pred.image("u_kinTarget", self.tex_kin)
            sh_pred.image("u_contactAccum", self.tex_contact)
            sh_pred.uniform_int("u_count", nb)
            sh_pred.uniform_float("u_dt", dt)
            sh_pred.uniform_float("u_alpha", alpha)
            sh_pred.uniform_float("u_gravity", self.gravity)
            sh_pred.uniform_int("u_enableGyro", 1 if gyroscopic else 0)
            gpu.compute.dispatch(sh_pred, grp_b, 1, 1)

            if nj > 0:
                sh_rlam.bind()
                sh_rlam.image("u_jointLambda", self.tex_lambda)
                sh_rlam.uniform_int("u_count", nj)
                gpu.compute.dispatch(sh_rlam, grp_j, 1, 1)

            for _it in range(iters):
                _dispatch_joint_batches(self.batches, False)
                _dispatch_contacts()
                if body_collisions and self.has_body_collisions:
                    _dispatch_body_contacts()

            if dist_batches:
                _dispatch_joint_batches(dist_batches, True)
                _dispatch_joint_batches(chain_batches, False)
                _dispatch_contacts()
                _dispatch_joint_batches(dist_batches, True)
                if body_collisions and self.has_body_collisions:
                    _dispatch_body_contacts()
                _dispatch_contacts()

            sh_vel.bind()
            sh_vel.image("u_bodyState", self.tex_state)
            sh_vel.image("u_bodyStatic", self.tex_static)
            sh_vel.image("u_contactAccum", self.tex_contact)
            sh_vel.image("u_poseOut", self.tex_pose_out)
            sh_vel.uniform_int("u_count", nb)
            sh_vel.uniform_float("u_dt", dt)
            sh_vel.uniform_float("u_dampScale", float(damping_scale))
            sh_vel.uniform_float("u_maxLin", float(max_lin))
            sh_vel.uniform_float("u_maxAng", float(max_ang))
            sh_vel.uniform_float("u_staticFricRatio", float(static_fric_ratio))
            gpu.compute.dispatch(sh_vel, grp_b, 1, 1)

            if joint_damping and chain_batches:
                sh_jd.bind()
                sh_jd.image("u_bodyState", self.tex_state)
                sh_jd.image("u_bodyStatic", self.tex_static)
                sh_jd.image("u_joints", self.tex_joints)
                sh_jd.uniform_float("u_dampScale", float(damping_scale))
                for _c, off, cnt in chain_batches:
                    if cnt <= 0:
                        continue
                    sh_jd.uniform_int("u_batchOffset", off)
                    sh_jd.uniform_int("u_batchCount", cnt)
                    gpu.compute.dispatch(sh_jd, (cnt + 63) // 64, 1, 1)

    def read_poses(self):
        tex_buf = self.tex_pose_out.read()
        try:
            raw = np.frombuffer(memoryview(tex_buf), dtype=np.float32).reshape((-1, 4))
        except (TypeError, BufferError):
            raw = np.asarray(tex_buf, dtype=np.float32).reshape((-1, 4))
        nb = self.p.body_count
        pairs = raw[: nb * 2].reshape((nb, 2, 4))
        return pairs[:, 0, :3].copy(), pairs[:, 1, :].copy()

    def dispose(self):
        self.tex_state = None
        self.tex_static = None
        self.tex_kin = None
        self.tex_cols = None
        self.tex_joints = None
        self.tex_lambda = None
        self.tex_contact = None
        self.tex_body_ignore = None
        self.tex_body_delta = None
        self.tex_grid = None
        self.tex_pose_out = None
        self._kin_pad = None
        self._col_pad = None
        self._last_kin = None
        self._last_cols = None


def create_xpbd_solver(problem: XpbdProblemData, prefer_gpu=True):
    """Instantiate GPU Compute solver when supported, else NumPy reference."""
    if prefer_gpu and gpu is not None and _ensure_gpu_context():
        try:
            return BlenderGpuXpbdSolver(problem)
        except Exception:
            pass
    return NumpyXpbdSolver(problem)


def _has_chain_contacts(chain_masks, ignore_adj):
    """Index by active layer and chain. A lone chain needs no all-pairs pass."""
    by_layer = {}
    for i, (chain, mask) in enumerate(chain_masks):
        while mask:
            bit = mask & -mask
            mask ^= bit
            groups = by_layer.setdefault(bit, {})
            for other_chain, ids in groups.items():
                if other_chain != chain and any(j not in ignore_adj[i] for j in ids):
                    return True
            groups.setdefault(chain, []).append(i)
    return False


def _pack_colliders(colliders, bones):
    nc = len(colliders)
    shape_map = {"BOX": SHAPE_BOX, "CAPSULE": SHAPE_CAPSULE, "SPHERE": SHAPE_SPHERE}
    col_arr = np.zeros((max(nc, 1) * 6, 4), dtype=np.float32)
    for i, c in enumerate(colliders):
        pos = np.array(c.get("initialPosWorld", (0, 0, 0)), dtype=np.float32)
        rot = _q_norm(_wxyz_to_xyzw(c.get("initialRotWorld", (1, 0, 0, 0))))
        sh = c.get("shape", {})
        st = shape_map.get(sh.get("type", "CAPSULE"), SHAPE_CAPSULE)
        he = sh.get("halfExtents", (0.1, 0.1, 0.1))
        r = max(float(sh.get("radius", 0.1)), 0.0005)
        ch = max(float(sh.get("cylinderHeight", 0.0)), 0.0)
        bone_idx = int(c.get("boneIndex", -1))
        # Pre-kind exports used the RBS_COLLIDER_ prefix for generated proxies.
        kind = c.get("kind")
        proxy = kind == "COLLIDER" or (not kind and str(c.get("name", "")).startswith("RBS_COLLIDER_"))
        valid = (proxy and bone_idx >= 0 and (bones is None or bone_idx < len(bones))
                 and c.get("followMode", "BONE") in {"BONE", "STATIC_SIMULATED_BONE", "STATIC_IK"})
        mask = int(c.get("collisionLayerMask", 0)) & 0xFFFFF if valid else 0
        sp = (r, 0.0, 0.0, 0.0) if st == SHAPE_SPHERE else ((r, ch * 0.5, 0.0, 0.0) if st == SHAPE_CAPSULE else (float(he[0]), float(he[1]), float(he[2]), 0.0))
        cb = i * 6
        col_arr[cb + 0] = (pos[0], pos[1], pos[2], float(st))
        col_arr[cb + 1] = rot
        col_arr[cb + 2] = (pos[0], pos[1], pos[2], float(sh.get("margin", 0.0)))
        col_arr[cb + 3] = rot
        col_arr[cb + 4] = sp
        # Zero means unbound. A chain segment never pushes against its own proxy.
        col_arr[cb + 5] = (float(c.get("friction", 0.7)), float(c.get("restitution", 0.0)), mask, bone_idx + 1 if valid else 0)
    return col_arr


def build_problem_from_rbsb(payload, lin_stiff_scale=1.0, ang_stiff_scale=0.005, damp_scale=1.0, inertia_inflation=0.25):
    """Build ``XpbdProblemData`` directly from a ``.rbsb`` dict (exact Unity parity)."""
    bodies = payload.get("bodies", [])
    colliders = payload.get("colliders", [])
    joints = payload.get("joints", [])
    nb = len(bodies)
    nc = len(colliders)
    nj = len(joints)

    state = np.zeros((max(nb, 1) * 6, 4), dtype=np.float32)
    static = np.zeros((max(nb, 1) * 4, 4), dtype=np.float32)
    kin = np.zeros((max(nb, 1) * 4, 4), dtype=np.float32)
    shape_map = {"BOX": SHAPE_BOX, "CAPSULE": SHAPE_CAPSULE, "SPHERE": SHAPE_SPHERE}
    bones = payload.get("skeleton", {}).get("bones")
    chains = payload.get("chains")
    chain_masks = []

    for i, b in enumerate(bodies):
        is_dyn = b.get("motionType") == "DYNAMIC"
        mass = max(float(b.get("mass", 0.5)), 1e-4) if is_dyn else 0.0
        inv_m = (1.0 / mass) if is_dyn else 0.0
        pos = np.array(b.get("initialPosWorld", (0, 0, 0)), dtype=np.float32)
        rot = _q_norm(_wxyz_to_xyzw(b.get("initialRotWorld", (1, 0, 0, 0))))
        sh = b.get("shape", {})
        st = shape_map.get(sh.get("type", "BOX"), SHAPE_BOX)
        he = sh.get("halfExtents", (0.01, 0.01, 0.01))
        r = max(float(sh.get("radius", 0.01)), 0.0005)
        ch = max(float(sh.get("cylinderHeight", 0.0)), 0.0)
        if not is_dyn:
            inv_i = (0.0, 0.0, 0.0)
        elif st == SHAPE_SPHERE:
            inv_i = compute_sphere_inv_inertia(mass, r)
        elif st == SHAPE_CAPSULE:
            inv_i = compute_capsule_inv_inertia_y(mass, r, ch, inertia_inflation)
        else:
            inv_i = compute_box_inv_inertia(mass, float(he[0]), float(he[1]), float(he[2]), inertia_inflation)

        c_idx = int(b.get("chainIndex", -1))
        bone_idx = int(b.get("boneIndex", -1))
        # Preserve body indices for constraints, but never turn an anchor,
        # vanilla rigid body or orphan into a colliding chain member.
        valid = (is_dyn and b.get("kind", "BODY") == "BODY" and c_idx >= 0
                 and (chains is None or c_idx < len(chains))
                 and (bones is None or 0 <= bone_idx < len(bones)))
        layer = int(b.get("collisionLayerMask", 0)) & 0xFFFFF if valid else 0
        mask = layer & int(b.get("collisionCollideMask", 0))
        chain_masks.append((c_idx, mask))
        sp = (r, 0.0, 0.0, c_idx) if st == SHAPE_SPHERE else ((r, ch * 0.5, 0.0, c_idx) if st == SHAPE_CAPSULE else (float(he[0]), float(he[1]), float(he[2]), c_idx))
        base = i * 6
        state[base + 0] = (pos[0], pos[1], pos[2], inv_m)
        state[base + 1] = rot
        state[base + 2] = (pos[0], pos[1], pos[2], 0.0)
        state[base + 3] = rot
        state[base + 4] = (0.0, 0.0, 0.0, float(b.get("linearDamping", 0.0)))
        state[base + 5] = (0.0, 0.0, 0.0, float(b.get("angularDamping", 0.0)))

        sb = i * 4
        static[sb + 0] = (inv_i[0], inv_i[1], inv_i[2], float(sh.get("margin", 0.0)))
        static[sb + 1] = sp
        lim = b.get("limitDistance", {})
        lmax = float(lim.get("maxDistance", 0.0)) if lim.get("enabled") else -1.0
        static[sb + 2] = (float(st), layer, mask, lmax)
        static[sb + 3] = (float(b.get("friction", 0.5)), float(b.get("restitution", 0.0)), float(b.get("followStrength", 1.0)), float(b.get("boneIndex", -1)))

        kin[sb + 0] = (pos[0], pos[1], pos[2], 0.0)
        kin[sb + 1] = rot
        kin[sb + 2] = (pos[0], pos[1], pos[2], 0.0)
        kin[sb + 3] = rot

    col_arr = _pack_colliders(colliders, bones)

    edges = []
    valid_joints = []
    for j in joints:
        ia, ib = int(j.get("bodyAId", -1)), int(j.get("bodyBId", -1))
        if 0 <= ia < nb and 0 <= ib < nb:
            valid_joints.append(j)
            edges.append((ia, ib, int(j.get("chainIndex", -1)), bodies[ia].get("motionType") != "DYNAMIC", bodies[ib].get("motionType") != "DYNAMIC"))

    c_colors, order, batches = color_joints_dsatur(edges)

    dist_limits = (payload.get("auxiliaryConstraints") or {}).get("distanceLimits") or payload.get("distanceLimits") or []
    expanded_dists = []
    dist_edges = []
    for dl in dist_limits:
        ia, ib = int(dl.get("bodyAId", -1)), int(dl.get("bodyBId", -1))
        if not (0 <= ia < nb and 0 <= ib < nb and ia != ib):
            continue
        kin_a = bodies[ia].get("motionType") != "DYNAMIC"
        kin_b = bodies[ib].get("motionType") != "DYNAMIC"
        la = dl.get("localAnchorA", (0.0, 0.0, 0.0))
        lb = dl.get("localAnchorB", (0.0, 0.0, 0.0))
        comp = max(float(dl.get("compliance", 0.0)), 0.0)
        max_d = max(float(dl.get("maxDistance", 0.0)), 0.0)
        init_d = max(float(dl.get("initialDistance", max_d)), 0.0)
        mult = max(float(dl.get("multiplier", 1.0)), 0.0)
        min_d = min(max(float(dl.get("minDistance", 0.0)), 0.0), max_d)
        min_mult = min(max(float(dl.get("minMultiplier", 0.0)), 0.0), mult)
        expanded_dists.append((ia, ib, la, lb, max_d, init_d, mult, comp, min_d, min_mult))
        dist_edges.append((ia, ib, -1, kin_a, kin_b))
        tail_max_d = float(dl.get("tailMaxDistance", 0.0) or 0.0)
        tla = dl.get("tailAnchorA")
        tlb = dl.get("tailAnchorB")
        if tail_max_d > 1e-5 and tla is not None and tlb is not None:
            tail_init_d = max(float(dl.get("tailInitialDistance", tail_max_d)), 0.0)
            tail_min_d = min(max(float(dl.get("tailMinDistance", 0.0)), 0.0), tail_max_d)
            expanded_dists.append((ia, ib, tla, tlb, tail_max_d, tail_init_d, mult, comp, tail_min_d, min_mult))
            dist_edges.append((ia, ib, -1, kin_a, kin_b))
    _d_colors, d_order, d_batches = color_joints_dsatur(dist_edges)

    total_joints = len(valid_joints) + len(expanded_dists)
    j_arr = np.zeros((max(total_joints, 1) * 7, 4), dtype=np.float32)
    for out_i, src_i in enumerate(order):
        j = valid_joints[src_i]
        ia, ib = int(j["bodyAId"]), int(j["bodyBId"])
        pa, qa = state[ia * 6, :3], state[ia * 6 + 1]
        pb, qb = state[ib * 6, :3], state[ib * 6 + 1]
        piv = np.array(j.get("pivotWorld", (0, 0, 0)), dtype=np.float32)
        fw = _q_norm(_wxyz_to_xyzw(j.get("frameRotWorld", (1, 0, 0, 0))))
        lp_a = _q_inv_rot(qa, piv - pa)
        lp_b = _q_inv_rot(qb, piv - pb)
        lf_a = _q_norm(_q_mul(_q_conj(qa), fw))
        lf_b = _q_norm(_q_mul(_q_conj(qb), fw))

        flags = 0
        if any(j.get("linearLimit", {}).get("enabled", ())):
            flags |= JOINT_LIN_LIMIT
        if any(j.get("angularLimit", {}).get("enabled", ())):
            flags |= JOINT_ANG_LIMIT
        if any(j.get("linearSpring", {}).get("enabled", ())):
            flags |= JOINT_LIN_SPRING
        if any(j.get("angularSpring", {}).get("enabled", ())):
            flags |= JOINT_ANG_SPRING
        if j.get("isRootJoint"):
            flags |= JOINT_IS_ROOT

        lk = sum(max(float(v), 0.0) for v in j.get("linearSpring", {}).get("bulletStiffness", (0, 0, 0))) / 3.0
        ld = sum(max(float(v), 0.0) for v in j.get("linearSpring", {}).get("bulletDamping", (0, 0, 0))) / 3.0
        ak = sum(max(float(v), 0.0) for v in j.get("angularSpring", {}).get("bulletStiffness", (0, 0, 0))) / 3.0
        ad = sum(max(float(v), 0.0) for v in j.get("angularSpring", {}).get("bulletDamping", (0, 0, 0))) / 3.0
        wsum = float(state[ia * 6, 3]) + float(state[ib * 6, 3])
        eff_m = (1.0 / wsum) if wsum > 1e-8 else 0.5
        lo = j.get("linearLimit", {}).get("lower", (0, 0, 0))
        hi = j.get("linearLimit", {}).get("upper", (0, 0, 0))
        lhalf = (max(abs(lo[0]), abs(hi[0])), max(abs(lo[1]), abs(hi[1])), max(abs(lo[2]), abs(hi[2])))
        al = j.get("angularLimit", {})
        msw = max(float(al.get("maxSwingRad", 0.0)), 0.0)
        mtw = max(float(al.get("maxTwistRad", 0.0)), 0.0)

        jb = out_i * 7
        j_arr[jb + 0] = (float(ia), float(ib), float(flags), 0.0)
        j_arr[jb + 1] = (lp_a[0], lp_a[1], lp_a[2], bullet_stiffness_to_compliance(lk, lin_stiff_scale))
        j_arr[jb + 2] = (lp_b[0], lp_b[1], lp_b[2], bullet_stiffness_to_compliance(ak, ang_stiff_scale))
        j_arr[jb + 3] = lf_a
        j_arr[jb + 4] = lf_b
        j_arr[jb + 5] = (lhalf[0], lhalf[1], lhalf[2], bullet_damping_to_ratio(ld, lk, eff_m, damp_scale))
        j_arr[jb + 6] = (msw, msw, mtw, bullet_damping_to_ratio(ad, ak, eff_m * 0.01, damp_scale))

    offset_base = len(valid_joints)
    color_base = (max(c_colors) + 1) if c_colors else 0
    for d_out_i, d_src_i in enumerate(d_order):
        ia, ib, la, lb, max_d, init_d, mult, comp, min_d, min_mult = expanded_dists[d_src_i]
        jb = (offset_base + d_out_i) * 7
        j_arr[jb + 0] = (float(ia), float(ib), float(JOINT_DIST_LIMIT), 0.0)
        j_arr[jb + 1] = (float(la[0]), float(la[1]), float(la[2]), comp)
        j_arr[jb + 2] = (float(lb[0]), float(lb[1]), float(lb[2]), 0.0)
        j_arr[jb + 3] = (0.0, 0.0, 0.0, 1.0)
        j_arr[jb + 4] = (0.0, 0.0, 0.0, 1.0)
        # Keep j5.w / j6.w = 0.0 so slack motion has zero artificial damping.
        j_arr[jb + 5] = (max_d, init_d, mult, 0.0)
        j_arr[jb + 6] = (min_d, min_mult, 0.0, 0.0)
    dist_batch_start = len(batches)
    for dc, doff, dcnt in d_batches:
        batches.append((color_base + dc, offset_base + doff, dcnt))

    # Pack symmetric ignore adjacency CSR table (ignorePairs + distanceLimits).
    ignore_adj = [set() for _ in range(nb)]
    by_bone = {}
    for i, body in enumerate(bodies):
        bone_idx = int(body.get("boneIndex", -1))
        if bone_idx >= 0 and chain_masks[i][1]:
            siblings = by_bone.setdefault(bone_idx, [])
            for j in siblings:
                ignore_adj[i].add(j)
                ignore_adj[j].add(i)
            siblings.append(i)
    for j in valid_joints:
        if j.get("disableCollision"):
            ia, ib = int(j["bodyAId"]), int(j["bodyBId"])
            ignore_adj[ia].add(ib)
            ignore_adj[ib].add(ia)
    for key in ("collisionIgnorePairs", "ignorePairs"):
        for pair in payload.get(key, ()):
            if isinstance(pair, dict):
                ia, ib = int(pair.get("a", -1)), int(pair.get("b", -1))
            elif isinstance(pair, (list, tuple)) and len(pair) >= 2:
                ia, ib = int(pair[0]), int(pair[1])
            else:
                continue
            if 0 <= ia < nb and 0 <= ib < nb and ia != ib:
                ignore_adj[ia].add(ib)
                ignore_adj[ib].add(ia)
    for dl in dist_limits:
        ia, ib = int(dl.get("bodyAId", -1)), int(dl.get("bodyBId", -1))
        if 0 <= ia < nb and 0 <= ib < nb and ia != ib:
            ignore_adj[ia].add(ib)
            ignore_adj[ib].add(ia)
    ign_header = max(nb, 1)
    ign_total = ign_header + sum(len(s) for s in ignore_adj)
    body_ignore = np.zeros((ign_total, 4), dtype=np.float32)
    cur_off = ign_header
    for i in range(nb):
        ids_sorted = sorted(ignore_adj[i])
        body_ignore[i, 0] = float(cur_off)
        body_ignore[i, 1] = float(len(ids_sorted))
        for bid in ids_sorted:
            body_ignore[cur_off, 0] = float(bid)
            cur_off += 1

    has_body_collisions = _has_chain_contacts(chain_masks, ignore_adj)

    grav = tuple(float(v) for v in payload.get("worldSettings", {}).get("gravity", (0.0, 0.0, -9.81)))
    return XpbdProblemData(
        body_count=nb,
        collider_count=nc,
        joint_count=total_joints,
        body_state=state,
        body_static=static,
        kin_target=kin,
        colliders=col_arr,
        joints=j_arr,
        joint_batches=batches,
        gravity=grav,
        dist_batch_start=dist_batch_start,
        body_ignore=body_ignore,
        has_body_collisions=has_body_collisions,
    )


if bpy is not None:
    from . import gpu_cache, segments
    from .bake import has_bake, _resume_bullet_world
    from .chain import _ResetChainPose, _reset_pose_matrices
    from .core import (
        DAMPED_FOLLOW_PREFIX, PREFIX, _restore_bake_time, _sync_bullet_drape, _apply_bake_frame_range,
        _set_body_proxy_visibility, _sync_bake_frame_range_from_cache, _ui_text,
    )
    from .frames import _proxy_driven_constraints
    from bpy.app.handlers import persistent
    from .unity_bridge import collect_armature_rbsb, resolve_target_armature

    def _collect_xpbd_payload(context, armature):
        # Native rigid-body export is a Unity option, never a source of XPBD contacts.
        payload, _ = collect_armature_rbsb(
            context, armature, include_vanilla=False, pose_source="INITIAL", validate=False, xpbd_bind=True,
        )
        return payload

    def _is_xpbd_driver_constraint(con):
        return con.name.startswith(
            (f"{PREFIX}SIMULATION_LOCATION", f"{PREFIX}SIMULATION_ROTATION", DAMPED_FOLLOW_PREFIX)
        )

    def _tag_all_view3d_redraw():
        wm = getattr(getattr(bpy, "context", None), "window_manager", None)
        if wm is None:
            return
        for win in wm.windows:
            scr = getattr(win, "screen", None)
            if scr is None:
                continue
            for area in scr.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()

    def _get_action_fcurves(action, owner_obj, ensure=True):
        """Read or create the Blender 5.2 channelbag bound to this object."""
        animation = owner_obj.animation_data
        slot = animation.action_slot if animation and animation.action == action else None
        if not ensure:
            if slot is None or not action.layers or not action.layers[0].strips:
                return None
            cbag = action.layers[0].strips[0].channelbag(slot)
            return cbag.fcurves if cbag is not None else None
        if slot is None:
            # An unbound shared Action can already contain other objects' keys.
            slot = action.slots.new(id_type="OBJECT", name=owner_obj.name)
            if animation is not None and animation.action == action:
                animation.action_slot = slot
        layer = action.layers[0] if len(action.layers) > 0 else action.layers.new(name="Layer")
        strip = layer.strips[0] if len(layer.strips) > 0 else layer.strips.new(type="KEYFRAME")
        cbag = strip.channelbag(slot, ensure=True)
        return cbag.fcurves

    def _collect_keyed_bone_names(armature):
        names = set()
        ad = getattr(armature, "animation_data", None)
        action = getattr(ad, "action", None) if ad is not None else None
        if action is None:
            return names
        try:
            fcurves = _get_action_fcurves(action, armature, ensure=False) or ()
        except Exception:
            return names
        prefix = 'pose.bones["'
        for fc in fcurves:
            dp = getattr(fc, "data_path", "") or ""
            if dp.startswith(prefix):
                end = dp.find('"]', len(prefix))
                if end > len(prefix):
                    names.add(dp[len(prefix):end])
        return names

    def _is_constant_fcurve(fc):
        if len(getattr(fc, "modifiers", ())) > 0:
            return False
        kps = getattr(fc, "keyframe_points", ())
        n = len(kps)
        if n <= 1:
            return True
        ys = [float(kp.co[1]) for kp in kps]
        return (max(ys) - min(ys)) <= 1e-5

    def _collect_animated_keyed_bone_names(armature):
        names = set()
        ad = getattr(armature, "animation_data", None)
        action = getattr(ad, "action", None) if ad is not None else None
        if action is None:
            return names
        try:
            fcurves = _get_action_fcurves(action, armature, ensure=False) or ()
        except Exception:
            return names
        prefix = 'pose.bones["'
        for fc in fcurves:
            if getattr(fc, "mute", False):
                continue
            dp = getattr(fc, "data_path", "") or ""
            if dp.startswith(prefix):
                end = dp.find('"]', len(prefix))
                if end > len(prefix) and not _is_constant_fcurve(fc):
                    names.add(dp[len(prefix):end])
        return names

    def _mute_static_driven_fcurves(armature, driven_names, already_muted=None):
        """Temporarily mute constant/zero-motion F-Curves on driven physics bones."""
        if segments.written_ranges(bpy.context.scene, armature):
            # Even a constant curve may be a completed shot. Never mute its playback.
            return _collect_animated_keyed_bone_names(armature), []
        animated = set()
        muted_records = []
        ad = getattr(armature, "animation_data", None)
        action = getattr(ad, "action", None) if ad is not None else None
        if action is None or not driven_names:
            return animated, muted_records
        try:
            fcurves = _get_action_fcurves(action, armature, ensure=False) or ()
        except Exception:
            return animated, muted_records
        tracked = set(already_muted) if already_muted else set()
        prefix = 'pose.bones["'
        for fc in fcurves:
            if getattr(fc, "mute", False):
                continue
            dp = getattr(fc, "data_path", "") or ""
            if not dp.startswith(prefix):
                continue
            end = dp.find('"]', len(prefix))
            if end <= len(prefix):
                continue
            bname = dp[len(prefix):end]
            if bname not in driven_names:
                continue
            if _is_constant_fcurve(fc):
                key = (dp, int(fc.array_index))
                if key not in tracked:
                    muted_records.append((dp, int(fc.array_index), False))
                    tracked.add(key)
                fc.mute = True
            else:
                animated.add(bname)
        return animated, muted_records

    def _restore_muted_fcurves(armature, muted_records):
        if armature is None or not muted_records:
            return
        ad = getattr(armature, "animation_data", None)
        action = getattr(ad, "action", None) if ad is not None else None
        if action is None:
            return
        try:
            fcurves = _get_action_fcurves(action, armature, ensure=False)
            if fcurves is None:
                return
        except Exception:
            return
        for dp, idx, orig_mute in muted_records:
            fc = fcurves.find(dp, index=idx)
            if fc is not None:
                fc.mute = bool(orig_mute)

    def _clamp_local_quat_swing_twist(q_wxyz, max_swing, max_twist):
        """Clamp local PoseBone quaternion (Blender wxyz) via Swing-Twist around +Y."""
        q_xyzw = np.array([q_wxyz.x, q_wxyz.y, q_wxyz.z, q_wxyz.w], dtype=np.float32)
        qs, qt = _swing_twist_y(_q_norm(q_xyzw))
        mtw = max(float(max_twist), 0.0)
        tang = 2.0 * math.atan2(float(qt[1]), float(qt[3]))
        if abs(tang) > mtw:
            cl = max(-mtw, min(mtw, tang)) * 0.5
            qt = np.array([0.0, math.sin(cl), 0.0, math.cos(cl)], dtype=np.float32)
        msw = max(float(max_swing), 0.0)
        ss = float(np.linalg.norm(qs[:3]))
        if ss > 1e-6:
            sang = 2.0 * math.atan2(ss, float(qs[3]))
            if sang > msw:
                cl = msw * 0.5
                ax = qs[:3] / ss
                qs = np.array(
                    [ax[0] * math.sin(cl), ax[1] * math.sin(cl), ax[2] * math.sin(cl), math.cos(cl)],
                    dtype=np.float32,
                )
        qr = _q_norm(_q_mul(qs, qt))
        return Quaternion((float(qr[3]), float(qr[0]), float(qr[1]), float(qr[2]))).normalized()

    def _build_rig_cache(armature, payload):
        """Precompute topological bone & body lookup tables once per session/bake."""
        bones = payload["skeleton"]["bones"]
        bodies = payload["bodies"]
        cols = payload["colliders"]
        drivers = sorted(payload["boneDrivers"], key=lambda d: int(d["boneIndex"]))

        kin_entries = []
        all_body_entries = []
        anchor_bones = set()
        for i, b in enumerate(bodies):
            bi = int(b.get("boneIndex", -1))
            bname = bones[bi]["name"] if 0 <= bi < len(bones) else None
            lp = Vector(b.get("boneLocalOffsetPos", (0.0, 0.0, 0.0)))
            lr = Quaternion(b.get("boneLocalOffsetRot", (1.0, 0.0, 0.0, 0.0))).normalized()
            is_dyn = b.get("motionType") == "DYNAMIC"
            if bname is not None:
                all_body_entries.append((i, bname, lp, lr, is_dyn))
                if not is_dyn:
                    kin_entries.append((i, bname, lp, lr))
                    anchor_bones.add(bname)

        col_entries = []
        snap_col_entries = []
        for i, c in enumerate(cols):
            mode = c.get("followMode", "BONE")
            if mode not in {"BONE", "STATIC_SIMULATED_BONE", "STATIC_IK"}:
                continue
            bi = int(c.get("boneIndex", -1))
            if 0 <= bi < len(bones):
                bname = bones[bi]["name"]
                lp = Vector(c.get("boneLocalOffsetPos", (0.0, 0.0, 0.0)))
                lr = Quaternion(c.get("boneLocalOffsetRot", (1.0, 0.0, 0.0, 0.0))).normalized()
                entry = (i, bname, lp, lr)
                # Detached proxies start with the model but must not feed the
                # simulated pose back into collision sampling on later frames.
                snap_col_entries.append(entry)
                if mode == "BONE":
                    col_entries.append(entry)
                    anchor_bones.add(bname)

        driver_entries = []
        damped_anchor_bones = set()
        damped_track_bones = set()
        for drv in drivers:
            bi = int(drv["boneIndex"])
            if not (0 <= bi < len(bones)):
                continue
            bname = bones[bi]["name"]
            bone = armature.data.bones.get(bname)
            if bone is None:
                continue
            parent_name = bone.parent.name if bone.parent is not None else None
            if bone.parent is not None:
                rest_rel = bone.parent.bone.matrix_local.inverted_safe() @ bone.matrix_local if hasattr(bone.parent, "bone") else bone.parent.matrix_local.inverted_safe() @ bone.matrix_local
            else:
                rest_rel = bone.matrix_local.copy()
            rest_loc = rest_rel.translation.copy()
            rest_rot_arm = bone.matrix_local.to_quaternion().normalized()
            mode = str(drv.get("mode", "HEAD_LOC_TAIL_TRACK"))
            inf = max(0.0, min(float(drv.get("influence", 1.0)), 1.0))
            keep_conn = bool(drv.get("keepConnectedToParent", False) or bone.use_connect)
            hs = drv.get("headSource", {})
            hkind = str(hs.get("kind", "NONE"))
            hbid = int(hs.get("bodyId", -1))
            hoff_tuple = tuple(float(v) for v in hs.get("localOffset", (0.0, 0.0, 0.0)))
            hoff_vec = Vector(hoff_tuple)
            ts = drv.get("tailSource", {})
            tbid = int(ts.get("bodyId", -1))
            toff_tuple = tuple(float(v) for v in ts.get("localOffset", (0.0, 0.0, 0.0)))
            toff_vec = Vector(toff_tuple)
            clamp_d = drv.get("poseAngleClamp", {})
            clamp_en = bool(clamp_d.get("enabled", False))
            clamp_sw = float(clamp_d.get("maxSwingRad", math.pi))
            clamp_tw = float(clamp_d.get("maxTwistRad", math.pi))

            body_to_bone_rot = Quaternion((1.0, 0.0, 0.0, 0.0))
            if mode in {"FULL_TRANSFORM", "ROTATION_ONLY"} and 0 <= tbid < len(bodies):
                brot0 = Quaternion(bodies[tbid].get("initialRotWorld", (1.0, 0.0, 0.0, 0.0))).normalized()
                bonerot0 = Quaternion(bones[bi].get("restRotWorld", (1.0, 0.0, 0.0, 0.0))).normalized()
                body_to_bone_rot = (brot0.inverted() @ bonerot0).normalized()

            if mode == "DAMPED_TRACK_ONLY":
                damped_track_bones.add(bname)
                if bname in anchor_bones:
                    damped_anchor_bones.add(bname)

            driver_entries.append({
                "bname": bname,
                "parent_name": parent_name,
                "use_connect": bool(bone.use_connect),
                "inherit_rot": bool(bone.use_inherit_rotation),
                "rest_rel": rest_rel,
                "rest_loc": rest_loc,
                "rest_rot_arm": rest_rot_arm,
                "rest_rot_mat": rest_rot_arm.to_matrix().to_4x4(),
                "mode": mode,
                "influence": inf,
                "keep_conn": keep_conn,
                "hkind": hkind,
                "hbid": hbid,
                "hoff_vec": hoff_vec,
                "has_hoff": hoff_vec.length_squared > 1e-12,
                "tbid": tbid,
                "toff_vec": toff_vec,
                "has_toff": toff_vec.length_squared > 1e-12,
                "clamp_en": clamp_en,
                "clamp_sw": clamp_sw,
                "clamp_tw": clamp_tw,
                "body_to_bone_rot": body_to_bone_rot,
            })

        driven_names = {e["bname"] for e in driver_entries}
        external_parent_names = tuple(sorted({
            e["parent_name"] for e in driver_entries
            if e["parent_name"] is not None and e["parent_name"] not in driven_names
        }))
        return {
            "kin_entries": kin_entries,
            "all_body_entries": all_body_entries,
            "col_entries": col_entries,
            "snap_col_entries": snap_col_entries,
            "driver_entries": driver_entries,
            "damped_anchor_bones": damped_anchor_bones,
            "damped_track_bones": damped_track_bones,
            "driven_names": driven_names,
            "external_parent_names": external_parent_names,
        }

    def _read_bone_world_pose(arm_eval, bname, undriven_mats=None):
        aw = arm_eval.matrix_world
        if undriven_mats and bname in undriven_mats:
            bmat = aw @ undriven_mats[bname]
        else:
            pb = arm_eval.pose.bones.get(bname)
            if pb is None:
                return None, None
            bmat = aw @ pb.matrix
        return bmat, bmat.decompose()[1].normalized()

    def _compute_undriven_anchor_mats(armature, arm_eval, cache, base_local_q, last_written_q):
        """Prevent DAMPED_TRACK_ONLY root bones from feeding physics back into their own ANCHOR."""
        damped_anchors = cache["damped_anchor_bones"]
        damped_track = cache.get("damped_track_bones", damped_anchors)
        if not damped_track:
            return None
        out = {}
        for entry in cache["driver_entries"]:
            bname = entry["bname"]
            if bname not in damped_track:
                continue
            pb = armature.pose.bones.get(bname)
            pb_eval = arm_eval.pose.bones.get(bname)
            if pb is None or pb_eval is None:
                continue
            cur_q = (
                pb.rotation_quaternion.copy().normalized()
                if pb.rotation_mode == "QUATERNION"
                else pb.rotation_euler.to_quaternion().normalized()
            )
            lw = last_written_q.get(bname)
            if lw is None or abs(cur_q.dot(lw)) < 0.99995:
                base_local_q[bname] = cur_q
            if bname not in damped_anchors:
                continue
            bq = base_local_q.get(bname, Quaternion((1.0, 0.0, 0.0, 0.0)))
            pname = entry["parent_name"]
            if pname is not None:
                pmat = out.get(pname)
                if pmat is None:
                    ppb = arm_eval.pose.bones.get(pname)
                    pmat = ppb.matrix if ppb is not None else Matrix.Identity(4)
                if entry["inherit_rot"]:
                    m_base = pmat @ entry["rest_rel"]
                else:
                    m_base = Matrix.Translation(pmat @ entry["rest_loc"]) @ entry["rest_rot_arm"].to_matrix().to_4x4()
            else:
                m_base = entry["rest_rel"]
            out[bname] = m_base @ Matrix.LocRotScale(pb_eval.location, bq, pb_eval.scale)
        return out or None

    def _sample_kinematics_from_eval(arm_eval, payload, prev_kin, prev_cols, cache=None, undriven_mats=None):
        bodies = payload["bodies"]
        cols = payload["colliders"]
        kin = prev_kin.reshape((max(len(bodies), 1), 4, 4))
        c_arr = prev_cols.reshape((max(len(cols), 1), 6, 4))

        if cache is not None:
            kin_iter = cache["kin_entries"]
            col_iter = cache["col_entries"]
        else:
            bones = payload["skeleton"]["bones"]
            kin_iter = []
            for i, b in enumerate(bodies):
                if b.get("motionType") == "DYNAMIC":
                    continue
                bi = int(b.get("boneIndex", -1))
                if 0 <= bi < len(bones):
                    kin_iter.append((
                        i,
                        bones[bi]["name"],
                        Vector(b.get("boneLocalOffsetPos", (0, 0, 0))),
                        Quaternion(b.get("boneLocalOffsetRot", (1, 0, 0, 0))).normalized(),
                    ))
            col_iter = []
            for i, c in enumerate(cols):
                if c.get("followMode", "BONE") != "BONE":
                    continue
                bi = int(c.get("boneIndex", -1))
                if 0 <= bi < len(bones):
                    col_iter.append((
                        i,
                        bones[bi]["name"],
                        Vector(c.get("boneLocalOffsetPos", (0, 0, 0))),
                        Quaternion(c.get("boneLocalOffsetRot", (1, 0, 0, 0))).normalized(),
                    ))

        for i, bname, lp, lr in kin_iter:
            kin[i, 0] = kin[i, 2]
            kin[i, 1] = kin[i, 3]
            bmat, brot = _read_bone_world_pose(arm_eval, bname, undriven_mats)
            if bmat is not None:
                wp = bmat @ lp
                wq = (brot @ lr).normalized()
                kin[i, 2] = (wp.x, wp.y, wp.z, 0.0)
                kin[i, 3] = (wq.x, wq.y, wq.z, wq.w)

        for i, bname, lp, lr in col_iter:
            c_arr[i, 0, :3] = c_arr[i, 2, :3]
            c_arr[i, 1] = c_arr[i, 3]
            bmat, brot = _read_bone_world_pose(arm_eval, bname, undriven_mats)
            if bmat is not None:
                wp = bmat @ lp
                wq = (brot @ lr).normalized()
                c_arr[i, 2, :3] = (wp.x, wp.y, wp.z)
                c_arr[i, 3] = (wq.x, wq.y, wq.z, wq.w)

        return kin.reshape((-1, 4)), c_arr.reshape((-1, 4))

    def _build_snapped_state_from_eval(arm_eval, problem, cache, reset_matrices=None):
        """Align ALL dynamic/kinematic bodies & moving colliders to ``arm_eval`` with zero velocity."""
        nb = problem.body_count
        nc = problem.collider_count
        state = problem.body_state.reshape((max(nb, 1), 6, 4)).copy()
        kin = problem.kin_target.reshape((max(nb, 1), 4, 4)).copy()
        cols = problem.colliders.reshape((max(nc, 1), 6, 4)).copy()
        state[:, 4, :3] = 0.0
        state[:, 5, :3] = 0.0

        for i, bname, lp, lr, _is_dyn in cache["all_body_entries"]:
            bmat, brot = _read_bone_world_pose(arm_eval, bname, reset_matrices)
            if bmat is None:
                continue
            wp = bmat @ lp
            wq = (brot @ lr).normalized()
            pos_t = (wp.x, wp.y, wp.z)
            rot_t = (wq.x, wq.y, wq.z, wq.w)
            state[i, 0, :3] = pos_t
            state[i, 1] = rot_t
            state[i, 2, :3] = pos_t
            state[i, 3] = rot_t
            kin[i, 0, :3] = pos_t
            kin[i, 1] = rot_t
            kin[i, 2, :3] = pos_t
            kin[i, 3] = rot_t

        _snap_colliders(arm_eval, cols, cache["snap_col_entries"], reset_matrices)

        return state.reshape((-1, 4)), kin.reshape((-1, 4)), cols.reshape((-1, 4))

    def _snap_colliders(arm_eval, cols, entries, undriven_mats=None):
        for i, bname, lp, lr in entries:
            bmat, brot = _read_bone_world_pose(arm_eval, bname, undriven_mats)
            if bmat is None:
                continue
            wp = bmat @ lp
            wq = (brot @ lr).normalized()
            pos_t = (wp.x, wp.y, wp.z)
            rot_t = (wq.x, wq.y, wq.z, wq.w)
            cols[i, 0, :3] = pos_t
            cols[i, 1] = rot_t
            cols[i, 2, :3] = pos_t
            cols[i, 3] = rot_t


    def _capture_fk_snapshot(arm_eval, cache):
        """Capture lightweight armature-space parent transforms for deferred single-pass FK."""
        arm_w = arm_eval.matrix_world
        arm_w_inv = arm_w.inverted_safe()
        arm_rot_inv = arm_w.decompose()[1].normalized().inverted()
        eval_pbs = arm_eval.pose.bones
        ext_parents = {}
        for pname in cache["external_parent_names"]:
            ppb = eval_pbs.get(pname)
            if ppb is not None:
                ext_parents[pname] = ppb.matrix.copy()
        locs = {}
        scales = {}
        anim_quats = {}
        for entry in cache["driver_entries"]:
            bn = entry["bname"]
            pb_e = eval_pbs.get(bn)
            if pb_e is None:
                continue
            scales[bn] = pb_e.scale.copy()
            if not entry["use_connect"]:
                locs[bn] = pb_e.location.copy()
            if entry["mode"] == "DAMPED_TRACK_ONLY":
                anim_quats[bn] = (
                    pb_e.rotation_quaternion.copy().normalized()
                    if pb_e.rotation_mode == "QUATERNION"
                    else pb_e.rotation_euler.to_quaternion().normalized()
                )
        return (arm_w_inv, arm_rot_inv, ext_parents, locs, scales, anim_quats)

    def _compute_driver_bone_poses(
        armature,
        arm_eval,
        body_pos,
        body_rot_xyzw,
        cache,
        prev_local_q=None,
        base_local_q=None,
        fk_snapshot=None,
    ):
        """Topological parent-first armature-space FK solver (C-level mathutils, zero np.cross)."""
        if fk_snapshot is not None:
            arm_w_inv, arm_rot_inv, ext_parents, snap_locs, snap_scales, snap_anim_q = fk_snapshot
            eval_pbs = None
        else:
            arm_w = arm_eval.matrix_world
            arm_w_inv = arm_w.inverted_safe()
            arm_rot_inv = arm_w.decompose()[1].normalized().inverted()
            eval_pbs = arm_eval.pose.bones
            ext_parents = None
            snap_locs = None
            snap_scales = None
            snap_anim_q = None

        pos_list = body_pos.tolist()
        rot_list = body_rot_xyzw.tolist()
        n_bodies = len(pos_list)
        y_axis = Vector((0.0, 1.0, 0.0))
        zero_v = Vector((0.0, 0.0, 0.0))
        ident_q = Quaternion((1.0, 0.0, 0.0, 0.0))
        ident_m = Matrix.Identity(4)
        vec_cls = Vector
        quat_cls = Quaternion
        lrs_fn = Matrix.LocRotScale
        solved_arm_mats = {}
        results = {}

        for entry in cache["driver_entries"]:
            bname = entry["bname"]
            if eval_pbs is not None:
                pb_eval = eval_pbs.get(bname)
                if pb_eval is None:
                    continue
                b_scale = pb_eval.scale
            else:
                b_scale = snap_scales.get(bname)
                if b_scale is None:
                    continue
                pb_eval = None

            tbid = entry["tbid"]
            if tbid < 0 or tbid >= n_bodies:
                continue

            pname = entry["parent_name"]
            if pname is not None:
                pmat = solved_arm_mats.get(pname)
                if pmat is None:
                    if ext_parents is not None:
                        pmat = ext_parents.get(pname, ident_m)
                    else:
                        ppb = eval_pbs.get(pname)
                        pmat = ppb.matrix if ppb is not None else ident_m
                if entry["inherit_rot"]:
                    m_base = pmat @ entry["rest_rel"]
                else:
                    m_base = Matrix.Translation(pmat @ entry["rest_loc"]) @ entry["rest_rot_mat"]
            else:
                m_base = entry["rest_rel"]

            base_rot = m_base.to_3x3().normalized().to_quaternion()
            inf = entry["influence"]
            mode = entry["mode"]

            write_loc = None
            if entry["use_connect"]:
                loc_local = zero_v
            elif snap_locs is not None:
                loc_local = snap_locs[bname].copy()
            else:
                loc_local = pb_eval.location.copy()

            hbid = entry["hbid"]
            if (
                not entry["keep_conn"]
                and not entry["use_connect"]
                and entry["hkind"] == "BODY_LOCAL_POINT"
                and 0 <= hbid < n_bodies
                and mode in {"HEAD_LOC_TAIL_TRACK", "FULL_TRANSFORM"}
            ):
                hp_w = vec_cls(pos_list[hbid])
                if entry["has_hoff"]:
                    hr = rot_list[hbid]
                    hp_w = hp_w + (quat_cls((hr[3], hr[0], hr[1], hr[2])) @ entry["hoff_vec"])
                head_arm_tgt = arm_w_inv @ hp_w
                raw_loc = m_base.inverted_safe() @ head_arm_tgt
                loc_local = loc_local.lerp(raw_loc, inf)
                write_loc = loc_local

            head_arm = m_base.translation if loc_local is zero_v else (m_base @ loc_local)
            prev_q = prev_local_q.get(bname) if prev_local_q is not None else None
            tr = rot_list[tbid]
            tq = quat_cls((tr[3], tr[0], tr[1], tr[2]))

            if mode in {"FULL_TRANSFORM", "ROTATION_ONLY"}:
                tq.normalize()
                target_rot_arm = (arm_rot_inv @ tq @ entry["body_to_bone_rot"]).normalized()
                q_raw = (base_rot.inverted() @ target_rot_arm).normalized()
                q_local = ident_q.slerp(q_raw, inf) if inf < 0.9999 else q_raw
            else:
                tp_w = vec_cls(pos_list[tbid])
                if entry["has_toff"]:
                    tp_w = tp_w + (tq @ entry["toff_vec"])
                delta_arm = (arm_w_inv @ tp_w) - head_arm
                if delta_arm.length_squared < 1e-12:
                    q_local = prev_q.copy() if prev_q is not None else ident_q.copy()
                else:
                    dir_local = base_rot.inverted() @ delta_arm
                    dir_local.normalize()
                    if mode == "DAMPED_TRACK_ONLY":
                        if base_local_q is not None and bname in base_local_q:
                            anim_q = base_local_q[bname].copy()
                        elif snap_anim_q is not None and bname in snap_anim_q:
                            anim_q = snap_anim_q[bname].copy()
                        else:
                            anim_q = (
                                pb_eval.rotation_quaternion.copy().normalized()
                                if pb_eval.rotation_mode == "QUATERNION"
                                else pb_eval.rotation_euler.to_quaternion().normalized()
                            )
                        start_y = anim_q @ y_axis
                        start_y.normalize()
                        if start_y.dot(dir_local) < -0.9995:
                            fb = vec_cls((1.0, 0.0, 0.0)) if abs(start_y.x) < 0.9 else vec_cls((0.0, 0.0, 1.0))
                            q_delta = quat_cls(start_y.cross(fb).normalized(), math.pi)
                        else:
                            q_delta = start_y.rotation_difference(dir_local)
                        q_tgt = (q_delta @ anim_q).normalized()
                        q_local = anim_q.slerp(q_tgt, inf) if inf < 0.9999 else q_tgt
                    else:
                        if dir_local.y < -0.9995:
                            fb_axis = vec_cls((1.0, 0.0, 0.0))
                            if prev_q is not None:
                                px = vec_cls((prev_q.x, 0.0, prev_q.z))
                                if px.length_squared > 1e-8:
                                    px.normalize()
                                    fb_axis = px
                            q_track = quat_cls(fb_axis, math.pi)
                        else:
                            q_track = y_axis.rotation_difference(dir_local)
                        q_local = ident_q.slerp(q_track, inf) if inf < 0.9999 else q_track

            if entry["clamp_en"]:
                q_local = _clamp_local_quat_swing_twist(q_local, entry["clamp_sw"], entry["clamp_tw"])
            q_local.normalize()
            if prev_q is not None and q_local.dot(prev_q) < 0.0:
                q_local = -q_local
            if prev_local_q is not None:
                prev_local_q[bname] = q_local.copy()

            solved_arm_mats[bname] = m_base @ lrs_fn(loc_local, q_local, b_scale)
            results[bname] = (q_local, write_loc)

        return results

    def _pause_bullet_world(scene):
        rbw = getattr(scene, "rigidbody_world", None)
        if rbw is None:
            return None
        prev_enabled = bool(rbw.enabled)
        rbw.enabled = False
        return (scene.name, prev_enabled)

    def _restore_bullet_world(saved):
        if saved is None:
            return
        scene_name, prev_enabled = saved
        sc = bpy.data.scenes.get(scene_name)
        rbw = getattr(sc, "rigidbody_world", None) if sc is not None else None
        if rbw is not None:
            rbw.enabled = bool(prev_enabled)

    def _set_backend_prop_silently(settings, value):
        global _SUPPRESS_BACKEND_CB
        if settings is None or str(getattr(settings, "solver_backend", "")) == value:
            return
        _SUPPRESS_BACKEND_CB = True
        try:
            settings.solver_backend = value
        finally:
            _SUPPRESS_BACKEND_CB = False

    def _format_perf_summary(solve_ms, read_ms, bone_ms, total_ms, overlay_zero_readback=False, single_pass=False):
        if overlay_zero_readback:
            return f"XPBD {total_ms:.2f}ms (解算 {solve_ms:.2f} | 零回读代理)"
        suffix = " · 单遍" if single_pass else ""
        return f"XPBD {total_ms:.2f}ms (解算 {solve_ms:.2f} | 回读 {read_ms:.2f} | 写骨 {bone_ms:.2f}{suffix})"

    def gpu_bake_cache_info(context):
        """XPBD result for this rig, independent of the selected solver."""
        info = gpu_cache.cache_info(context.scene)
        if info is not None and info["armature"] == resolve_target_armature(context):
            return info
        return None

    def _solve_gpu_bake(context, armature, frame_start, frame_end, preroll, prefer_gpu, *, probe=False):
        """Solve each frame once. The write stride belongs exclusively to frames.py."""
        started = time.perf_counter()
        scene = context.scene
        settings = scene.rbs_settings
        payload = _collect_xpbd_payload(context, armature)
        cache = _build_rig_cache(armature, payload)
        if not payload["bodies"] or not cache["driver_entries"]:
            raise ValueError(_ui_text(context, "当前骨架没有可烘焙的刚体链", "No rigid-body chain to bake on this armature"))
        problem = build_problem_from_rbsb(
            payload,
            lin_stiff_scale=float(settings.gpu_lin_stiff_scale),
            ang_stiff_scale=float(settings.gpu_ang_stiff_scale),
            damp_scale=float(settings.gpu_damping_scale),
            inertia_inflation=float(settings.gpu_inertia_inflation),
        )
        fps = float(scene.render.fps) / max(float(scene.render.fps_base), 1e-6)
        frame_dt = 1.0 / max(fps, 1.0)
        preset = str(settings.gpu_quality_preset)
        options = GPU_QUALITY_PRESETS.get(preset, GPU_QUALITY_PRESETS["BALANCED"]).copy()
        if preset == "CUSTOM":
            options.update(substeps=settings.gpu_substeps, constraint_iters=settings.gpu_constraint_iters,
                           joint_damping=settings.gpu_joint_damping)
        options["body_collisions"] = settings.gpu_body_collisions
        frame_count = frame_end - frame_start + 1
        segment_starts = set(_segment_starts(scene))
        samples = {}
        prev_local_q, base_local_q = {}, {}
        muted = []
        solver = create_xpbd_solver(problem, prefer_gpu=prefer_gpu)
        try:
            if prefer_gpu and (probe or not bpy.app.background) and solver.backend_name != "XPBD_GPU":
                raise RuntimeError(_ui_text(context, "无法使用 GPU 计算，请检查显卡支持", "GPU compute is unavailable"))
            for name in cache["driven_names"]:
                for con in _proxy_driven_constraints(armature.pose.bones[name]):
                    if not con.mute:
                        muted.append(con)
                        con.mute = True

            for i, frame in enumerate(range(frame_start, frame_end + 1)):
                scene.frame_set(frame)
                arm_eval = armature.evaluated_get(context.evaluated_depsgraph_get())
                if i == 0 or frame in segment_starts:
                    state, kin, cols = _build_snapped_state_from_eval(arm_eval, problem, cache)
                    solver.reset_state(state)
                    solver.update_kinematics(kin, cols)
                    prev_local_q.clear()
                    base_local_q.clear()
                    for _ in range(preroll):
                        solver.step(frame_dt, **options)
                # No simulated bone is fed back into the source animation.
                undriven = _compute_undriven_anchor_mats(armature, arm_eval, cache, base_local_q, {})
                kin, cols = _sample_kinematics_from_eval(
                    arm_eval, payload, kin, cols, cache=cache, undriven_mats=undriven,
                )
                solver.update_kinematics(kin, cols)
                solver.step(frame_dt, **options)
                pos, rot = solver.read_poses()
                poses = _compute_driver_bone_poses(
                    armature, arm_eval, pos, rot, cache, prev_local_q=prev_local_q, base_local_q=base_local_q,
                )
                if i and poses.keys() != samples.keys():
                    raise RuntimeError("GPU 烘焙期间骨骼发生变化，请重新烘焙")
                for name, (q, loc) in poses.items():
                    if i == 0:
                        samples[name] = np.empty((frame_count, 4 if loc is None else 7), dtype="<f4")
                    samples[name][i, :4] = q
                    if loc is not None:
                        samples[name][i, 4:] = loc
                if probe and i == 0:
                    first_frame_done = time.perf_counter()
                if not probe and not bpy.app.background:
                    context.window_manager.progress_update(i + 1)
            if probe:
                elapsed = time.perf_counter() - started
                first = first_frame_done - started
                per_frame = (elapsed - first) / (frame_count - 1) if frame_count > 1 else elapsed
                return max(first - per_frame, 0.0), per_frame
            return gpu_cache.GpuBake(frame_start, frame_end, solver.backend_name, samples)
        finally:
            for con in muted:
                con.mute = False
            solver.dispose()

    def probe_gpu_bake_cost(context, armature, frame_start, frame_end, preroll):
        """Time an isolated sample with the GPU solver and keep the live solver intact."""
        global _ACTIVE_SESSION
        scene = context.scene
        settings = scene.rbs_settings
        if has_bake(scene):
            raise ValueError(_ui_text(context, "请先删除已有烘焙", "Delete the existing bake first"))
        if frame_end < frame_start:
            raise ValueError("结束帧不能早于起始帧")
        error = segments.append_error(scene, armature, (frame_start, frame_end))
        if error or armature.get("rbs_physics_muted"):
            raise ValueError(error or "请先恢复物理驱动")
        parked = (scene.frame_current, scene.frame_subframe)
        preview_active = settings.gpu_preview_active
        session = _ACTIVE_SESSION
        saved_rbw = _pause_bullet_world(scene)
        channels, mutes = [], []
        _ACTIVE_SESSION = None
        try:
            settings.gpu_preview_active = True
            if session is not None and session.scene_name == scene.name:
                live_arm = bpy.data.objects.get(session.armature_name)
                if live_arm is not None:
                    for name, original in session.orig_poses.items():
                        bone = live_arm.pose.bones.get(name)
                        if bone is not None:
                            channels.append((bone, bone.rotation_mode, bone.rotation_quaternion.copy(),
                                             bone.rotation_euler.copy(), bone.location.copy()))
                            bone.rotation_mode, bone.rotation_quaternion, bone.rotation_euler, bone.location = original
                    for name, constraint_name, original in session.muted:
                        bone = live_arm.pose.bones.get(name)
                        constraint = bone.constraints.get(constraint_name) if bone is not None else None
                        if constraint is not None:
                            mutes.append((constraint, constraint.mute))
                            constraint.mute = original
                    animation = live_arm.animation_data
                    if animation is not None and animation.action is not None and session.muted_fcurves:
                        curves = _get_action_fcurves(animation.action, live_arm, ensure=False)
                        if curves is not None:
                            for path, index, original in session.muted_fcurves:
                                curve = curves.find(path, index=index)
                                if curve is not None:
                                    mutes.append((curve, curve.mute))
                                    curve.mute = original
            with segments.simulation_inputs(scene, armature, frame_start):
                return _solve_gpu_bake(context, armature, frame_start, frame_end, preroll, True, probe=True)
        finally:
            try:
                _restore_bake_time(scene, *parked)
            finally:
                for item, mute in mutes:
                    item.mute = mute
                for bone, mode, quaternion, euler, location in channels:
                    bone.rotation_mode = mode
                    bone.rotation_quaternion = quaternion
                    bone.rotation_euler = euler
                    bone.location = location
                _ACTIVE_SESSION = session
                settings.gpu_preview_active = preview_active
                _restore_bullet_world(saved_rbw)

    def bake_gpu_xpbd_cache(context, armature, frame_start, frame_end, preroll=0, prefer_gpu=True):
        """Bake to a reusable pose cache without creating or changing animation."""
        scene = context.scene
        settings = scene.rbs_settings
        if has_bake(scene):
            raise ValueError(_ui_text(context, "请先删除已有烘焙", "Delete the existing bake first"))
        if frame_end < frame_start:
            raise ValueError(_ui_text(context, "结束帧不能早于起始帧", "End frame must not precede start"))
        error = segments.append_error(scene, armature, (frame_start, frame_end))
        if error or armature.get("rbs_physics_muted"):
            raise ValueError(error or _ui_text(context, "请先恢复物理驱动", "Restore physics first"))
        parked = (scene.frame_current, scene.frame_subframe)
        was_live = _ACTIVE_SESSION is not None
        if was_live:
            stop_gpu_preview()
        saved_rbw = _pause_bullet_world(scene)
        settings.gpu_preview_active = True
        try:
            if not bpy.app.background:
                context.window_manager.progress_begin(0, frame_end - frame_start + 1)
            with segments.simulation_inputs(scene, armature, frame_start):
                bake = _solve_gpu_bake(context, armature, frame_start, frame_end, preroll, prefer_gpu)
            gpu_cache.store_bake(scene, armature, bake)
            settings.gpu_active_backend = bake.backend
            return bake
        finally:
            if not bpy.app.background:
                context.window_manager.progress_end()
            _restore_bake_time(scene, *parked)
            settings.gpu_preview_active = False
            _restore_bullet_world(saved_rbw)
            gpu_cache.resume(scene)
            if was_live and not gpu_cache.is_playing(scene):
                on_solver_backend_updated(settings, context)
            _tag_all_view3d_redraw()


    def _segment_starts(scene):
        """Segmented bakes can move the entire rig between consecutive shots."""
        return tuple(start for start, _end in segments.shot_ranges(scene))

    class _LiveGpuSession:
        def __init__(self, context, armature, prefer_gpu=True, *, live_names=None):
            self.live_names = frozenset(live_names) if live_names is not None else None
            self.live_window = segments.requested(context.scene.rbs_settings) if live_names is not None else None
            self.armature_name = armature.name
            self.scene_name = context.scene.name
            self.segment_starts = _segment_starts(context.scene)
            self.written_windows = segments.written_ranges(context.scene, armature)
            self.outside_segment = False
            self.prefer_gpu = bool(prefer_gpu)
            scene = context.scene
            settings = scene.rbs_settings
            self.payload = _collect_xpbd_payload(context, armature)
            self._scene_uid = scene.session_uid
            self._armature_uid = armature.session_uid
            if not self.payload["bodies"]:
                raise RuntimeError("No rigid bodies found on armature.")
            self.problem = build_problem_from_rbsb(
                self.payload,
                lin_stiff_scale=float(settings.gpu_lin_stiff_scale),
                ang_stiff_scale=float(settings.gpu_ang_stiff_scale),
                damp_scale=float(settings.gpu_damping_scale),
                inertia_inflation=float(settings.gpu_inertia_inflation),
            )
            self.solver = create_xpbd_solver(self.problem, prefer_gpu=self.prefer_gpu)
            self.cache = _build_rig_cache(armature, self.payload)
            animated_driven, self.muted_fcurves = self._preview_curves(armature)
            self.keyed_bones = _collect_animated_keyed_bone_names(armature)

            # Save original pre-preview PoseBone transforms so stop/reset/mode-switch restores cleanly
            self.orig_poses = {}
            for entry in self.cache["driver_entries"]:
                if self.live_names is not None and entry["bname"] not in self.live_names:
                    continue
                pb = armature.pose.bones.get(entry["bname"])
                if pb is not None:
                    self.orig_poses[entry["bname"]] = (
                        str(pb.rotation_mode),
                        pb.rotation_quaternion.copy(),
                        pb.rotation_euler.copy(),
                        pb.location.copy(),
                    )

            # Mute Bullet bone-driver constraints AND pause scene Bullet rigidbody_world (no double solve!)
            self.saved_rbw = _pause_bullet_world(scene)
            self._proxies_auto_hidden = False
            if bool(getattr(settings, "gpu_auto_hide_proxies", True)) and bool(getattr(settings, "bodies_visible", True)):
                _set_body_proxy_visibility(self.armature_name, False)
                self._proxies_auto_hidden = True
            self.muted = []
            for pb in armature.pose.bones:
                if self.live_names is not None and pb.name not in self.live_names:
                    continue
                for con in pb.constraints:
                    if _is_xpbd_driver_constraint(con):
                        self.muted.append((pb.name, con.name, bool(con.mute)))
                        con.mute = True

            self.kin = self.problem.kin_target.copy()
            self.cols = self.problem.colliders.copy()
            self.last_frame = int(scene.frame_current)
            self.prev_local_q = {}
            self.base_local_q = {}
            self.last_written_q = {}
            self.readback_count = 0
            self.ema_solve_ms = 0.0
            self.ema_read_ms = 0.0
            self.ema_bone_ms = 0.0
            self.ema_total_ms = 0.0
            self._has_perf = False
            self.has_keyed_driven_bones = bool(animated_driven)
            self._pending_async_pose = False
            self._pending_fk_snapshot = None
            self._pending_dt = 1.0 / 30.0
            self._pending_solve_ms = 0.0
            self._pending_dispatch_total_ms = 0.0
            self._force_async_pipeline = False
            self.async_flush_count = 0

            # Prebuild static GPU index batch for zero-readback overlay shader
            self.overlay_body_ids = []
            for j in self.payload.get("joints", []):
                ia, ib = int(j["bodyAId"]), int(j["bodyBId"])
                if 0 <= ia < self.problem.body_count and 0 <= ib < self.problem.body_count:
                    self.overlay_body_ids.append(float(ia))
                    self.overlay_body_ids.append(float(ib))
            self.overlay_dist_body_ids = []
            for dl in (self.payload.get("auxiliaryConstraints") or {}).get("distanceLimits", []):
                ia, ib = int(dl["bodyAId"]), int(dl["bodyBId"])
                if 0 <= ia < self.problem.body_count and 0 <= ib < self.problem.body_count:
                    self.overlay_dist_body_ids.append(float(ia))
                    self.overlay_dist_body_ids.append(float(ib))
            self._gpu_overlay_batch = None
            self._gpu_dist_overlay_batch = None
            self._overlay_uses_gpu = isinstance(self.solver, BlenderGpuXpbdSolver) and (_compile_overlay_shader() is not None)

            # Snap ALL bodies & colliders directly to the CURRENT frame's armature pose (zero teleport!)
            self.snap_to_current_pose(armature, scene)

        def _preview_curves(self, arm, already_muted=None):
            if self.live_names is not None:
                # A constant curve can still be scale, custom data or another shot.
                return _collect_animated_keyed_bone_names(arm), []
            return _mute_static_driven_fcurves(arm, self.cache["driven_names"], already_muted)

        def restore_driven_bones(self, arm, unkeyed_only=False):
            if arm is None or arm.pose is None:
                return
            for bname, (rmode, rquat, reuler, loc) in self.orig_poses.items():
                if unkeyed_only and bname in self.keyed_bones:
                    continue
                pb = arm.pose.bones.get(bname)
                if pb is None:
                    continue
                pb.rotation_mode = rmode
                pb.rotation_quaternion = rquat.copy()
                pb.rotation_euler = reuler.copy()
                pb.location = loc.copy()
            self.prev_local_q.clear()
            self.last_written_q.clear()
            arm.update_tag(refresh={"DATA"})

        def snap_to_current_pose(self, arm, scene, depsgraph=None):
            """Use the pose already supplied by the timeline or the manual reset."""
            if arm is None:
                return
            self._pending_async_pose = False
            self._pending_fk_snapshot = None
            if depsgraph is not None:
                arm_eval = arm.evaluated_get(depsgraph)
            else:
                if getattr(bpy, "context", None) and getattr(bpy.context, "view_layer", None):
                    bpy.context.view_layer.update()
                dg = bpy.context.evaluated_depsgraph_get()
                arm_eval = arm.evaluated_get(dg)
            reset = _reset_pose_matrices(scene, arm, arm_eval) if depsgraph is not None else None
            state, kin, cols = _build_snapped_state_from_eval(arm_eval, self.problem, self.cache, reset)
            self.kin = kin
            self.cols = cols
            self.solver.reset_state(state)
            self.solver.update_kinematics(self.kin, self.cols)
            s_view = state.reshape((max(self.problem.body_count, 1), 6, 4))
            self.last_pos = s_view[:, 0, :3].copy()
            self.last_rot = s_view[:, 1, :].copy()
            self.prev_local_q.clear()
            self.base_local_q.clear()
            self.last_written_q.clear()
            self.last_frame = int(scene.frame_current)

        def _record_perf(self, settings, solve_ms, read_ms, bone_ms, total_ms, overlay_zero_readback=False, single_pass=False):
            if not self._has_perf:
                self.ema_solve_ms = solve_ms
                self.ema_read_ms = read_ms
                self.ema_bone_ms = bone_ms
                self.ema_total_ms = total_ms
                self._has_perf = True
            else:
                a = 0.25
                self.ema_solve_ms = a * solve_ms + (1.0 - a) * self.ema_solve_ms
                self.ema_read_ms = a * read_ms + (1.0 - a) * self.ema_read_ms
                self.ema_bone_ms = a * bone_ms + (1.0 - a) * self.ema_bone_ms
                self.ema_total_ms = a * total_ms + (1.0 - a) * self.ema_total_ms
            settings.gpu_perf_summary = _format_perf_summary(
                self.ema_solve_ms,
                self.ema_read_ms,
                self.ema_bone_ms,
                self.ema_total_ms,
                overlay_zero_readback=overlay_zero_readback,
                single_pass=single_pass,
            )

        def apply_current_poses_to_armature(self, arm, depsgraph=None, dt=1.0 / 30.0, smoothing=0.0, fk_snapshot=None, tag_update=True):
            if arm is None or arm.pose is None:
                return
            if fk_snapshot is None:
                dg = depsgraph if depsgraph is not None else bpy.context.evaluated_depsgraph_get()
                arm_eval = arm.evaluated_get(dg)
            else:
                arm_eval = None
            b_poses = _compute_driver_bone_poses(
                arm,
                arm_eval,
                self.last_pos,
                self.last_rot,
                self.cache,
                prev_local_q=self.prev_local_q,
                base_local_q=self.base_local_q,
                fk_snapshot=fk_snapshot,
            )
            sm = max(0.0, min(float(smoothing), 0.92))
            blend = 1.0 if sm <= 1e-4 else (1.0 - math.pow(sm, max(float(dt) * 30.0, 0.1)))
            orig_pbs = arm.pose.bones
            lw = self.last_written_q
            for bname, (q, wloc) in b_poses.items():
                if self.live_names is not None and bname not in self.live_names:
                    continue
                pb = orig_pbs.get(bname)
                if pb is None:
                    continue
                if blend < 0.9999 and bname in lw:
                    pq = lw[bname]
                    q_tgt = (-q) if q.dot(pq) < 0.0 else q
                    q_out = pq.slerp(q_tgt, blend).normalized()
                else:
                    q_out = q
                if pb.rotation_mode != "QUATERNION":
                    pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = q_out
                lw[bname] = q_out.copy()
                if wloc is not None:
                    pb.location = wloc
            if tag_update:
                arm.update_tag(refresh={"DATA"})

        def flush_pending_async_pose(self, arm, scene, tag_update=False):
            """Finish a deferred GPU frame inside frame_change_pre (single-pass CPU skinning)."""
            if not self._pending_async_pose:
                return False
            self._pending_async_pose = False
            snap = self._pending_fk_snapshot
            self._pending_fk_snapshot = None
            s = scene.rbs_settings
            if str(s.gpu_preview_mode) != "LIVE_ARMATURE" or arm is None:
                return False
            t_read0 = time.perf_counter()
            self.last_pos, self.last_rot = self.solver.read_poses()
            self.readback_count += 1
            read_ms = (time.perf_counter() - t_read0) * 1000.0
            t_bone0 = time.perf_counter()
            sm = float(getattr(s, "gpu_pose_smoothing", 0.0))
            self.apply_current_poses_to_armature(
                arm,
                dt=self._pending_dt,
                smoothing=sm,
                fk_snapshot=snap,
                tag_update=tag_update,
            )
            bone_ms = (time.perf_counter() - t_bone0) * 1000.0
            self.async_flush_count += 1
            total_ms = self._pending_dispatch_total_ms + read_ms + bone_ms
            self._record_perf(s, self._pending_solve_ms, read_ms, bone_ms, total_ms, single_pass=True)
            return True

        def rebuild_xpbd_params(self, settings):
            rebuilt = build_problem_from_rbsb(
                self.payload,
                lin_stiff_scale=float(settings.gpu_lin_stiff_scale),
                ang_stiff_scale=float(settings.gpu_ang_stiff_scale),
                damp_scale=float(settings.gpu_damping_scale),
                inertia_inflation=float(settings.gpu_inertia_inflation),
            )
            self.problem.body_static = rebuilt.body_static
            self.problem.joints = rebuilt.joints
            self.problem.joint_batches = rebuilt.joint_batches
            self.problem.dist_batch_start = rebuilt.dist_batch_start
            self.problem.has_body_collisions = rebuilt.has_body_collisions
            self.solver.update_static_and_joints(
                rebuilt.body_static,
                rebuilt.joints,
                rebuilt.joint_batches,
                dist_batch_start=rebuilt.dist_batch_start,
                has_body_collisions=rebuilt.has_body_collisions,
            )

        def refresh_colliders(self, context, arm, updated_names):
            """Keep both samples of untouched colliders when indices shift."""
            collected = _collect_xpbd_payload(context, arm)
            bones = self.payload["skeleton"]["bones"]
            bone_indices = {bone["name"]: i for i, bone in enumerate(bones)}
            fresh_bones = collected["skeleton"]["bones"]
            colliders = collected["colliders"]
            for col in colliders:
                bi = col["boneIndex"]
                col["boneIndex"] = bone_indices.get(fresh_bones[bi]["name"], -1) if bi >= 0 else -1

            payload = dict(self.payload, colliders=colliders)
            cache = _build_rig_cache(arm, payload)
            packed = _pack_colliders(colliders, bones)
            live = packed.copy().reshape((-1, 6, 4))
            old_live = self.cols.reshape((-1, 6, 4))
            old_indices = {col["name"]: i for i, col in enumerate(self.payload["colliders"])}
            retained = set()
            for i, col in enumerate(colliders):
                name = col["name"]
                if name in updated_names or name not in old_indices:
                    continue
                old_i = old_indices[name]
                live[i] = old_live[old_i]
                retained.add(i)

            entries = [entry for entry in cache["snap_col_entries"] if entry[0] not in retained]
            if entries:
                arm_eval = arm.evaluated_get(context.evaluated_depsgraph_get())
                undriven = _compute_undriven_anchor_mats(
                    arm, arm_eval, cache, self.base_local_q, self.last_written_q
                )
                _snap_colliders(arm_eval, live, entries, undriven)

            cols = live.reshape((-1, 4))
            count = len(colliders)
            solver = self.solver
            if isinstance(solver, BlenderGpuXpbdSolver):
                pad, _ = _pad_to_tex(cols, max(count, 1), 6)
                tex = _make_tex_from_scratch(cols, max(count, 1), 6, pad)
                solver.tex_cols = tex
                solver._col_pad = pad
                solver._last_cols = cols.copy()
                solver.upload_count += 1
            else:
                solver.cols = live.copy()
            self.problem.collider_count = count
            self.problem.colliders = packed
            self.cols = cols
            self.payload["colliders"] = colliders
            for key in ("col_entries", "snap_col_entries", "damped_anchor_bones"):
                self.cache[key] = cache[key]

        def hot_reload_params(self, context, arm):
            """Hot-reload updated body/joint params in place without resetting live poses."""
            settings = context.scene.rbs_settings
            new_payload = _collect_xpbd_payload(context, arm)
            rebuilt = build_problem_from_rbsb(
                new_payload,
                lin_stiff_scale=float(settings.gpu_lin_stiff_scale),
                ang_stiff_scale=float(settings.gpu_ang_stiff_scale),
                damp_scale=float(settings.gpu_damping_scale),
                inertia_inflation=float(settings.gpu_inertia_inflation),
            )
            if (
                rebuilt.body_count != self.problem.body_count
                or rebuilt.collider_count != self.problem.collider_count
                or not np.array_equal(rebuilt.body_ignore, self.problem.body_ignore)
                or any((old["name"], old["boneIndex"], old["chainIndex"]) !=
                       (new["name"], new["boneIndex"], new["chainIndex"])
                       for old, new in zip(self.payload["bodies"], new_payload["bodies"]))
                or any((old["name"], old["boneIndex"], old["followMode"]) !=
                       (new["name"], new["boneIndex"], new["followMode"])
                       for old, new in zip(self.payload["colliders"], new_payload["colliders"]))
            ):
                return False

            nb = self.problem.body_count
            old_joint_count = int(self.problem.joint_count)
            cur_state = self.solver.read_state().reshape((nb, 6, 4))
            new_state = rebuilt.body_state.reshape((nb, 6, 4))
            # Preserve live positions, rotations, prev poses, and velocities; update dynamic scalars.
            cur_state[:, 0, 3] = new_state[:, 0, 3]
            cur_state[:, 4, 3] = new_state[:, 4, 3]
            cur_state[:, 5, 3] = new_state[:, 5, 3]

            self.payload = new_payload
            self.cache = _build_rig_cache(arm, new_payload)
            for entry in self.cache["driver_entries"]:
                bname = entry["bname"]
                if self.live_names is not None and bname not in self.live_names:
                    continue
                if bname not in self.orig_poses:
                    pb = arm.pose.bones.get(bname)
                    if pb is not None:
                        self.orig_poses[bname] = (
                            str(pb.rotation_mode),
                            pb.rotation_quaternion.copy(),
                            pb.rotation_euler.copy(),
                            pb.location.copy(),
                        )
            tracked_muted = {(bn, cn) for bn, cn, _orig in self.muted}
            for pb in arm.pose.bones:
                if self.live_names is not None and pb.name not in self.live_names:
                    continue
                for con in pb.constraints:
                    if _is_xpbd_driver_constraint(con):
                        key = (pb.name, con.name)
                        if key not in tracked_muted:
                            self.muted.append((pb.name, con.name, bool(con.mute)))
                            tracked_muted.add(key)
                        if not con.mute:
                            con.mute = True
            already_fc = {(dp, idx) for dp, idx, _orig in self.muted_fcurves}
            animated_driven, new_muted_fcs = self._preview_curves(arm, already_fc)
            if new_muted_fcs:
                self.muted_fcurves.extend(new_muted_fcs)
            self.keyed_bones = _collect_animated_keyed_bone_names(arm)
            self.has_keyed_driven_bones = bool(animated_driven)
            self.problem.body_static = rebuilt.body_static
            self.problem.joints = rebuilt.joints
            self.problem.joint_batches = rebuilt.joint_batches
            self.problem.dist_batch_start = rebuilt.dist_batch_start
            self.problem.has_body_collisions = rebuilt.has_body_collisions
            self.problem.joint_count = rebuilt.joint_count
            self.solver.p.joint_count = rebuilt.joint_count

            # Keep both sampled transforms, so changing a proxy's layer/shape
            # cannot inject a bogus surface velocity from the initial pose.
            if rebuilt.collider_count:
                live = self.cols.reshape((-1, 6, 4))
                fresh = rebuilt.colliders.reshape((-1, 6, 4))
                live[:, (0, 2), 3] = fresh[:, (0, 2), 3]
                live[:, 4:] = fresh[:, 4:]
                self.problem.colliders = rebuilt.colliders
                self.solver.update_kinematics(self.kin, self.cols)

            self.solver.reset_state(cur_state.reshape((-1, 4)))
            if isinstance(self.solver, BlenderGpuXpbdSolver) and rebuilt.joint_count != old_joint_count:
                nj = max(rebuilt.joint_count, 1)
                self.solver.tex_lambda = _make_tex(np.zeros((nj, 4), dtype=np.float32), nj, 1)
            self.solver.update_static_and_joints(
                rebuilt.body_static,
                rebuilt.joints,
                rebuilt.joint_batches,
                dist_batch_start=rebuilt.dist_batch_start,
                has_body_collisions=rebuilt.has_body_collisions,
            )
            if str(settings.gpu_preview_mode) == "LIVE_ARMATURE":
                dg = context.evaluated_depsgraph_get()
                arm_eval = arm.evaluated_get(dg)
                _compute_undriven_anchor_mats(arm, arm_eval, self.cache, self.base_local_q, self.last_written_q)
                self.apply_current_poses_to_armature(arm, depsgraph=dg, smoothing=0.0)
            return True

        def ensure_gpu_overlay_batch(self):
            if self._gpu_overlay_batch is not None:
                return self._gpu_overlay_batch
            if not self.overlay_body_ids:
                return None
            sh = _compile_overlay_shader()
            if sh is None:
                self._overlay_uses_gpu = False
                return None
            from gpu_extras.batch import batch_for_shader
            self._gpu_overlay_batch = batch_for_shader(sh, "LINES", {"in_body_id": self.overlay_body_ids})
            return self._gpu_overlay_batch

        def ensure_gpu_dist_overlay_batch(self):
            if self._gpu_dist_overlay_batch is not None:
                return self._gpu_dist_overlay_batch
            if not self.overlay_dist_body_ids:
                return None
            sh = _compile_overlay_shader()
            if sh is None:
                self._overlay_uses_gpu = False
                return None
            from gpu_extras.batch import batch_for_shader
            self._gpu_dist_overlay_batch = batch_for_shader(sh, "LINES", {"in_body_id": self.overlay_dist_body_ids})
            return self._gpu_dist_overlay_batch

        def step_once(self, scene, dt, depsgraph=None, step_multiplier=1, defer_readback=False):
            arm = bpy.data.objects.get(self.armature_name)
            if arm is None:
                stop_gpu_preview()
                return
            t_start = time.perf_counter()
            s = scene.rbs_settings
            dg = depsgraph if depsgraph is not None else bpy.context.evaluated_depsgraph_get()
            arm_eval = arm.evaluated_get(dg)
            undriven = _compute_undriven_anchor_mats(arm, arm_eval, self.cache, self.base_local_q, self.last_written_q)
            self.kin, self.cols = _sample_kinematics_from_eval(
                arm_eval, self.payload, self.kin, self.cols, cache=self.cache, undriven_mats=undriven
            )
            self.solver.update_kinematics(self.kin, self.cols)

            cfg = GPU_QUALITY_PRESETS.get(str(s.gpu_quality_preset), GPU_QUALITY_PRESETS["BALANCED"])
            base_sub = int(s.gpu_substeps) if str(s.gpu_quality_preset) == "CUSTOM" else cfg["substeps"]
            sub = max(1, min(base_sub * max(int(step_multiplier), 1), 64))
            cit = int(s.gpu_constraint_iters) if str(s.gpu_quality_preset) == "CUSTOM" else cfg["constraint_iters"]
            jd = bool(s.gpu_joint_damping) if str(s.gpu_quality_preset) == "CUSTOM" else cfg["joint_damping"]

            t_solve0 = time.perf_counter()
            self.solver.step(
                dt,
                substeps=sub,
                constraint_iters=cit,
                joint_damping=jd,
                gyroscopic=cfg["gyroscopic"],
                box_manifold=cfg["box_manifold"],
                body_collisions=bool(getattr(s, "gpu_body_collisions", True)),
            )
            solve_ms = (time.perf_counter() - t_solve0) * 1000.0

            preview_mode = str(s.gpu_preview_mode)
            if defer_readback and preview_mode == "LIVE_ARMATURE":
                # Single-pass playback: leave GPU running while viewport renders, apply in next frame_change_pre
                self._pending_fk_snapshot = _capture_fk_snapshot(arm_eval, self.cache)
                self._pending_dt = dt
                self._pending_solve_ms = solve_ms
                self._pending_dispatch_total_ms = (time.perf_counter() - t_start) * 1000.0
                self._pending_async_pose = True
                return

            self._pending_async_pose = False
            self._pending_fk_snapshot = None
            use_zero_readback = (
                preview_mode == "GPU_OVERLAY_ONLY"
                and isinstance(self.solver, BlenderGpuXpbdSolver)
                and self._overlay_uses_gpu
            )

            read_ms = 0.0
            bone_ms = 0.0
            if not use_zero_readback:
                t_read0 = time.perf_counter()
                self.last_pos, self.last_rot = self.solver.read_poses()
                self.readback_count += 1
                read_ms = (time.perf_counter() - t_read0) * 1000.0

            if preview_mode == "LIVE_ARMATURE":
                t_bone0 = time.perf_counter()
                sm = float(getattr(s, "gpu_pose_smoothing", 0.0))
                self.apply_current_poses_to_armature(arm, depsgraph=dg, dt=dt, smoothing=sm)
                bone_ms = (time.perf_counter() - t_bone0) * 1000.0

            total_ms = (time.perf_counter() - t_start) * 1000.0
            self._record_perf(
                s, solve_ms, read_ms, bone_ms, total_ms, overlay_zero_readback=use_zero_readback
            )

        def sync_auto_hide_proxies(self, settings):
            should_hide = bool(getattr(settings, "gpu_auto_hide_proxies", True))
            user_visible = bool(getattr(settings, "bodies_visible", True))
            if should_hide and user_visible:
                _set_body_proxy_visibility(self.armature_name, False)
                self._proxies_auto_hidden = True
            elif self._proxies_auto_hidden:
                _set_body_proxy_visibility(self.armature_name, user_visible)
                self._proxies_auto_hidden = False

        def close(self):
            arm = bpy.data.objects.get(self.armature_name)
            if arm is not None and arm.pose is not None:
                self.restore_driven_bones(arm, unkeyed_only=self.outside_segment)
                for bname, cname, orig in self.muted:
                    pb = arm.pose.bones.get(bname)
                    con = pb.constraints.get(cname) if pb is not None else None
                    if con is not None:
                        con.mute = orig
                _restore_muted_fcurves(arm, getattr(self, "muted_fcurves", ()))
                self.muted_fcurves = []
                arm.update_tag(refresh={"DATA"})
            if self._proxies_auto_hidden:
                sc = bpy.data.scenes.get(self.scene_name)
                user_visible = bool(getattr(getattr(sc, "rbs_settings", None), "bodies_visible", True))
                _set_body_proxy_visibility(self.armature_name, user_visible)
                self._proxies_auto_hidden = False
            _restore_bullet_world(self.saved_rbw)
            self.saved_rbw = None
            self._gpu_overlay_batch = None
            self._gpu_dist_overlay_batch = None
            self.solver.dispose()

    def _draw_gpu_overlay():
        ses = _ACTIVE_SESSION
        if ses is None or gpu is None:
            return
        sc = getattr(getattr(bpy, "context", None), "scene", None)
        s = getattr(sc, "rbs_settings", None) if sc is not None else None
        if s is None or str(s.gpu_preview_mode) != "GPU_OVERLAY_ONLY":
            return

        if isinstance(ses.solver, BlenderGpuXpbdSolver) and ses._overlay_uses_gpu and ses.solver.tex_pose_out is not None:
            sh = _compile_overlay_shader()
            batch = ses.ensure_gpu_overlay_batch()
            dist_batch = ses.ensure_gpu_dist_overlay_batch()
            if sh is not None and (batch is not None or dist_batch is not None):
                mvp = gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix()
                sh.bind()
                sh.uniform_sampler("u_poseOut", ses.solver.tex_pose_out)
                sh.uniform_float("u_mvp", mvp)
                gpu.state.line_width_set(2.0)
                if batch is not None:
                    sh.uniform_float("u_color", (0.2, 0.95, 0.55, 0.95))
                    batch.draw(sh)
                if dist_batch is not None:
                    sh.uniform_float("u_color", (1.0, 0.72, 0.18, 0.95))
                    dist_batch.draw(sh)
                return

        # CPU fallback overlay (for NumpyXpbdSolver or if custom sampler shader is unsupported)
        from gpu_extras.batch import batch_for_shader
        pos = ses.last_pos
        joints = ses.payload.get("joints", [])
        coords = []
        for j in joints:
            ia, ib = int(j["bodyAId"]), int(j["bodyBId"])
            if 0 <= ia < len(pos) and 0 <= ib < len(pos):
                coords.append((float(pos[ia, 0]), float(pos[ia, 1]), float(pos[ia, 2])))
                coords.append((float(pos[ib, 0]), float(pos[ib, 1]), float(pos[ib, 2])))
        dist_coords = []
        for dl in (ses.payload.get("auxiliaryConstraints") or {}).get("distanceLimits", []):
            ia, ib = int(dl["bodyAId"]), int(dl["bodyBId"])
            if 0 <= ia < len(pos) and 0 <= ib < len(pos):
                dist_coords.append((float(pos[ia, 0]), float(pos[ia, 1]), float(pos[ia, 2])))
                dist_coords.append((float(pos[ib, 0]), float(pos[ib, 1]), float(pos[ib, 2])))
        if not coords and not dist_coords:
            return
        sh = gpu.shader.from_builtin("UNIFORM_COLOR")
        gpu.state.line_width_set(2.0)
        if coords:
            batch = batch_for_shader(sh, "LINES", {"pos": coords})
            sh.bind()
            sh.uniform_float("color", (0.2, 0.95, 0.55, 0.95))
            batch.draw(sh)
        if dist_coords:
            dbatch = batch_for_shader(sh, "LINES", {"pos": dist_coords})
            sh.bind()
            sh.uniform_float("color", (1.0, 0.72, 0.18, 0.95))
            dbatch.draw(sh)

    def _needs_pose_snap(session, frame, playing):
        delta = frame - session.last_frame
        return (delta < 0 or delta > (60 if playing else 24)
                or any(session.last_frame < start <= frame for start in session.segment_starts))

    def _live_segment(session, scene):
        window = getattr(session, "live_window", None)
        if window is not None:
            arm = scene.objects.get(session.armature_name)
            return (arm is not None and segments.binding_matches(scene, arm)
                    and segments.requested(scene.rbs_settings) == window
                    and window[0] <= scene.frame_current <= window[1])
        if not session.written_windows:
            return True
        window = segments.requested(scene.rbs_settings)
        return (window[0] <= scene.frame_current <= window[1]
                and not segments.overlap(session.written_windows, window))

    def _gpu_frame_change_pre(scene, _depsgraph=None):
        """Apply previously dispatched GPU poses BEFORE Blender skins meshes (single CPU pass)."""
        global _IN_FRAME_HANDLER
        ses = _ACTIVE_SESSION
        if ses is None or _IN_FRAME_HANDLER:
            return
        if scene.name != ses.scene_name:
            return
        _IN_FRAME_HANDLER = True
        try:
            if not _live_segment(ses, scene):
                if not ses.outside_segment:
                    ses.restore_driven_bones(bpy.data.objects.get(ses.armature_name))
                ses.outside_segment = True
                ses._pending_async_pose = False
                ses._pending_fk_snapshot = None
                return
            f = int(scene.frame_current)
            df = f - ses.last_frame
            scr = getattr(getattr(bpy, "context", None), "screen", None)
            is_playing = bool(getattr(scr, "is_animation_playing", False)) or ses._force_async_pipeline
            if _needs_pose_snap(ses, f, is_playing):
                ses._pending_async_pose = False
                ses._pending_fk_snapshot = None
                # Restore unkeyed channels before Blender evaluates the new frame.
                # Calling frame_set inside frame_change_post would re-enter handlers.
                ses.restore_driven_bones(bpy.data.objects.get(ses.armature_name))
                return
            if df == 0 or not ses._pending_async_pose:
                return
            arm = bpy.data.objects.get(ses.armature_name)
            if arm is not None:
                ses.flush_pending_async_pose(arm, scene, tag_update=False)
        finally:
            _IN_FRAME_HANDLER = False

    def _gpu_frame_change_post(scene, depsgraph=None):
        global _IN_FRAME_HANDLER
        ses = _ACTIVE_SESSION
        if ses is None or _IN_FRAME_HANDLER:
            return
        if scene.name != ses.scene_name:
            return
        _IN_FRAME_HANDLER = True
        try:
            if not _live_segment(ses, scene):
                return
            if ses.outside_segment:
                ses.outside_segment = False
                arm = bpy.data.objects.get(ses.armature_name)
                if arm is not None:
                    ses.snap_to_current_pose(arm, scene, depsgraph=depsgraph)
                return
            f = int(scene.frame_current)
            df = f - ses.last_frame
            if df == 0:
                return
            arm = bpy.data.objects.get(ses.armature_name)
            if arm is None:
                stop_gpu_preview()
                return
            scr = getattr(getattr(bpy, "context", None), "screen", None)
            is_playing = bool(getattr(scr, "is_animation_playing", False)) or ses._force_async_pipeline
            # Never snap back to rest on normal Drop-Frames playback (e.g. 60 fps viewed at 8 fps -> df=7..8!).
            if _needs_pose_snap(ses, f, is_playing):
                ses.snap_to_current_pose(arm, scene, depsgraph=depsgraph)
                return
            ses.last_frame = f
            fps = float(scene.render.fps) / max(float(scene.render.fps_base), 1e-6)
            frame_dt = 1.0 / max(fps, 1.0)
            clamped_df = min(df, 12)
            step_dt = min(frame_dt * clamped_df, 0.2)
            sub_mult = min(clamped_df, 4)
            s = scene.rbs_settings
            use_async = (
                is_playing
                and bool(getattr(s, "gpu_single_pass_playback", True))
                and not ses.has_keyed_driven_bones
                and str(s.gpu_preview_mode) == "LIVE_ARMATURE"
            )
            ses.step_once(
                scene, step_dt, depsgraph=depsgraph, step_multiplier=sub_mult, defer_readback=use_async
            )
        finally:
            _IN_FRAME_HANDLER = False

    def _ensure_live_drag_timer():
        global _LIVE_DRAG_TIMER_ACTIVE
        if _LIVE_DRAG_TIMER_ACTIVE or _ACTIVE_SESSION is None:
            return
        _LIVE_DRAG_TIMER_ACTIVE = True
        bpy.app.timers.register(_gpu_live_drag_timer, first_interval=0.05)

    def _gpu_live_drag_timer():
        global _LIVE_DRAG_TIMER_ACTIVE
        if _ACTIVE_SESSION is None:
            _LIVE_DRAG_TIMER_ACTIVE = False
            return None
        ctx = bpy.context
        if ctx.scene is None or not hasattr(ctx.scene, "rbs_settings") or not ctx.scene.rbs_settings.gpu_live_drag:
            _LIVE_DRAG_TIMER_ACTIVE = False
            return None
        if ctx.screen is not None and not ctx.screen.is_animation_playing and not _IN_FRAME_HANDLER:
            if _live_segment(_ACTIVE_SESSION, ctx.scene) and int(ctx.scene.frame_current) == _ACTIVE_SESSION.last_frame:
                _ACTIVE_SESSION.step_once(ctx.scene, 1.0 / 30.0)
                _tag_all_view3d_redraw()
        return 1.0 / 30.0

    def start_xpbd_preview(context, armature=None, require_gpu_in_ui=True, *, live_names=None):
        """Start live XPBD (GPU) preview (auto-pauses Bullet rigidbody_world)."""
        global _ACTIVE_SESSION, _DRAW_HANDLE
        scene = context.scene
        settings = scene.rbs_settings
        arm = armature if armature is not None else resolve_target_armature(context)
        if arm is None:
            return None
        if has_bake(scene):
            raise RuntimeError(_ui_text(context, "请先删除共享缓存，再启动实时预览", "Delete the shared bake before starting live preview"))

        if require_gpu_in_ui and not getattr(bpy.app, "background", False) and not _ensure_gpu_context():
            raise RuntimeError("GPU compute shaders unavailable in current Blender context.")

        if _ACTIVE_SESSION is not None:
            if _ACTIVE_SESSION.armature_name == arm.name and _ACTIVE_SESSION.scene_name == scene.name:
                settings.gpu_preview_active = True
                settings.gpu_active_backend = _ACTIVE_SESSION.solver.backend_name
                _tag_all_view3d_redraw()
                return _ACTIVE_SESSION
            stop_gpu_preview(restore_backend_prop=False)

        segments.forget_bullet(scene)
        _ACTIVE_SESSION = _LiveGpuSession(context, arm, prefer_gpu=True, live_names=live_names)
        if _gpu_frame_change_pre not in bpy.app.handlers.frame_change_pre:
            bpy.app.handlers.frame_change_pre.append(_gpu_frame_change_pre)
        if _gpu_frame_change_post not in bpy.app.handlers.frame_change_post:
            bpy.app.handlers.frame_change_post.append(_gpu_frame_change_post)
        if not bpy.app.background and _DRAW_HANDLE is None:
            _DRAW_HANDLE = bpy.types.SpaceView3D.draw_handler_add(_draw_gpu_overlay, (), "WINDOW", "POST_VIEW")
        if settings.gpu_live_drag:
            _ensure_live_drag_timer()
        settings.gpu_preview_active = True
        settings.gpu_active_backend = _ACTIVE_SESSION.solver.backend_name
        settings.gpu_perf_summary = ""
        _tag_all_view3d_redraw()
        return _ACTIVE_SESSION

    def stop_gpu_preview(restore_backend_prop=False):
        global _ACTIVE_SESSION, _DRAW_HANDLE, _LIVE_DRAG_TIMER_ACTIVE
        _LIVE_DRAG_TIMER_ACTIVE = False
        if bpy.app.timers.is_registered(_gpu_live_drag_timer):
            bpy.app.timers.unregister(_gpu_live_drag_timer)
        if _gpu_frame_change_pre in bpy.app.handlers.frame_change_pre:
            bpy.app.handlers.frame_change_pre.remove(_gpu_frame_change_pre)
        if _gpu_frame_change_post in bpy.app.handlers.frame_change_post:
            bpy.app.handlers.frame_change_post.remove(_gpu_frame_change_post)
        if _DRAW_HANDLE is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(_DRAW_HANDLE, "WINDOW")
            except (RuntimeError, ValueError):
                pass
            _DRAW_HANDLE = None
        saved_scene_name = None
        if _ACTIVE_SESSION is not None:
            saved_scene_name = _ACTIVE_SESSION.scene_name
            _ACTIVE_SESSION.close()
            _ACTIVE_SESSION = None
        sc = bpy.data.scenes.get(saved_scene_name) if saved_scene_name else None
        if sc is None and getattr(bpy, "context", None):
            sc = getattr(bpy.context, "scene", None)
        if sc is not None and hasattr(sc, "rbs_settings"):
            sc.rbs_settings.gpu_preview_active = False
            sc.rbs_settings.gpu_perf_summary = ""
            if restore_backend_prop:
                _set_backend_prop_silently(sc.rbs_settings, "BULLET_CPU")
        _tag_all_view3d_redraw()

    def refresh_active_gpu_colliders(context, armature, updated_names):
        """Replace the active preview's collider inputs while preserving solver state."""
        ses = _ACTIVE_SESSION
        scene = getattr(context, "scene", None)
        if (
            ses is None or scene is None or armature is None
            or scene.session_uid != ses._scene_uid
            or armature.session_uid != ses._armature_uid
            or not scene.rbs_settings.gpu_preview_active
        ):
            return None
        ses.refresh_colliders(context, armature, updated_names)
        _tag_all_view3d_redraw()
        return ses

    def refresh_active_gpu_session(context=None, armature=None):
        """Rebuild the live XPBD GPU preview session after topology/distance-limit edits."""
        ses = _ACTIVE_SESSION
        if ses is None:
            return None
        if armature is not None and ses.armature_name != armature.name:
            return ses
        ctx = context if context is not None else getattr(bpy, "context", None)
        arm = armature if armature is not None else bpy.data.objects.get(ses.armature_name)
        stop_gpu_preview(restore_backend_prop=False)
        if ctx is None or arm is None:
            return None
        try:
            return start_xpbd_preview(ctx, armature=arm, require_gpu_in_ui=False, live_names=ses.live_names)
        except RuntimeError:
            return None

    def hot_reload_active_gpu_params(context=None, armature=None):
        """Update live XPBD GPU session parameters in place, falling back to full rebuild on topology change."""
        ses = _ACTIVE_SESSION
        if ses is None:
            return None
        if armature is not None and ses.armature_name != armature.name:
            return ses
        ctx = context if context is not None else getattr(bpy, "context", None)
        arm = armature if armature is not None else bpy.data.objects.get(ses.armature_name)
        if ctx is None or arm is None:
            return None
        if not ses.hot_reload_params(ctx, arm):
            return refresh_active_gpu_session(ctx, armature=arm)
        _tag_all_view3d_redraw()
        return ses

    def on_solver_backend_updated(settings, context):
        if _SUPPRESS_BACKEND_CB or context is None or getattr(context, "scene", None) is None:
            return
        if has_bake(context.scene):
            if _ACTIVE_SESSION is not None or settings.gpu_preview_active:
                stop_gpu_preview(restore_backend_prop=False)
            _sync_bake_frame_range_from_cache(context.scene)
            gpu_cache.resume(context.scene)
            _tag_all_view3d_redraw()
            return
        if settings.frames_bake_running:
            return
        arm = resolve_target_armature(context)
        if settings.solver_backend == "BULLET_CPU":
            if _ACTIVE_SESSION is not None or settings.gpu_preview_active:
                stop_gpu_preview(restore_backend_prop=False)
            _resume_bullet_world(context.scene, arm)
            _apply_bake_frame_range(settings, context)
            return
        _sync_bullet_drape(context.scene)
        if arm is None or segments.append_error(context.scene, arm, segments.requested(settings)):
            return
        try:
            start_xpbd_preview(context, armature=arm, require_gpu_in_ui=True)
        except RuntimeError as exc:
            if "GPU compute shaders unavailable" in str(exc):
                _set_backend_prop_silently(settings, "BULLET_CPU")
                _resume_bullet_world(context.scene, arm)
            # Otherwise no rigid bodies on active armature yet; keep selected backend for export/later start.

    def on_gpu_live_drag_updated(settings, _context):
        if _ACTIVE_SESSION is not None and bool(settings.gpu_live_drag):
            _ensure_live_drag_timer()

    def on_gpu_preview_mode_updated(settings, _context):
        ses = _ACTIVE_SESSION
        if ses is None:
            return
        arm = bpy.data.objects.get(ses.armature_name)
        if arm is None:
            return
        mode = str(settings.gpu_preview_mode)
        if mode == "GPU_OVERLAY_ONLY":
            ses.restore_driven_bones(arm, unkeyed_only=True)
        else:
            ses.last_pos, ses.last_rot = ses.solver.read_poses()
            ses.readback_count += 1
            ses.apply_current_poses_to_armature(arm)
        _tag_all_view3d_redraw()

    def on_gpu_xpbd_params_updated(settings, _context):
        ses = _ACTIVE_SESSION
        if ses is not None:
            ses.rebuild_xpbd_params(settings)

    def on_gpu_auto_hide_proxies_updated(settings, _context):
        ses = _ACTIVE_SESSION
        if ses is not None:
            ses.sync_auto_hide_proxies(settings)
            _tag_all_view3d_redraw()

    @persistent
    def _rbs_gpu_load_pre(_dummy):
        stop_gpu_preview(restore_backend_prop=False)
        gpu_cache.suspend_all()
        dispose_gpu_caches()

    class AYARBS_OT_gpu_toggle_preview(bpy.types.Operator):
        bl_idname = "rbs.gpu_toggle_preview"
        bl_label = "Toggle GPU XPBD Live Preview"
        bl_description = "Start or stop real-time XPBD (GPU) preview (auto-pauses Bullet rigid-body world)"

        def execute(self, context):
            s = context.scene.rbs_settings
            if has_bake(context.scene) or s.frames_bake_running:
                self.report({"WARNING"}, _ui_text(context, "当前正在回放或写入缓存", "Cache playback or writing is active"))
                return {"CANCELLED"}
            if _ACTIVE_SESSION is not None:
                stop_gpu_preview(restore_backend_prop=True)
                self.report({"INFO"}, _ui_text(context, "已停止 GPU 实时预览并恢复 Bullet (CPU)", "Stopped GPU preview (restored Bullet CPU)"))
                return {"FINISHED"}
            arm = resolve_target_armature(context)
            if arm is None:
                self.report({"ERROR"}, _ui_text(context, "请先选中骨架。", "Select an armature first."))
                return {"CANCELLED"}
            try:
                ses = start_xpbd_preview(context, armature=arm, require_gpu_in_ui=True)
            except Exception as exc:
                _set_backend_prop_silently(s, "BULLET_CPU")
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
            _set_backend_prop_silently(s, "XPBD_GPU")
            self.report({"INFO"}, f"XPBD GPU Preview active ({ses.solver.backend_name}, Bullet paused)")
            return {"FINISHED"}

    def reset_active_gpu_session(scene, armature, bones):
        """Snap only the matching preview to the manually cleared chain pose."""
        session = _ACTIVE_SESSION
        if (session is None or scene.session_uid != session._scene_uid
                or armature.session_uid != session._armature_uid):
            return False
        # Live preview writes quaternions. Recover each original rotation mode
        # and keep the cleared channels as the baseline for stop/seek, without
        # restoring unrelated driven bones or re-evaluating the current frame.
        for bone in bones:
            saved = session.orig_poses.get(bone.name)
            if saved is not None:
                bone.rotation_mode = saved[0]
                session.orig_poses[bone.name] = (
                    saved[0], bone.rotation_quaternion.copy(),
                    bone.rotation_euler.copy(), bone.location.copy(),
                )
        session.snap_to_current_pose(armature, scene)
        _tag_all_view3d_redraw()
        return True

    class AYARBS_OT_gpu_reset_state(_ResetChainPose, bpy.types.Operator):
        bl_idname = "rbs.gpu_reset_state"
        bl_label = "Reset GPU XPBD State"

    class AYARBS_OT_gpu_bake_to_frames(bpy.types.Operator):
        """Compatibility entry point. Only an existing, reviewed cache may be written."""
        bl_idname = "rbs.gpu_bake_to_frames"
        bl_label = "Write GPU Cache to Keyframes"
        bl_options = {"INTERNAL"}

        def execute(self, context):
            if gpu_bake_cache_info(context) is None:
                self.report({"WARNING"}, _ui_text(context, "当前骨架没有 GPU 烘焙缓存", "No GPU cache on this armature"))
                return {"CANCELLED"}
            return bpy.ops.rbs.bake_to_frames()
