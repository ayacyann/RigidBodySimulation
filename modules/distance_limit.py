"""Two-bone maximum distance limit feature for Bullet (CPU) and XPBD (GPU).

For Bullet (CPU), each bone pair uses a 1-Link Telescoping Ball-Slider-Ball
mechanism:
  endpoint_a --(POINT)--> DISTANCE_LINK --(GENERIC X-slider)--> endpoint_b

This enforces a true spherical upper distance bound ``dist <= d0 * multiplier``
with zero rotational torque, free inward folding, and clean zero-crossing.

For XPBD (GPU / NumPy fallback), ``unity_bridge.py`` reads the ``SLIDER_LIMIT``
metadata into ``auxiliaryConstraints.distanceLimits`` and ``gpu_solver.py``
enforces the unilateral Euclidean constraint directly inside
``_GLSL_SOLVE_JOINTS`` / ``NumpyXpbdSolver.step()``.
"""

from __future__ import annotations

import math
import re

try:
    import bpy
    from bpy.props import StringProperty
    from mathutils import Quaternion, Vector
except ImportError:  # pragma: no cover - pure-Python unit tests
    bpy = None
    StringProperty = None
    Quaternion = None
    Vector = None

try:
    import gpu
except ImportError:  # pragma: no cover - pure-Python unit tests
    gpu = None


# ---------------------------------------------------------------------------
# Pure-Python helpers (usable without Blender)
# ---------------------------------------------------------------------------

def canonical_bone_pair(bone_a: str, bone_b: str) -> tuple[str, str]:
    """Return ``(bone_a, bone_b)`` sorted deterministically."""
    a, b = str(bone_a), str(bone_b)
    return (a, b) if a <= b else (b, a)


def distance_limit_id(armature_name: str, bone_a: str, bone_b: str) -> str:
    """Return a canonical ID shared by all generated objects of one distance pair."""
    b1, b2 = canonical_bone_pair(bone_a, bone_b)
    return f"{armature_name}|{b1}|{b2}"


def compute_slider_x_limits(
    d_bullet: float, max_distance: float, min_distance: float = 0.0
) -> tuple[float, float]:
    """Compute Bullet GENERIC linear-X bounds for the telescoping slider joint.

    The slider pivot starts at endpoint B, offset ``+d_bullet`` along local +X
    from the link origin at endpoint A. Allowing local-X displacement in
    ``[-(d_bullet + max_distance), max_distance - d_bullet]`` lets endpoint B
    move anywhere inside the sphere of radius ``max_distance`` centered at A.
    When ``min_distance > 0``, the lower bound becomes ``min_distance - d_bullet``
    to form a spherical shell ``[min_distance, max_distance]``.
    """
    db = max(float(d_bullet), 0.0)
    dm = max(float(max_distance), 0.0)
    dmin = min(max(float(min_distance), 0.0), dm)
    if dmin > 1e-6:
        return (dmin - db, dm - db)
    return (-(db + dm), dm - db)


def compute_link_mass(mass_a: float, mass_b: float) -> float:
    """Choose a light, stable mass for the telescoping ``DISTANCE_LINK`` body."""
    positives = [float(m) for m in (mass_a, mass_b) if float(m) > 0.0]
    min_mass = min(positives) if positives else 0.5
    return max(0.02, min(0.20, 0.16 * min_mass))


def _extract_int_tokens(name: str) -> tuple[int, ...]:
    return tuple(int(m) for m in re.findall(r"\d+", str(name)))


def _natural_sort_key(name: str):
    parts = re.split(r"(\d+)", str(name))
    return tuple((0, int(p)) if p.isdigit() else (1, p.lower()) for p in parts if p)


def extract_chain_segment_numbers(bone_names: list[str], root_name: str | None = None) -> list[int | None]:
    """Extract the per-segment integer index along one ordered bone chain.

    Handles trailing numbers (``Skirt_L_1..3``), MMD row-col names
    (``Skirt_1_0..Skirt_3_0`` vs ``Skirt_1_1..Skirt_3_1``), Blender duplicate
    suffixes (``Skirt_01, Skirt_01.001, Skirt_01.002``), single-bone chains
    disambiguated by ``root_name``, and unnumbered chains.
    """
    if not bone_names:
        return []
    body_tokens = [_extract_int_tokens(n) for n in bone_names]
    lengths = {len(t) for t in body_tokens}

    # Case 1: Uniform integer token count across the chain.
    if len(lengths) == 1:
        m = next(iter(lengths))
        if m == 0:
            return [None] * len(bone_names)
        varying_cols = [c for c in range(m) if len({t[c] for t in body_tokens}) > 1]
        if varying_cols:
            unique_cols = [c for c in varying_cols if len({t[c] for t in body_tokens}) == len(body_tokens)]
            best_col = (unique_cols[-1] if unique_cols else varying_cols[-1])
            return [t[best_col] for t in body_tokens]
        if len(bone_names) == 1 and root_name:
            root_tok = _extract_int_tokens(root_name)
            if len(root_tok) == m:
                diff_cols = [c for c in range(m) if body_tokens[0][c] != root_tok[c]]
                if diff_cols:
                    return [body_tokens[0][diff_cols[-1]]]
        return [t[-1] for t in body_tokens]

    # Case 2: Non-uniform token counts (e.g. unsuffixed base bone + .001/.002).
    if not any(body_tokens):
        return [None] * len(bone_names)
    min_len = min(lengths)
    if all(len(t) >= min_len for t in body_tokens) and len({t[:min_len] for t in body_tokens}) == 1:
        return [t[min_len] if len(t) > min_len else 0 for t in body_tokens]

    return [t[-1] if t else None for t in body_tokens]


def match_chain_bone_pairs(
    chain_a: list[str],
    chain_b: list[str],
    mode: str = "CHAIN_NUMBER",
    root_a: str | None = None,
    root_b: str | None = None,
) -> tuple[list[tuple[str, str]], dict]:
    """Pair child bones between two ordered chains by number or ordinal index."""
    if mode == "CHAIN_ORDER":
        pairs = [(a, b) for a, b in zip(chain_a, chain_b) if a != b]
        return pairs, {}

    nums_a = extract_chain_segment_numbers(chain_a, root_name=root_a)
    nums_b = extract_chain_segment_numbers(chain_b, root_name=root_b)
    buckets_b: dict[int, list[str]] = {}
    for b, nb in zip(chain_b, nums_b):
        if nb is not None:
            buckets_b.setdefault(nb, []).append(b)
    pairs: list[tuple[str, str]] = []
    for a, na in zip(chain_a, nums_a):
        if na is None:
            continue
        bucket = buckets_b.get(na)
        if not bucket:
            continue
        b = bucket.pop(0)
        if a != b:
            pairs.append((a, b))
    return pairs, {"nums_a": nums_a, "nums_b": nums_b}


def has_distinct_root_numbers(chain_entries: list[dict]) -> bool:
    """Return True when 3+ chains have unique distinguishing numeric root indices."""
    if len(chain_entries) <= 2:
        return True
    key_names = [str(e.get("root_name") or e.get("start_bone") or "") for e in chain_entries]
    nums = extract_chain_segment_numbers(key_names)
    return all(n is not None for n in nums) and len(set(nums)) == len(nums)


def sort_chains_by_root_number(chain_entries: list[dict]) -> list[dict]:
    """Sort 3+ chains naturally by their distinguishing root bone number."""
    if len(chain_entries) <= 2:
        return list(chain_entries)
    key_names = [str(e.get("root_name") or e.get("start_bone") or "") for e in chain_entries]
    nums = extract_chain_segment_numbers(key_names)
    indexed = []
    for entry, num, key_name in zip(chain_entries, nums, key_names):
        if num is not None:
            sort_key = (0, int(num), _natural_sort_key(key_name))
        else:
            sort_key = (1, 0, _natural_sort_key(key_name))
        indexed.append((sort_key, entry))
    indexed.sort(key=lambda item: item[0])
    return [entry for _k, entry in indexed]


def build_chain_pair_sequence(sorted_chains: list[dict], close_loop: bool = False) -> list[tuple[dict, dict]]:
    """Build adjacent chain pairs and optionally close the loop for 3+ chains."""
    n = len(sorted_chains)
    if n < 2:
        return []
    pairs = [(sorted_chains[i], sorted_chains[i + 1]) for i in range(n - 1)]
    if close_loop and n >= 3:
        pairs.append((sorted_chains[-1], sorted_chains[0]))
    return pairs


def build_nearest_chain_pairs(
    chain_entries: list[dict],
    neighbor_count: int = 2,
    max_secondary_ratio: float = 2.5,
    allow_layered: bool = False,
) -> list[tuple[dict, dict]]:
    """Connect each chain to its nearest 3D neighbors using a guarded k-NN graph.

    When ``allow_layered`` is False (default), uses a Gabriel diametric-sphere
    check to prevent endpoint skip-edges (``A--C`` over ``B``), diagonal
    criss-crosses in grids, and jumps across wide open gaps.

    When ``allow_layered`` is True, relaxes the Gabriel check to a narrow
    collinearity cone (~160 deg) so staggered multi-layer skirts or hair link
    both cross-layer and same-layer neighbors when ``neighbor_count >= 3``,
    while still rejecting collinear skip-edges and wide gaps.
    """
    n = len(chain_entries)
    if n < 2:
        return []
    if n == 2:
        return [(chain_entries[0], chain_entries[1])]

    k = max(1, min(int(neighbor_count), 6))
    pts = [tuple(float(v) for v in e.get("pos", (0.0, 0.0, 0.0))) for e in chain_entries]
    d2 = [[0.0] * n for _ in range(n)]
    for i in range(n):
        pi = pts[i]
        for j in range(i + 1, n):
            pj = pts[j]
            dx = pi[0] - pj[0]
            dy = pi[1] - pj[1]
            dz = pi[2] - pj[2]
            dist_sq = dx * dx + dy * dy + dz * dz
            d2[i][j] = dist_sq
            d2[j][i] = dist_sq

    ratio_sq = max(float(max_secondary_ratio), 1.0) ** 2
    edge_set: set[tuple[int, int]] = set()
    for i in range(n):
        candidates = sorted((j for j in range(n) if j != i), key=lambda j: (d2[i][j], j))
        d1_sq = 0.0
        for j in candidates:
            if d2[i][j] > 1e-12:
                d1_sq = d2[i][j]
                break
        picked = 0
        for j in candidates:
            if picked >= k:
                break
            dij_sq = d2[i][j]
            # Secondary gap guard: avoid jumping across face / twin-tail gaps.
            if picked >= 1 and d1_sq > 1e-12 and dij_sq > ratio_sq * d1_sq:
                break
            occluded = False
            if allow_layered:
                pi = pts[i]
                pj = pts[j]
                for m in range(n):
                    if m == i or m == j:
                        continue
                    dim_sq = d2[i][m]
                    djm_sq = d2[j][m]
                    if dim_sq >= dij_sq or djm_sq >= dij_sq:
                        continue
                    denom = math.sqrt(dim_sq * djm_sq)
                    if denom <= 1e-12:
                        continue
                    pm = pts[m]
                    dot_v = (
                        (pi[0] - pm[0]) * (pj[0] - pm[0])
                        + (pi[1] - pm[1]) * (pj[1] - pm[1])
                        + (pi[2] - pm[2]) * (pj[2] - pm[2])
                    )
                    if (dot_v / denom) <= -0.94:
                        occluded = True
                        break
            else:
                # Gabriel non-occlusion check: skip if any third chain lies inside the i-j diametric sphere.
                thresh = (1.0 + 1e-4) * dij_sq
                for m in range(n):
                    if m == i or m == j:
                        continue
                    if d2[i][m] + d2[j][m] <= thresh:
                        occluded = True
                        break
            if occluded:
                continue
            edge_set.add((i, j) if i < j else (j, i))
            picked += 1

    return [(chain_entries[a], chain_entries[b]) for a, b in sorted(edge_set)]


# ---------------------------------------------------------------------------
# Blender-dependent helpers & operators
# ---------------------------------------------------------------------------

if bpy is not None:
    from .core import (
        DISTANCE_ANCHOR_PREFIX,
        DISTANCE_CONSTRAINT_PREFIX,
        DISTANCE_LINK_PREFIX,
        DISTANCE_OBJECT_KINDS,
        NO_BITS,
        _add_rigidbody,
        _activate,
        _bone_points,
        _bone_world_rotation,
        _cleanup_unused_shared_constraint_mesh,
        _ensure_world,
        _find_body_proxy,
        _flatten_matrix,
        _invalidate_ui_cache,
        _link_to_physics_root,
        _normalize_rigid_body_animation,
        _preserve_object_mode,
        _rebuild_follow_object_cache,
        _remove_nonphysics_rigid_bodies,
        _remove_object_and_orphan_data,
        _selected_bone_names,
        _set_display_visibility,
        _set_mask,
        _shared_constraint_mesh,
        _suspend_follow_handlers,
        _ui_text,
        _armature_distance_limits_cached,
        physics_collections,
    )

    _DIST_DRAW_HANDLE = None
    _DIST_LINE_SHADER = None
    _DIST_TAIL_REST_CACHE = {}

    def _get_dist_line_shader():
        global _DIST_LINE_SHADER
        if _DIST_LINE_SHADER is None and gpu is not None:
            _DIST_LINE_SHADER = gpu.shader.from_builtin("UNIFORM_COLOR")
        return _DIST_LINE_SHADER

    def _rest_tail_distances_cached(arm, dist_limits):
        cache_key = (arm.name, len(dist_limits), len(bpy.data.objects))
        cached = _DIST_TAIL_REST_CACHE.get(arm.name)
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        data_bones = arm.data.bones
        dists = {}
        for did, ba, bb, _mult, _d0, _dmax, _mm, _dmin in dist_limits:
            db_a = data_bones.get(ba)
            db_b = data_bones.get(bb)
            if db_a is not None and db_b is not None:
                dists[did] = float((db_b.tail_local - db_a.tail_local).length)
        _DIST_TAIL_REST_CACHE[arm.name] = (cache_key, dists)
        return dists

    def _draw_distance_limit_viewport_lines():
        """Draw color-coded distance limit lines in the 3D Viewport."""
        if gpu is None or getattr(bpy.app, "background", False):
            return
        ctx = getattr(bpy, "context", None)
        scene = getattr(ctx, "scene", None) if ctx is not None else None
        settings = getattr(scene, "rbs_settings", None) if scene is not None else None
        if settings is None or not bool(getattr(settings, "show_distance_limit_lines", True)):
            return
        if (
            bool(getattr(settings, "gpu_preview_active", False))
            and str(getattr(settings, "gpu_preview_mode", "")) == "GPU_OVERLAY_ONLY"
        ):
            return

        arm = getattr(ctx, "object", None)
        if arm is None or arm.type != "ARMATURE":
            try:
                from . import gpu_solver as _gs
                ses = getattr(_gs, "_ACTIVE_SESSION", None)
                arm = bpy.data.objects.get(ses.armature_name) if ses is not None else None
            except Exception:
                arm = None
        if arm is None or arm.type != "ARMATURE" or arm.pose is None:
            return

        dist_limits = _armature_distance_limits_cached(arm)
        if not dist_limits:
            return

        filter_sel = bool(getattr(settings, "distance_limit_filter_selected", False))
        sel_names = set(_selected_bone_names(ctx, arm)) if filter_sel else None
        tail_guard = bool(getattr(settings, "distance_limit_tail_guard", True))
        arm_w = arm.matrix_world
        arm_scale = arm_w.to_scale()
        uniform_scale = (
            abs(arm_scale.x - arm_scale.y) < 1e-4
            and abs(arm_scale.y - arm_scale.z) < 1e-4
        )
        scale_f = float(arm_scale.x) if uniform_scale else 1.0
        rest_tails = _rest_tail_distances_cached(arm, dist_limits) if (tail_guard and uniform_scale) else None
        pose_bones = arm.pose.bones
        data_bones = arm.data.bones
        mid_cache = {}
        tail_cache = {}

        normal_coords = []
        stretched_coords = []
        compressed_coords = []
        for did, ba, bb, mult, _d0, dmax, min_mult, dmin in dist_limits:
            if sel_names is not None and ba not in sel_names and bb not in sel_names:
                continue
            ma = mid_cache.get(ba)
            if ma is None:
                pb_a = pose_bones.get(ba)
                if pb_a is None:
                    continue
                ma = arm_w @ ((pb_a.head + pb_a.tail) * 0.5)
                mid_cache[ba] = ma
            mb = mid_cache.get(bb)
            if mb is None:
                pb_b = pose_bones.get(bb)
                if pb_b is None:
                    continue
                mb = arm_w @ ((pb_b.head + pb_b.tail) * 0.5)
                mid_cache[bb] = mb
            cur_dist = (mb - ma).length
            stretched = cur_dist > float(dmax) * 1.02
            compressed = float(dmin) > 1e-5 and cur_dist < float(dmin) * 0.98
            if not stretched and not compressed and tail_guard:
                if rest_tails is not None:
                    dt0 = rest_tails.get(did, 0.0) * scale_f
                else:
                    db_a = data_bones.get(ba)
                    db_b = data_bones.get(bb)
                    dt0 = (
                        ((arm_w @ db_b.tail_local) - (arm_w @ db_a.tail_local)).length
                        if (db_a is not None and db_b is not None)
                        else 0.0
                    )
                if dt0 > 1e-4:
                    ta = tail_cache.get(ba)
                    if ta is None:
                        ta = arm_w @ pose_bones[ba].tail
                        tail_cache[ba] = ta
                    tb = tail_cache.get(bb)
                    if tb is None:
                        tb = arm_w @ pose_bones[bb].tail
                        tail_cache[bb] = tb
                    tail_dist = (tb - ta).length
                    stretched = tail_dist > dt0 * float(mult) * 1.02
                    compressed = float(min_mult) > 1e-4 and tail_dist < dt0 * float(min_mult) * 0.98
            p0 = (ma.x, ma.y, ma.z)
            p1 = (mb.x, mb.y, mb.z)
            if stretched:
                stretched_coords.append(p0)
                stretched_coords.append(p1)
            elif compressed:
                compressed_coords.append(p0)
                compressed_coords.append(p1)
            else:
                normal_coords.append(p0)
                normal_coords.append(p1)

        if not normal_coords and not stretched_coords and not compressed_coords:
            return

        from gpu_extras.batch import batch_for_shader
        sh = _get_dist_line_shader()
        if sh is None:
            return
        try:
            gpu.state.blend_set("ALPHA")
            if normal_coords:
                batch_n = batch_for_shader(sh, "LINES", {"pos": normal_coords})
                gpu.state.line_width_set(2.0)
                sh.bind()
                sh.uniform_float("color", (1.0, 0.72, 0.18, 0.85))
                batch_n.draw(sh)
            if compressed_coords:
                batch_c = batch_for_shader(sh, "LINES", {"pos": compressed_coords})
                gpu.state.line_width_set(3.0)
                sh.bind()
                sh.uniform_float("color", (0.20, 0.75, 1.0, 0.95))
                batch_c.draw(sh)
            if stretched_coords:
                batch_s = batch_for_shader(sh, "LINES", {"pos": stretched_coords})
                gpu.state.line_width_set(3.0)
                sh.bind()
                sh.uniform_float("color", (1.0, 0.22, 0.18, 0.95))
                batch_s.draw(sh)
        finally:
            gpu.state.line_width_set(1.0)
            gpu.state.blend_set("NONE")

    def ensure_distance_overlay_handler():
        """Register the 3D Viewport distance-limit line draw handler once."""
        global _DIST_DRAW_HANDLE
        if gpu is None or bpy is None or getattr(bpy.app, "background", False):
            return
        if _DIST_DRAW_HANDLE is not None:
            return
        try:
            _DIST_DRAW_HANDLE = bpy.types.SpaceView3D.draw_handler_add(
                _draw_distance_limit_viewport_lines, (), "WINDOW", "POST_VIEW"
            )
        except Exception:
            _DIST_DRAW_HANDLE = None

    def remove_distance_overlay_handler():
        """Remove the 3D Viewport distance-limit line draw handler cleanly."""
        global _DIST_DRAW_HANDLE, _DIST_LINE_SHADER
        _DIST_LINE_SHADER = None
        _DIST_TAIL_REST_CACHE.clear()
        if _DIST_DRAW_HANDLE is None or bpy is None:
            _DIST_DRAW_HANDLE = None
            return
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_DIST_DRAW_HANDLE, "WINDOW")
        except (RuntimeError, ValueError):
            pass
        _DIST_DRAW_HANDLE = None

    def _align_x_to_dir(direction):
        """Return a unit quaternion rotating local +X to unit vector ``direction``."""
        length = direction.length
        if length < 1e-8:
            return Quaternion((1.0, 0.0, 0.0, 0.0))
        u = direction / length
        if u.x < -0.9999:
            return Quaternion((0.0, 0.0, 0.0, 1.0))
        return Vector((1.0, 0.0, 0.0)).rotation_difference(u).normalized()

    def _find_anchor_proxy(armature, bone_name):
        for obj in bpy.data.objects:
            if (
                obj.get("rbs_generated")
                and obj.get("rbs_kind") == "ANCHOR"
                and obj.get("rbs_armature") == armature.name
                and obj.get("rbs_bone") == bone_name
                and obj.rigid_body is not None
            ):
                return obj
        return None

    def _find_distance_objects(armature_name, dist_id):
        return [
            obj for obj in bpy.data.objects
            if obj.get("rbs_generated")
            and obj.get("rbs_armature") == armature_name
            and obj.get("rbs_kind") in DISTANCE_OBJECT_KINDS
            and str(obj.get("rbs_dist_id", "") or "") == dist_id
        ]

    def _find_slider_constraint(armature_name, dist_id):
        for obj in bpy.data.objects:
            if (
                obj.get("rbs_generated")
                and obj.get("rbs_armature") == armature_name
                and obj.get("rbs_kind") == "DISTANCE_CONSTRAINT"
                and obj.get("rbs_dist_role") == "SLIDER_LIMIT"
                and str(obj.get("rbs_dist_id", "") or "") == dist_id
            ):
                return obj
        return None

    def _resolve_selected_chains(armature, selected_bone_names):
        """Resolve selected root or body bones to ordered dynamic bone slices per chain."""
        bodies_by_chain = {}
        root_by_chain = {}
        anchor_chains_by_bone = {}
        body_chain_by_bone = {}
        for obj in bpy.data.objects:
            if not obj.get("rbs_generated") or obj.get("rbs_armature") != armature.name:
                continue
            cid = str(obj.get("rbs_chain_id", "") or "")
            if not cid:
                continue
            kind = obj.get("rbs_kind")
            bname = str(obj.get("rbs_bone", "") or "")
            if kind == "ANCHOR":
                root_by_chain[cid] = bname
                if bname:
                    anchor_chains_by_bone.setdefault(bname, []).append(cid)
            elif kind == "BODY":
                idx = int(obj.get("rbs_chain_index", 0) or 0)
                bodies_by_chain.setdefault(cid, []).append((idx, bname))
                if bname:
                    body_chain_by_bone[bname] = (cid, idx)

        for cid, items in bodies_by_chain.items():
            items.sort(key=lambda item: (item[0], item[1]))
            if cid not in root_by_chain:
                parts = cid.split("|")
                root_by_chain[cid] = parts[1] if len(parts) >= 2 else ""

        chosen_start = {}
        chosen_order = []
        for bname in selected_bone_names:
            if bname in anchor_chains_by_bone:
                for cid in anchor_chains_by_bone[bname]:
                    if cid not in chosen_start:
                        chosen_order.append(cid)
                        chosen_start[cid] = (0, bname)
                    elif 0 < chosen_start[cid][0]:
                        chosen_start[cid] = (0, bname)
            elif bname in body_chain_by_bone:
                cid, idx = body_chain_by_bone[bname]
                if cid not in chosen_start:
                    chosen_order.append(cid)
                    chosen_start[cid] = (idx, bname)
                elif idx < chosen_start[cid][0]:
                    chosen_start[cid] = (idx, bname)

        result = []
        for cid in chosen_order:
            start_idx, start_bone = chosen_start[cid]
            bones_slice = [bn for idx, bn in bodies_by_chain.get(cid, ()) if idx >= start_idx and bn]
            if not bones_slice:
                continue
            root_name = root_by_chain.get(cid, "")
            # Average root dynamic BODY and mid-chain BODY so layered skirts sharing a tight waist separate cleanly.
            pos_vec = None
            first_bone = bones_slice[0]
            first_body = _find_body_proxy(armature, first_bone)
            pos_first = _endpoint_world_pos(armature, first_body, first_bone) if first_body is not None else None
            if len(bones_slice) >= 2:
                mid_bone = bones_slice[len(bones_slice) // 2]
                mid_body = _find_body_proxy(armature, mid_bone)
                pos_mid = _endpoint_world_pos(armature, mid_body, mid_bone) if mid_body is not None else None
                if pos_first is not None and pos_mid is not None:
                    pos_vec = (pos_first + pos_mid) * 0.5
                else:
                    pos_vec = pos_first if pos_first is not None else pos_mid
            else:
                pos_vec = pos_first
            if pos_vec is None and root_name:
                anc = _find_anchor_proxy(armature, root_name)
                if anc is not None:
                    pos_vec = _endpoint_world_pos(armature, anc, root_name)
            if pos_vec is None:
                pb = armature.pose.bones.get(first_bone)
                if pb is not None:
                    head, tail, _delta, _length = _bone_points(armature, pb)
                    pos_vec = (head + tail) * 0.5
            pos_tuple = (float(pos_vec.x), float(pos_vec.y), float(pos_vec.z)) if pos_vec is not None else (0.0, 0.0, 0.0)
            result.append({
                "chain_id": cid,
                "root_name": root_name,
                "start_bone": start_bone,
                "bones": bones_slice,
                "pos": pos_tuple,
            })
        return result

    def _resolve_pairs_for_selection(
        armature,
        selected,
        match_mode,
        close_loop=False,
        neighbor_count=2,
        allow_layered=False,
    ):
        """Resolve bone pairs and metadata for the selected bones and matching mode."""
        if match_mode == "SELECTED_PAIR":
            if len(selected) != 2:
                return [], {"error": "NEED_TWO_BONES"}
            b1, b2 = selected[0], selected[1]
            if _find_body_proxy(armature, b1) is None and _find_body_proxy(armature, b2) is None:
                if _find_anchor_proxy(armature, b1) is not None and _find_anchor_proxy(armature, b2) is not None:
                    return [], {"error": "BOTH_ARE_ROOTS"}
                return [], {"error": "NO_DYNAMIC_BODY"}
            return [(b1, b2)], {"chains": 0, "chain_pairs": 0}

        chains = _resolve_selected_chains(armature, selected)
        if len(chains) < 2:
            return [], {"error": "NEED_TWO_CHAINS"}

        if match_mode == "CHAIN_NEAREST":
            chain_pairs = build_nearest_chain_pairs(
                chains,
                neighbor_count=neighbor_count,
                allow_layered=allow_layered,
            )
            pairs = []
            seen = set()
            for ca, cb in chain_pairs:
                matched, _ = match_chain_bone_pairs(
                    ca["bones"],
                    cb["bones"],
                    mode="CHAIN_NUMBER",
                    root_a=ca["root_name"],
                    root_b=cb["root_name"],
                )
                min_half = max(1, min(len(ca["bones"]), len(cb["bones"])) // 2)
                if len(matched) < min_half:
                    matched, _ = match_chain_bone_pairs(
                        ca["bones"],
                        cb["bones"],
                        mode="CHAIN_ORDER",
                    )
                for ba, bb in matched:
                    key = canonical_bone_pair(ba, bb)
                    if key not in seen:
                        seen.add(key)
                        pairs.append((ba, bb))
            if not pairs:
                return [], {"error": "NO_NUMBER_MATCH", "chains": len(chains)}
            return pairs, {"chains": len(chains), "chain_pairs": len(chain_pairs), "mode": "CHAIN_NEAREST"}

        use_spatial = (len(chains) >= 3) and (not has_distinct_root_numbers(chains))
        if use_spatial:
            chain_pairs = build_nearest_chain_pairs(
                chains,
                neighbor_count=neighbor_count,
                allow_layered=allow_layered,
            )
            chain_count = len(chains)
        else:
            ordered_chains = sort_chains_by_root_number(chains)
            chain_pairs = build_chain_pair_sequence(ordered_chains, close_loop=close_loop)
            chain_count = len(ordered_chains)
        pairs = []
        seen = set()
        sample_info = None
        for ca, cb in chain_pairs:
            matched, info = match_chain_bone_pairs(
                ca["bones"],
                cb["bones"],
                mode=match_mode,
                root_a=ca["root_name"],
                root_b=cb["root_name"],
            )
            if sample_info is None and info:
                sample_info = info
            for ba, bb in matched:
                key = canonical_bone_pair(ba, bb)
                if key not in seen:
                    seen.add(key)
                    pairs.append((ba, bb))
        if not pairs:
            return [], {"error": "NO_NUMBER_MATCH", "chains": chain_count, "sample_info": sample_info}
        return pairs, {
            "chains": chain_count,
            "chain_pairs": len(chain_pairs),
            "used_spatial_fallback": use_spatial,
        }

    def _make_distance_anchor(armature, pose_bone, collection, dist_id, initial_world_matrix):
        """Create a hidden kinematic anchor following ``pose_bone`` imperatively."""
        name = f"{DISTANCE_ANCHOR_PREFIX}{armature.name}_{pose_bone.name}"
        anchor = bpy.data.objects.new(name, _shared_constraint_mesh())
        collection.objects.link(anchor)
        _link_to_physics_root(anchor)
        anchor.parent = None
        anchor.parent_type = "OBJECT"
        anchor.parent_bone = ""
        anchor.rotation_mode = "QUATERNION"
        init_mat = initial_world_matrix.copy()
        anchor.matrix_world = init_mat
        rb = _add_rigidbody(anchor, "PASSIVE")
        anchor.matrix_world = init_mat
        bpy.context.view_layer.update()
        rb.kinematic = True
        rb.collision_shape = "BOX"
        _set_mask(rb, NO_BITS)
        _set_display_visibility(anchor, False)

        follow_base = armature.matrix_world @ pose_bone.matrix
        anchor["rbs_generated"] = True
        anchor["rbs_kind"] = "DISTANCE_ANCHOR"
        anchor["rbs_armature"] = armature.name
        anchor["rbs_bone"] = pose_bone.name
        anchor["rbs_dist_id"] = dist_id
        anchor["rbs_follow_mode"] = "DYNAMIC_ROOT"
        anchor["rbs_follow_bone"] = pose_bone.name
        anchor["rbs_initial_world_matrix"] = _flatten_matrix(init_mat)
        anchor["rbs_root_follow_matrix"] = _flatten_matrix(follow_base.inverted_safe() @ init_mat)
        return anchor

    def _make_distance_link(name, location, rot_q, collection, mass, armature_name, dist_id, bone_a, bone_b):
        """Create the lightweight non-colliding dynamic link body for Bullet."""
        link = bpy.data.objects.new(name, _shared_constraint_mesh())
        collection.objects.link(link)
        _link_to_physics_root(link)
        link.rotation_mode = "QUATERNION"
        link.rotation_quaternion = rot_q
        link.location = location
        rb = _add_rigidbody(link, "ACTIVE")
        rb.kinematic = False
        link.rotation_mode = "QUATERNION"
        link.rotation_quaternion = rot_q
        link.location = location
        bpy.context.view_layer.update()
        rb.collision_shape = "BOX"
        rb.mass = float(mass)
        rb.linear_damping = 0.0
        rb.angular_damping = 0.5
        _set_mask(rb, NO_BITS)
        _set_display_visibility(link, False)
        link["rbs_generated"] = True
        link["rbs_kind"] = "DISTANCE_LINK"
        link["rbs_armature"] = armature_name
        link["rbs_dist_id"] = dist_id
        link["rbs_bone_a"] = bone_a
        link["rbs_bone_b"] = bone_b
        return link

    def _make_distance_constraint(name, ctype, obj1, obj2, location, rot_q, collection, armature_name, dist_id, role, bone_a, bone_b):
        """Create a rigid-body constraint helper without a rigid_body component."""
        helper = bpy.data.objects.new(name, _shared_constraint_mesh())
        helper.rotation_mode = "QUATERNION"
        helper.location = location
        helper.rotation_quaternion = rot_q
        collection.objects.link(helper)
        _link_to_physics_root(helper)
        _activate(helper)
        bpy.ops.rigidbody.constraint_add()
        if helper.rigid_body is not None:
            bpy.ops.rigidbody.object_remove()
        helper.location = location
        helper.rotation_mode = "QUATERNION"
        helper.rotation_quaternion = rot_q
        bpy.context.view_layer.update()
        con = helper.rigid_body_constraint
        con.type = ctype
        con.object1 = obj1
        con.object2 = obj2
        con.disable_collisions = True
        if hasattr(con, "use_override_solver_iterations"):
            con.use_override_solver_iterations = True
            con.solver_iterations = 50
        _set_display_visibility(helper, False)
        helper["rbs_generated"] = True
        helper["rbs_kind"] = "DISTANCE_CONSTRAINT"
        helper["rbs_dist_role"] = role
        helper["rbs_armature"] = armature_name
        helper["rbs_dist_id"] = dist_id
        helper["rbs_bone_a"] = bone_a
        helper["rbs_bone_b"] = bone_b
        return helper

    def _endpoint_world_pos(armature, obj, bone_name):
        """Return reliable world position for a proxy, falling back to its bone midpoint."""
        if obj is not None:
            pos = obj.matrix_world.translation.copy()
            if pos.length_squared > 1e-10:
                return pos
        pb = armature.pose.bones.get(bone_name)
        if pb is not None:
            head, tail, _delta, _length = _bone_points(armature, pb)
            return (head + tail) * 0.5
        return obj.matrix_world.translation.copy() if obj is not None else Vector((0.0, 0.0, 0.0))

    def _endpoint_anchor_world_pos(armature, obj, bone_name, use_tail=False):
        """Return bone-tail or midpoint world position for a proxy endpoint."""
        if use_tail and obj is not None and obj.get("rbs_kind") == "BODY":
            full_len = float(obj.get("rbs_full_length", 0.0) or 0.0)
            if obj.matrix_world.translation.length_squared > 1e-10 and full_len > 1e-4:
                return obj.matrix_world @ Vector((0.0, 0.5 * full_len, 0.0))
            pb = armature.pose.bones.get(bone_name)
            if pb is not None:
                _head, tail, _delta, _length = _bone_points(armature, pb)
                return tail
        return _endpoint_world_pos(armature, obj, bone_name)

    def _resolve_endpoint(armature, bone_name, body_coll, dist_id):
        """Resolve an existing BODY/ANCHOR proxy or create a kinematic DISTANCE_ANCHOR."""
        body = _find_body_proxy(armature, bone_name)
        if body is not None:
            return body, _endpoint_world_pos(armature, body, bone_name), True, float(body.rigid_body.mass), False
        anchor = _find_anchor_proxy(armature, bone_name)
        if anchor is not None:
            return anchor, _endpoint_world_pos(armature, anchor, bone_name), False, 0.0, False
        pose_bone = armature.pose.bones.get(bone_name)
        if pose_bone is None:
            return None, None, False, 0.0, False
        head, tail, _delta, _length = _bone_points(armature, pose_bone)
        midpoint = (head + tail) * 0.5
        init_mat = _bone_world_rotation(armature, pose_bone).to_matrix().to_4x4()
        init_mat.translation = midpoint
        dist_anchor = _make_distance_anchor(armature, pose_bone, body_coll, dist_id, init_mat)
        return dist_anchor, midpoint, False, 0.0, True

    def _existing_group_for_update(armature, dist_id, b1, b2, expected_anchor_mode=None):
        """Return existing ``(slider, anchor_pt, link, ep_a, ep_b)`` if valid for in-place update."""
        objs = _find_distance_objects(armature.name, dist_id)
        if not objs:
            return None
        slider = None
        anchor_pt = None
        link = None
        for obj in objs:
            kind = obj.get("rbs_kind")
            if kind == "DISTANCE_LINK" and obj.rigid_body is not None:
                link = obj
            elif kind == "DISTANCE_CONSTRAINT" and obj.rigid_body_constraint is not None:
                role = obj.get("rbs_dist_role")
                if role == "SLIDER_LIMIT":
                    slider = obj
                elif role == "ANCHOR_POINT":
                    anchor_pt = obj
        if slider is None or anchor_pt is None or link is None:
            return None
        if expected_anchor_mode is not None:
            if str(slider.get("rbs_dist_anchor_mode", "MID")) != str(expected_anchor_mode):
                return None
        ep_a = bpy.data.objects.get(str(slider.get("rbs_endpoint_a", "") or ""))
        ep_b = bpy.data.objects.get(str(slider.get("rbs_endpoint_b", "") or ""))
        if ep_a is None or ep_b is None or ep_a.rigid_body is None or ep_b.rigid_body is None:
            return None
        if anchor_pt.rigid_body_constraint.object1 != ep_a or anchor_pt.rigid_body_constraint.object2 != link:
            return None
        if slider.rigid_body_constraint.object1 != link or slider.rigid_body_constraint.object2 != ep_b:
            return None
        cur_a = _find_body_proxy(armature, b1) or _find_anchor_proxy(armature, b1)
        cur_b = _find_body_proxy(armature, b2) or _find_anchor_proxy(armature, b2)
        if cur_a is not None and cur_a != ep_a:
            return None
        if cur_b is not None and cur_b != ep_b:
            return None
        return (slider, anchor_pt, link, ep_a, ep_b)

    def create_or_update_distance_limit(
        context,
        armature,
        bone_a,
        bone_b,
        multiplier,
        preserve_initial_distance=True,
        initial_distance_override=None,
        use_tail_anchor=None,
        min_multiplier=None,
    ):
        """Create or update a two-bone min/max distance limit for ``(bone_a, bone_b)``."""
        if armature is None or armature.type != "ARMATURE":
            return None, "NO_ARMATURE"
        b1, b2 = canonical_bone_pair(bone_a, bone_b)
        if not b1 or not b2 or b1 == b2:
            return None, "SAME_BONE"
        if armature.pose.bones.get(b1) is None or armature.pose.bones.get(b2) is None:
            return None, "MISSING_BONE"
        body_a = _find_body_proxy(armature, b1)
        body_b = _find_body_proxy(armature, b2)
        if body_a is None and body_b is None:
            return None, "NO_DYNAMIC_BODY"

        tail_pref = (
            bool(getattr(getattr(context.scene, "rbs_settings", None), "distance_limit_tail_guard", True))
            if use_tail_anchor is None
            else bool(use_tail_anchor)
        )
        want_tail = bool(tail_pref and body_a is not None and body_b is not None)
        expected_mode = "TAIL" if want_tail else "MID"
        if want_tail:
            pt_a_chk = _endpoint_anchor_world_pos(armature, body_a, b1, use_tail=True)
            pt_b_chk = _endpoint_anchor_world_pos(armature, body_b, b2, use_tail=True)
            if (pt_b_chk - pt_a_chk).length < 1e-4:
                want_tail = False
                expected_mode = "MID"

        dist_id = distance_limit_id(armature.name, b1, b2)
        mult = max(0.1, min(float(multiplier), 10.0))
        raw_min = (
            float(getattr(getattr(context.scene, "rbs_settings", None), "distance_limit_min_multiplier", 0.5))
            if min_multiplier is None
            else float(min_multiplier)
        )
        min_mult = max(0.0, min(raw_min, mult))
        # A full rebuild removes the old slider and invalidates its Blender RNA.
        existing_slider = _find_slider_constraint(armature.name, dist_id)
        had_existing_slider = existing_slider is not None
        prev_d0 = prev_bd0 = 0.0
        prev_anchor_mode = "MID"
        if had_existing_slider:
            prev_d0 = float(existing_slider.get("rbs_initial_distance", 0.0))
            prev_bd0 = float(existing_slider.get("rbs_bullet_initial_distance", 0.0))
            prev_anchor_mode = str(existing_slider.get("rbs_dist_anchor_mode", "MID"))

        # Fast path: update existing constraint group in-place without depsgraph churn.
        group = _existing_group_for_update(armature, dist_id, b1, b2, expected_anchor_mode=expected_mode)
        if group is not None:
            slider, anchor_pt, link, ep_a, ep_b = group
            p_a_mid = _endpoint_world_pos(armature, ep_a, b1)
            p_b_mid = _endpoint_world_pos(armature, ep_b, b2)
            d_mid_cur = (p_b_mid - p_a_mid).length
            p_a = _endpoint_anchor_world_pos(armature, ep_a, b1, use_tail=want_tail)
            p_b = _endpoint_anchor_world_pos(armature, ep_b, b2, use_tail=want_tail)
            d_bullet = (p_b - p_a).length
            if d_bullet < 1e-5 or d_mid_cur < 1e-5:
                return None, "ZERO_DISTANCE"
            if initial_distance_override is not None and float(initial_distance_override) > 1e-5:
                d0 = float(initial_distance_override)
            elif preserve_initial_distance and prev_d0 > 1e-5:
                d0 = prev_d0
            else:
                d0 = d_mid_cur
            if preserve_initial_distance and prev_bd0 > 1e-5:
                bd0 = prev_bd0
            elif not want_tail and initial_distance_override is not None and float(initial_distance_override) > 1e-5:
                bd0 = float(initial_distance_override)
            else:
                bd0 = d_bullet
            d_max = d0 * mult
            d_max_bullet = bd0 * mult
            d_min = d0 * min_mult
            d_min_bullet = bd0 * min_mult
            lim_lo, lim_hi = compute_slider_x_limits(d_bullet, d_max_bullet, d_min_bullet)
            con = slider.rigid_body_constraint
            con.limit_lin_x_lower = lim_lo
            con.limit_lin_x_upper = lim_hi
            con.limit_lin_y_lower = 0.0
            con.limit_lin_y_upper = 0.0
            con.limit_lin_z_lower = 0.0
            con.limit_lin_z_upper = 0.0
            slider["rbs_dist_multiplier"] = mult
            slider["rbs_dist_min_multiplier"] = min_mult
            slider["rbs_initial_distance"] = d0
            slider["rbs_max_distance"] = d_max
            slider["rbs_min_distance"] = d_min
            slider["rbs_dist_anchor_mode"] = expected_mode
            slider["rbs_bullet_initial_distance"] = bd0
            slider["rbs_bullet_max_distance"] = d_max_bullet
            slider["rbs_bullet_min_distance"] = d_min_bullet
            _invalidate_ui_cache()
            return slider, "UPDATED"

        # Full create / recreate path.
        with _suspend_follow_handlers(), _preserve_object_mode(context, armature):
            _ensure_world()
            for old in _find_distance_objects(armature.name, dist_id):
                _remove_object_and_orphan_data(old)

            _root_coll, body_coll, _collider_coll = physics_collections()
            ep_a, p_a_mid, dyn_a, mass_a, created_a = _resolve_endpoint(armature, b1, body_coll, dist_id)
            ep_b, p_b_mid, dyn_b, mass_b, created_b = _resolve_endpoint(armature, b2, body_coll, dist_id)
            if ep_a is None or ep_b is None:
                if created_a and ep_a is not None:
                    _remove_object_and_orphan_data(ep_a)
                if created_b and ep_b is not None:
                    _remove_object_and_orphan_data(ep_b)
                return None, "MISSING_BONE"

            use_tail = bool(tail_pref and dyn_a and dyn_b)
            p_a = _endpoint_anchor_world_pos(armature, ep_a, b1, use_tail=use_tail)
            p_b = _endpoint_anchor_world_pos(armature, ep_b, b2, use_tail=use_tail)
            if use_tail and (p_b - p_a).length < 1e-4:
                use_tail = False
                p_a, p_b = p_a_mid, p_b_mid
            anchor_mode = "TAIL" if use_tail else "MID"

            vec = p_b - p_a
            d_bullet = vec.length
            d_mid_cur = (p_b_mid - p_a_mid).length
            if d_bullet < 1e-5 or d_mid_cur < 1e-5:
                if created_a:
                    _remove_object_and_orphan_data(ep_a)
                if created_b:
                    _remove_object_and_orphan_data(ep_b)
                return None, "ZERO_DISTANCE"

            if initial_distance_override is not None and float(initial_distance_override) > 1e-5:
                d0 = float(initial_distance_override)
            elif preserve_initial_distance and prev_d0 > 1e-5:
                d0 = prev_d0
            else:
                d0 = d_mid_cur
            if preserve_initial_distance and prev_bd0 > 1e-5 and prev_anchor_mode == anchor_mode:
                bd0 = prev_bd0
            elif not use_tail and initial_distance_override is not None and float(initial_distance_override) > 1e-5:
                bd0 = float(initial_distance_override)
            else:
                bd0 = d_bullet
            d_max = d0 * mult
            d_max_bullet = bd0 * mult
            d_min = d0 * min_mult
            d_min_bullet = bd0 * min_mult
            rot_q = _align_x_to_dir(vec)
            link_mass = compute_link_mass(mass_a, mass_b)

            link = _make_distance_link(
                f"{DISTANCE_LINK_PREFIX}{armature.name}_{b1}_{b2}",
                p_a,
                rot_q,
                body_coll,
                link_mass,
                armature.name,
                dist_id,
                b1,
                b2,
            )
            anchor_pt = _make_distance_constraint(
                f"{DISTANCE_CONSTRAINT_PREFIX}{armature.name}_{b1}_{b2}_PT",
                "POINT",
                ep_a,
                link,
                p_a,
                rot_q,
                body_coll,
                armature.name,
                dist_id,
                "ANCHOR_POINT",
                b1,
                b2,
            )
            slider = _make_distance_constraint(
                f"{DISTANCE_CONSTRAINT_PREFIX}{armature.name}_{b1}_{b2}_SLIDER",
                "GENERIC",
                link,
                ep_b,
                p_b,
                rot_q,
                body_coll,
                armature.name,
                dist_id,
                "SLIDER_LIMIT",
                b1,
                b2,
            )

            con = slider.rigid_body_constraint
            lim_lo, lim_hi = compute_slider_x_limits(d_bullet, d_max_bullet, d_min_bullet)
            con.use_limit_lin_x = True
            con.limit_lin_x_lower = lim_lo
            con.limit_lin_x_upper = lim_hi
            con.use_limit_lin_y = True
            con.limit_lin_y_lower = 0.0
            con.limit_lin_y_upper = 0.0
            con.use_limit_lin_z = True
            con.limit_lin_z_lower = 0.0
            con.limit_lin_z_upper = 0.0
            for axis in "xyz":
                setattr(con, f"use_limit_ang_{axis}", False)
                setattr(con, f"use_spring_{axis}", False)
                setattr(con, f"use_spring_ang_{axis}", False)

            for obj in (anchor_pt, slider):
                obj["rbs_endpoint_a"] = ep_a.name
                obj["rbs_endpoint_b"] = ep_b.name
            slider["rbs_dist_multiplier"] = mult
            slider["rbs_dist_min_multiplier"] = min_mult
            slider["rbs_initial_distance"] = d0
            slider["rbs_max_distance"] = d_max
            slider["rbs_min_distance"] = d_min
            slider["rbs_dist_anchor_mode"] = anchor_mode
            slider["rbs_bullet_initial_distance"] = bd0
            slider["rbs_bullet_max_distance"] = d_max_bullet
            slider["rbs_bullet_min_distance"] = d_min_bullet

            _rebuild_follow_object_cache()
            _normalize_rigid_body_animation(armature.name)
            _invalidate_ui_cache()
        _remove_nonphysics_rigid_bodies()
        return slider, ("UPDATED" if had_existing_slider else "CREATED")

    def remove_distance_limit_by_id(armature_name, dist_id):
        """Remove all generated objects for one distance-limit pair."""
        objs = _find_distance_objects(armature_name, dist_id)
        if not objs:
            return 0
        for obj in objs:
            _remove_object_and_orphan_data(obj)
        _cleanup_unused_shared_constraint_mesh()
        _rebuild_follow_object_cache()
        _invalidate_ui_cache()
        return len(objs)

    def remove_all_distance_limits(armature_name):
        """Remove every distance-limit group owned by ``armature_name``."""
        objs = [
            obj for obj in list(bpy.data.objects)
            if obj.get("rbs_generated")
            and obj.get("rbs_armature") == armature_name
            and obj.get("rbs_kind") in DISTANCE_OBJECT_KINDS
        ]
        for obj in objs:
            _remove_object_and_orphan_data(obj)
        _cleanup_unused_shared_constraint_mesh()
        _rebuild_follow_object_cache()
        _invalidate_ui_cache()
        return len(objs)

    def snapshot_distance_limits_for_bones(armature_name, bone_names):
        """Capture ``(bone_a, bone_b, multiplier, init_dist, min_multiplier)`` touching ``bone_names``."""
        target = set(bone_names)
        saved = []
        for obj in bpy.data.objects:
            if (
                not obj.get("rbs_generated")
                or obj.get("rbs_armature") != armature_name
                or obj.get("rbs_kind") != "DISTANCE_CONSTRAINT"
                or obj.get("rbs_dist_role") != "SLIDER_LIMIT"
            ):
                continue
            ba = str(obj.get("rbs_bone_a", "") or "")
            bb = str(obj.get("rbs_bone_b", "") or "")
            if ba in target or bb in target:
                saved.append((
                    ba,
                    bb,
                    float(obj.get("rbs_dist_multiplier", 1.2)),
                    float(obj.get("rbs_initial_distance", 0.0)),
                    float(obj.get("rbs_dist_min_multiplier", 0.0)),
                ))
        return saved

    def reset_distance_limits_for_armature(armature, *, objects=None):
        """Align only the distance limits included in this armature reset."""
        if armature is None or armature.type != "ARMATURE":
            return
        groups = {}
        sliders = []
        for obj in (bpy.data.objects if objects is None else objects):
            if (not obj.get("rbs_generated") or obj.get("rbs_armature") != armature.name
                    or obj.get("rbs_kind") not in DISTANCE_OBJECT_KINDS):
                continue
            did = str(obj.get("rbs_dist_id", "") or "")
            groups.setdefault(did, []).append(obj)
            if (obj.get("rbs_kind") == "DISTANCE_CONSTRAINT" and obj.get("rbs_dist_role") == "SLIDER_LIMIT"
                    and obj.rigid_body_constraint is not None):
                sliders.append(obj)
        for slider in sliders:
            did = str(slider.get("rbs_dist_id", "") or "")
            for obj in groups[did]:
                if obj.get("rbs_kind") != "DISTANCE_ANCHOR":
                    continue
                pb = armature.pose.bones.get(str(obj.get("rbs_bone", "") or ""))
                if pb is not None:
                    head, tail, _delta, _length = _bone_points(armature, pb)
                    init_mat = _bone_world_rotation(armature, pb).to_matrix().to_4x4()
                    init_mat.translation = (head + tail) * 0.5
                    obj.matrix_world = init_mat
                    follow_base = armature.matrix_world @ pb.matrix
                    obj["rbs_initial_world_matrix"] = _flatten_matrix(init_mat)
                    obj["rbs_root_follow_matrix"] = _flatten_matrix(follow_base.inverted_safe() @ init_mat)

            ep_a = bpy.data.objects.get(str(slider.get("rbs_endpoint_a", "") or ""))
            ep_b = bpy.data.objects.get(str(slider.get("rbs_endpoint_b", "") or ""))
            if ep_a is None or ep_b is None:
                continue
            ba = str(slider.get("rbs_bone_a", "") or "")
            bb = str(slider.get("rbs_bone_b", "") or "")
            use_tail = str(slider.get("rbs_dist_anchor_mode", "MID")) == "TAIL"
            p_a = _endpoint_anchor_world_pos(armature, ep_a, ba, use_tail=use_tail)
            p_b = _endpoint_anchor_world_pos(armature, ep_b, bb, use_tail=use_tail)
            vec = p_b - p_a
            d_bullet = vec.length
            if d_bullet < 1e-5:
                continue
            rot_q = _align_x_to_dir(vec)
            d_max = float(slider.get("rbs_bullet_max_distance", slider.get("rbs_max_distance", d_bullet)))
            d_min = float(slider.get("rbs_bullet_min_distance", slider.get("rbs_min_distance", 0.0)))
            lim_lo, lim_hi = compute_slider_x_limits(d_bullet, d_max, d_min)
            for obj in groups[did]:
                kind = obj.get("rbs_kind")
                if kind == "DISTANCE_LINK":
                    if obj.rigid_body is not None:
                        obj.rigid_body.kinematic = True
                    obj.rotation_mode = "QUATERNION"
                    obj.rotation_quaternion = rot_q
                    obj.location = p_a
                elif kind == "DISTANCE_CONSTRAINT":
                    role = obj.get("rbs_dist_role")
                    obj.rotation_mode = "QUATERNION"
                    obj.rotation_quaternion = rot_q
                    obj.location = p_a if role == "ANCHOR_POINT" else p_b
            con = slider.rigid_body_constraint
            con.limit_lin_x_lower = lim_lo
            con.limit_lin_x_upper = lim_hi

    def _notify_gpu_and_livelink(context, armature):
        from .gpu_solver import refresh_active_gpu_session
        from .unity_livelink import notify_livelink_dirty

        refresh_active_gpu_session(context, armature=armature)
        notify_livelink_dirty("TOPOLOGY")

    class AYARBS_OT_add_distance_limit(bpy.types.Operator):
        bl_idname = "rbs.add_distance_limit"
        bl_label = "添加/更新双骨骼距离限制"
        bl_description = "为选中的两根骨骼添加或更新最大距离限制（同步支持 Bullet CPU 与 XPBD GPU 实时预览）"
        bl_options = {"REGISTER", "UNDO"}

        @classmethod
        def poll(cls, context):
            obj = getattr(context, "object", None)
            return obj is not None and obj.type == "ARMATURE"

        def execute(self, context):
            arm = context.object
            settings = context.scene.rbs_settings
            selected = _selected_bone_names(context, arm)
            match_mode = str(getattr(settings, "distance_limit_match_mode", "CHAIN_NEAREST"))
            close_loop = bool(getattr(settings, "distance_limit_close_loop", False))
            neighbor_count = int(getattr(settings, "distance_limit_neighbor_count", 2))
            allow_layered = bool(getattr(settings, "distance_limit_layered_mesh", False))
            mult = float(getattr(settings, "distance_limit_multiplier", 1.2))
            min_mult = max(0.0, min(float(getattr(settings, "distance_limit_min_multiplier", 0.5)), mult))
            pairs, meta = _resolve_pairs_for_selection(
                arm, selected, match_mode, close_loop,
                neighbor_count=neighbor_count, allow_layered=allow_layered,
            )
            err = meta.get("error")
            if err:
                if err == "NEED_TWO_BONES":
                    self.report({"WARNING"}, "请在姿态模式下恰好选中两根骨骼（至少其中一根已生成刚体）")
                elif err == "BOTH_ARE_ROOTS":
                    self.report({"WARNING"}, "选中了两根链根骨骼：请将匹配方式切到「空间最近邻链」「按链编号匹配」或「按链节顺序匹配」")
                elif err == "NO_DYNAMIC_BODY":
                    self.report({"WARNING"}, "选中的两根骨骼中至少需要一根已生成动态刚体")
                elif err == "NEED_TWO_CHAINS":
                    self.report({"WARNING"}, "请至少选中两条已生成刚体链的根骨骼或链上骨骼")
                elif err == "NO_NUMBER_MATCH":
                    self.report({"WARNING"}, "未在所选链条中找到相同编号的子骨骼，请改用「按链节顺序匹配」")
                else:
                    self.report({"WARNING"}, "无法解析需要添加距离限制的骨骼对")
                return {"CANCELLED"}

            created = 0
            updated = 0
            last_slider = None
            last_err = ""
            for ba, bb in pairs:
                slider, status = create_or_update_distance_limit(
                    context, arm, ba, bb, mult, min_multiplier=min_mult
                )
                if slider is not None:
                    last_slider = slider
                    if status == "CREATED":
                        created += 1
                    else:
                        updated += 1
                else:
                    last_err = status

            if not created and not updated:
                if last_err == "NO_DYNAMIC_BODY":
                    self.report({"WARNING"}, "选中的两根骨骼中至少需要一根已生成动态刚体")
                elif last_err == "ZERO_DISTANCE":
                    self.report({"WARNING"}, "选中的两根骨骼初始距离过近，无法建立距离限制")
                else:
                    self.report({"WARNING"}, "无法创建双骨骼距离限制，请检查所选骨骼")
                return {"CANCELLED"}

            ensure_distance_overlay_handler()
            _notify_gpu_and_livelink(context, arm)
            bpy.context.view_layer.update()
            if created + updated == 1 and last_slider is not None:
                d0 = float(last_slider.get("rbs_initial_distance", 0.0))
                dmax = float(last_slider.get("rbs_max_distance", 0.0))
                dmin = float(last_slider.get("rbs_min_distance", 0.0))
                ba = str(last_slider.get("rbs_bone_a", pairs[0][0]))
                bb = str(last_slider.get("rbs_bone_b", pairs[0][1]))
                verb = "已添加" if created else "已更新"
                range_msg = (
                    f"×{min_mult:.2f}~{mult:.2f} = {dmin:.3f}~{dmax:.3f}m"
                    if min_mult > 1e-4
                    else f"×{mult:.2f} = 上限 {dmax:.3f}m"
                )
                self.report(
                    {"INFO"},
                    f"{verb}距离限制：{ba} ↔ {bb}（初始 {d0:.3f}m {range_msg}）",
                )
            else:
                chain_info = ""
                if meta.get("chains", 0) >= 2:
                    if meta.get("used_spatial_fallback"):
                        extra_tag = "，自动按空间最近邻"
                    elif close_loop and meta.get("chains", 0) >= 3:
                        extra_tag = "，首尾闭环"
                    else:
                        extra_tag = ""
                    chain_info = f"{meta['chains']} 条链 / {meta['chain_pairs']} 组相邻链{extra_tag}，"
                mult_msg = f"倍率 ×{min_mult:.2f}~{mult:.2f}" if min_mult > 1e-4 else f"倍率 ×{mult:.2f}"
                self.report(
                    {"INFO"},
                    f"已处理 {created + updated} 对距离限制（{chain_info}新增 {created}，更新 {updated}，{mult_msg}）",
                )
            return {"FINISHED"}

    class AYARBS_OT_remove_distance_limit_selected(bpy.types.Operator):
        bl_idname = "rbs.remove_distance_limit_selected"
        bl_label = "删除选中骨骼的距离限制"
        bl_description = "删除选中骨骼之间的距离限制；若仅选一根或未成对匹配，则删除涉及选中骨骼的距离限制"
        bl_options = {"REGISTER", "UNDO"}

        @classmethod
        def poll(cls, context):
            obj = getattr(context, "object", None)
            return obj is not None and obj.type == "ARMATURE"

        def execute(self, context):
            arm = context.object
            settings = context.scene.rbs_settings
            selected = _selected_bone_names(context, arm)
            if not selected:
                self.report({"WARNING"}, "请先选择需要删除距离限制的骨骼")
                return {"CANCELLED"}
            match_mode = str(getattr(settings, "distance_limit_match_mode", "CHAIN_NEAREST"))
            close_loop = bool(getattr(settings, "distance_limit_close_loop", False))
            neighbor_count = int(getattr(settings, "distance_limit_neighbor_count", 2))
            allow_layered = bool(getattr(settings, "distance_limit_layered_mesh", False))
            target_ids = set()

            if match_mode in {"CHAIN_NEAREST", "CHAIN_NUMBER", "CHAIN_ORDER"}:
                pairs, meta = _resolve_pairs_for_selection(
                    arm, selected, match_mode, close_loop,
                    neighbor_count=neighbor_count, allow_layered=allow_layered,
                )
                if not meta.get("error"):
                    for ba, bb in pairs:
                        cand_id = distance_limit_id(arm.name, ba, bb)
                        if _find_slider_constraint(arm.name, cand_id) is not None:
                            target_ids.add(cand_id)
                if not target_ids:
                    chains = _resolve_selected_chains(arm, selected)
                    if len(chains) >= 2:
                        bone_to_chain = {
                            bn: c["chain_id"]
                            for c in chains
                            for bn in c["bones"]
                        }
                        for obj in bpy.data.objects:
                            if (
                                obj.get("rbs_generated")
                                and obj.get("rbs_armature") == arm.name
                                and obj.get("rbs_kind") == "DISTANCE_CONSTRAINT"
                                and obj.get("rbs_dist_role") == "SLIDER_LIMIT"
                            ):
                                ca = bone_to_chain.get(str(obj.get("rbs_bone_a", "") or ""))
                                cb = bone_to_chain.get(str(obj.get("rbs_bone_b", "") or ""))
                                if ca and cb and ca != cb:
                                    did = str(obj.get("rbs_dist_id", "") or "")
                                    if did:
                                        target_ids.add(did)
            elif len(selected) == 2:
                exact_id = distance_limit_id(arm.name, selected[0], selected[1])
                if _find_slider_constraint(arm.name, exact_id) is not None:
                    target_ids.add(exact_id)

            if not target_ids:
                sel_set = set(selected)
                chains = _resolve_selected_chains(arm, selected)
                if len(chains) == 1:
                    sel_set.update(chains[0]["bones"])
                for obj in bpy.data.objects:
                    if (
                        obj.get("rbs_generated")
                        and obj.get("rbs_armature") == arm.name
                        and obj.get("rbs_kind") == "DISTANCE_CONSTRAINT"
                        and obj.get("rbs_dist_role") == "SLIDER_LIMIT"
                    ):
                        if obj.get("rbs_bone_a") in sel_set or obj.get("rbs_bone_b") in sel_set:
                            did = str(obj.get("rbs_dist_id", "") or "")
                            if did:
                                target_ids.add(did)
            if not target_ids:
                self.report({"WARNING"}, "选中骨骼没有找到距离限制")
                return {"CANCELLED"}
            removed_pairs = 0
            for did in target_ids:
                if remove_distance_limit_by_id(arm.name, did):
                    removed_pairs += 1
            _notify_gpu_and_livelink(context, arm)
            self.report({"INFO"}, f"已删除 {removed_pairs} 对距离限制")
            return {"FINISHED"}

    class AYARBS_OT_remove_distance_limit(bpy.types.Operator):
        bl_idname = "rbs.remove_distance_limit"
        bl_label = "删除该条距离限制"
        bl_description = "删除列表中对应的双骨骼距离限制"
        bl_options = {"REGISTER", "UNDO"}

        dist_id: StringProperty(name="Distance Limit ID", default="")

        @classmethod
        def poll(cls, context):
            obj = getattr(context, "object", None)
            return obj is not None and obj.type == "ARMATURE"

        def execute(self, context):
            arm = context.object
            if not self.dist_id:
                return {"CANCELLED"}
            removed = remove_distance_limit_by_id(arm.name, self.dist_id)
            if not removed:
                return {"CANCELLED"}
            _notify_gpu_and_livelink(context, arm)
            self.report({"INFO"}, "已删除该条距离限制")
            return {"FINISHED"}

    class AYARBS_OT_remove_all_distance_limits(bpy.types.Operator):
        bl_idname = "rbs.remove_all_distance_limits"
        bl_label = "删除所有距离限制"
        bl_description = "删除当前骨架上的全部双骨骼距离限制"
        bl_options = {"REGISTER", "UNDO"}

        def invoke(self, context, event):
            return context.window_manager.invoke_confirm(self, event)

        def execute(self, context):
            arm = context.object if context.object and context.object.type == "ARMATURE" else None
            if arm is None:
                self.report({"WARNING"}, "请先选择一个骨架")
                return {"CANCELLED"}
            removed = remove_all_distance_limits(arm.name)
            if not removed:
                self.report({"WARNING"}, "当前骨架没有找到距离限制")
                return {"CANCELLED"}
            _notify_gpu_and_livelink(context, arm)
            self.report({"INFO"}, "已删除当前骨架的全部距离限制")
            return {"FINISHED"}

    class AYARBS_OT_select_distance_limit_bones(bpy.types.Operator):
        bl_idname = "rbs.select_distance_limit_bones"
        bl_label = "选中该条距离限制的两根骨骼"
        bl_description = "在姿态模式下选中该条距离限制对应的两根骨骼，方便在视口检查或调整"
        bl_options = {"REGISTER", "UNDO"}

        bone_a: StringProperty(name="Bone A", default="")
        bone_b: StringProperty(name="Bone B", default="")

        @classmethod
        def poll(cls, context):
            obj = getattr(context, "object", None)
            return obj is not None and obj.type == "ARMATURE"

        def execute(self, context):
            arm = context.object
            if not self.bone_a or not self.bone_b:
                return {"CANCELLED"}
            if arm.mode != "POSE":
                bpy.ops.object.mode_set(mode="POSE")
            targets = {self.bone_a, self.bone_b}
            for pb in arm.pose.bones:
                pb.select = pb.name in targets
            arm.data.bones.active = arm.data.bones.get(self.bone_a)
            bpy.context.view_layer.update()
            self.report({"INFO"}, f"已选中距离限制骨骼：{self.bone_a} ↔ {self.bone_b}")
            return {"FINISHED"}
