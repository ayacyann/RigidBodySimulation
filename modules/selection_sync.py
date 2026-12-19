"""Automatic selection-to-panel parameter sync and mixed-value state tracking.

Pure-Python comparison and aggregation helpers stay free of ``bpy`` imports so
they can be verified directly by standalone unit tests. Blender runtime helpers
handle edge-triggered (first-select-only) reflection of rigid-body chain,
collider, and auxiliary rig-constraint parameters into ``scene.rbs_settings``.

Double-bone distance-limit controls are intentionally excluded from live
selection sync.
"""

from __future__ import annotations

from contextlib import contextmanager

try:
    import bpy
except ImportError:  # pragma: no cover - outside Blender
    bpy = None

DEFAULT_FLOAT_TOL = 1e-4

CHAIN_SYNC_FIELDS = (
    "chain_radius",
    "body_length_scale",
    "mass",
    "linear_damping",
    "angular_damping",
    "follow_strength",
    "spring_stiffness",
    "spring_damping",
    "angular_spring_scale",
    "use_angle_limit",
    "max_swing_angle",
    "max_twist_angle",
    "use_pose_angle_clamp",
    "taper_radius_tip",
    "taper_mass_tip",
    "taper_stiffness_tip",
    "taper_swing_tip",
)

COLLIDER_SYNC_FIELDS = (
    "collider_shape",
    "collider_radius",
)

RIG_TOOL_SYNC_FIELDS = (
    "damped_follow_strength",
    "ik_shape_size",
)


# ---------------------------------------------------------------------------
# Pure-Python helpers (no bpy dependency)
# ---------------------------------------------------------------------------

def values_equal(a, b, tol=DEFAULT_FLOAT_TOL) -> bool:
    """Compare two parameter values, tolerating Blender float32 IDProperty noise."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and (a is b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa = float(a)
        fb = float(b)
        scale = max(abs(fa), abs(fb), 1.0)
        return abs(fa - fb) <= max(float(tol), float(tol) * scale)
    return a == b


def aggregate_records(records, fields, float_tol=DEFAULT_FLOAT_TOL):
    """Aggregate parameter dicts (active item first) into ``(resolved, mixed)``.

    ``resolved[field]`` receives the first non-None value. ``field`` is added
    to ``mixed`` whenever any later non-None record differs according to
    :func:`values_equal`.
    """
    resolved = {}
    mixed = set()
    for field in fields:
        first_seen = False
        first_val = None
        is_mixed = False
        for rec in records:
            val = rec.get(field) if isinstance(rec, dict) else None
            if val is None:
                continue
            if not first_seen:
                first_val = val
                first_seen = True
            elif not values_equal(first_val, val, tol=float_tol):
                is_mixed = True
        if first_seen:
            resolved[field] = first_val
            if is_mixed:
                mixed.add(field)
    return resolved, mixed


def aggregate_collision_layers(layer_tuples, num_bits=20):
    """Aggregate collision-layer bit vectors into ``(display_layers, mixed_bits)``."""
    items = [tuple(bool(x) for x in layers[:num_bits]) for layers in layer_tuples if layers]
    if not items:
        return tuple(False for _ in range(num_bits)), set()
    display = []
    mixed_bits = set()
    for bit in range(num_bits):
        vals = {item[bit] if bit < len(item) else False for item in items}
        if len(vals) > 1:
            mixed_bits.add(bit)
            display.append(False)
        else:
            display.append(next(iter(vals)))
    return tuple(display), mixed_bits


# ---------------------------------------------------------------------------
# Blender runtime state & sync
# ---------------------------------------------------------------------------

_SYNCING_DEPTH = 0
_LAST_SELECTION_SIG = None
_MIXED_FIELDS: set[str] = set()
_MIXED_COLLISION_BITS: set[int] = set()
_SYNC_HAS_ACTIVE_CHAIN = False
_DEFERRED_SYNC_PENDING = False
_SKIP_EDIT_MODE = object()
_MSGBUS_OWNER = object()


@contextmanager
def suspend_selection_sync_callbacks():
    """Suppress property update callbacks while syncing UI from selected bones."""
    global _SYNCING_DEPTH
    _SYNCING_DEPTH += 1
    try:
        yield
    finally:
        _SYNCING_DEPTH = max(0, _SYNCING_DEPTH - 1)


def is_syncing_selection_ui() -> bool:
    """Return True while the panel is being populated from selected bone data."""
    return _SYNCING_DEPTH > 0


def is_field_mixed(name: str) -> bool:
    """Return True if *name* currently represents conflicting multi-selection values."""
    return name in _MIXED_FIELDS


def get_mixed_fields() -> frozenset[str]:
    """Return an immutable snapshot of currently mixed field names."""
    return frozenset(_MIXED_FIELDS)


def get_mixed_collision_bits() -> frozenset[int]:
    """Return an immutable snapshot of currently mixed collision-layer bit indices."""
    return frozenset(_MIXED_COLLISION_BITS)


def has_active_synced_chain() -> bool:
    """Return True when the last selection sync matched at least one live chain."""
    return bool(_SYNC_HAS_ACTIVE_CHAIN)


def clear_mixed_field(name: str) -> None:
    """Clear mixed state for one property (and collision bits if applicable)."""
    if not name:
        return
    _MIXED_FIELDS.discard(name)
    if name == "chain_collision_layers":
        _MIXED_COLLISION_BITS.clear()


def clear_mixed_fields(names) -> None:
    """Clear mixed state for an iterable of property names."""
    for name in names:
        clear_mixed_field(name)


def clear_all_mixed_state() -> None:
    """Clear every mixed-field marker and active-chain flag."""
    global _SYNC_HAS_ACTIVE_CHAIN
    _MIXED_FIELDS.clear()
    _MIXED_COLLISION_BITS.clear()
    _SYNC_HAS_ACTIVE_CHAIN = False


def reset_selection_sync_state() -> None:
    """Reset selection signature and mixed markers (file load / unregister)."""
    global _LAST_SELECTION_SIG, _DEFERRED_SYNC_PENDING
    _LAST_SELECTION_SIG = None
    _DEFERRED_SYNC_PENDING = False
    clear_all_mixed_state()


if bpy is not None:
    from .core import (
        DAMPED_FOLLOW_PREFIX,
        MAX_COLLISION_BITS,
        PREFIX,
        SIMULATION_LIMIT_ROTATION_NAME,
        SPRING_PARAMETER_SCALE,
        _bone_points,
        _clamp_swing_twist_rad,
        _current_selected_bone_name,
        _is_follow_suspended,
        _is_root_joint_object,
        _on_main_thread,
        _proxy_collision_profile,
        _rigid_body_cache_is_baking,
        _selected_bone_names,
    )

    def _tag_view3d_redraw_safe():
        wm = getattr(bpy.context, "window_manager", None)
        if wm is None:
            return
        for window in getattr(wm, "windows", ()) or ():
            screen = getattr(window, "screen", None)
            if screen is None:
                continue
            for area in getattr(screen, "areas", ()) or ():
                if area.type == "VIEW_3D":
                    area.tag_redraw()

    def _selection_signature(context):
        """Return a stable signature for the current armature bone selection.

        Deliberately omits ``arm.mode`` so transient ``POSE -> OBJECT -> POSE``
        switches inside operators do not re-trigger selection sync.
        """
        scene = getattr(context, "scene", None)
        arm = getattr(context, "object", None)
        if scene is None or arm is None or getattr(arm, "type", None) != "ARMATURE":
            return None
        if getattr(arm, "mode", "OBJECT") == "EDIT":
            return _SKIP_EDIT_MODE
        sel_names = _selected_bone_names(context, arm)
        active_name = _current_selected_bone_name(context, arm)
        if not active_name:
            data_bones = getattr(getattr(arm, "data", None), "bones", None)
            active_bone = getattr(data_bones, "active", None) if data_bones is not None else None
            cand = getattr(active_bone, "name", "") if active_bone is not None else ""
            if cand and cand in sel_names:
                active_name = cand
        return (scene.name, arm.name, active_name or "", tuple(sorted(set(sel_names))))

    def _ordered_selected_bones(context, arm):
        """Return unique selected bone names with the active bone placed first."""
        sel_names = list(dict.fromkeys(_selected_bone_names(context, arm)))
        active_name = _current_selected_bone_name(context, arm)
        if not active_name:
            data_bones = getattr(getattr(arm, "data", None), "bones", None)
            active_bone = getattr(data_bones, "active", None) if data_bones is not None else None
            cand = getattr(active_bone, "name", "") if active_bone is not None else ""
            if cand and cand in sel_names:
                active_name = cand
        if active_name and active_name in sel_names:
            sel_names.remove(active_name)
            sel_names.insert(0, active_name)
        elif active_name and not sel_names:
            sel_names.insert(0, active_name)
        return sel_names

    def _read_body_radius_fallback(body):
        if "rbs_base_radius" in body:
            return float(body["rbs_base_radius"])
        if "rbs_radius" in body:
            return float(body["rbs_radius"])
        try:
            return float(_proxy_collision_profile(body)[2])
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return 0.01

    def _read_body_length_scale_fallback(arm, body):
        if "rbs_length_scale" in body:
            return float(body["rbs_length_scale"])
        pb = arm.pose.bones.get(str(body.get("rbs_bone", "")))
        if pb is not None:
            try:
                bone_len = float(_bone_points(arm, pb)[3])
                if bone_len > 1e-5:
                    return float(body.dimensions.y) / bone_len
            except (AttributeError, RuntimeError, TypeError, ValueError):
                pass
        return 0.85

    def read_chain_params(arm, cid, bodies, joints):
        """Read all 17 chain parameters from one chain's bodies/joints with legacy fallbacks."""
        bone_order = {}
        parts = str(cid or "").split("|")
        if len(parts) >= 3:
            for idx, name in enumerate(parts[2].split(",")):
                bone_order[name] = idx
        ordered_bodies = sorted(
            bodies,
            key=lambda o: int(o.get("rbs_chain_index", bone_order.get(str(o.get("rbs_bone", "")), 0))),
        )
        first = ordered_bodies[0]
        rb = first.rigid_body
        non_root = next((j for j in joints if not _is_root_joint_object(j)), None)
        sample_joint = non_root or (joints[0] if joints else None)
        con = getattr(sample_joint, "rigid_body_constraint", None) if sample_joint is not None else None

        chain_radius = max(0.001, _read_body_radius_fallback(first))
        length_scale = min(1.0, max(0.1, _read_body_length_scale_fallback(arm, first)))
        mass = max(0.001, float(first.get("rbs_base_mass", rb.mass if rb is not None else 0.5)))
        linear_damping = min(1.0, max(0.0, float(rb.linear_damping if rb is not None else 0.85)))
        angular_damping = min(1.0, max(0.0, float(rb.angular_damping if rb is not None else 0.45)))

        follow_strength = None
        if "rbs_follow_strength" in first:
            follow_strength = float(first["rbs_follow_strength"])
        elif len(parts) >= 2 and parts[1]:
            root_pb = arm.pose.bones.get(parts[1])
            if root_pb is not None:
                df_con = next(
                    (
                        c for c in root_pb.constraints
                        if c.type == "DAMPED_TRACK" and c.name.startswith(DAMPED_FOLLOW_PREFIX)
                    ),
                    None,
                )
                if df_con is not None:
                    follow_strength = float(df_con.influence)
        follow_strength = min(1.0, max(0.0, 0.5 if follow_strength is None else follow_strength))

        if "rbs_spring_stiffness_ui" in first:
            spring_stiffness = float(first["rbs_spring_stiffness_ui"])
        elif con is not None:
            spring_stiffness = float(con.spring_stiffness_x) / SPRING_PARAMETER_SCALE
        else:
            spring_stiffness = 10.0
        spring_stiffness = min(100.0, max(1.0, spring_stiffness))

        if "rbs_spring_damping_ui" in first:
            spring_damping = float(first["rbs_spring_damping_ui"])
        elif con is not None:
            spring_damping = float(con.spring_damping_x) / SPRING_PARAMETER_SCALE
        else:
            spring_damping = 7.5
        spring_damping = min(100.0, max(1.0, spring_damping))

        if "rbs_angular_spring_scale" in first:
            ang_spring_scale = float(first["rbs_angular_spring_scale"])
        elif con is not None and not bool(con.use_spring_ang_x):
            ang_spring_scale = 0.0
        elif con is not None and float(con.spring_stiffness_x) > 1e-6:
            ang_spring_scale = float(con.spring_stiffness_ang_x) / float(con.spring_stiffness_x)
        else:
            ang_spring_scale = 1.0
        ang_spring_scale = min(5.0, max(0.0, ang_spring_scale))

        if "rbs_use_angle_limit" in first:
            use_angle_limit = bool(first["rbs_use_angle_limit"])
        elif con is not None:
            use_angle_limit = bool(con.use_limit_ang_x)
        else:
            use_angle_limit = True

        if "rbs_base_swing_rad" in first:
            swing_raw = float(first["rbs_base_swing_rad"])
        elif sample_joint is not None and "rbs_max_swing_rad" in sample_joint:
            swing_raw = float(sample_joint["rbs_max_swing_rad"])
        elif con is not None:
            swing_raw = float(con.limit_ang_x_upper)
        else:
            swing_raw = math.radians(45.0)

        if "rbs_base_twist_rad" in first:
            twist_raw = float(first["rbs_base_twist_rad"])
        elif sample_joint is not None and "rbs_max_twist_rad" in sample_joint:
            twist_raw = float(sample_joint["rbs_max_twist_rad"])
        elif con is not None:
            twist_raw = float(con.limit_ang_y_upper)
        else:
            twist_raw = math.radians(15.0)

        swing_c, twist_c = _clamp_swing_twist_rad(swing_raw, twist_raw)

        pose_bone = arm.pose.bones.get(str(first.get("rbs_bone", "")))
        has_clamp = (
            pose_bone is not None
            and pose_bone.constraints.get(SIMULATION_LIMIT_ROTATION_NAME) is not None
        )
        use_pose_clamp = bool(first.get("rbs_use_pose_angle_clamp", has_clamp))

        return {
            "chain_radius": chain_radius,
            "body_length_scale": length_scale,
            "mass": mass,
            "linear_damping": linear_damping,
            "angular_damping": angular_damping,
            "follow_strength": follow_strength,
            "spring_stiffness": spring_stiffness,
            "spring_damping": spring_damping,
            "angular_spring_scale": ang_spring_scale,
            "use_angle_limit": use_angle_limit,
            "max_swing_angle": swing_c,
            "max_twist_angle": twist_c,
            "use_pose_angle_clamp": use_pose_clamp,
            "taper_radius_tip": float(first.get("rbs_taper_radius_tip", 1.0)),
            "taper_mass_tip": float(first.get("rbs_taper_mass_tip", 1.0)),
            "taper_stiffness_tip": float(first.get("rbs_taper_stiffness_tip", 1.0)),
            "taper_swing_tip": float(first.get("rbs_taper_swing_tip", 1.0)),
        }

    def _read_collider_params(obj):
        rb = getattr(obj, "rigid_body", None)
        shape = str(obj.get("rbs_collision_shape", "") or "")
        if not shape and rb is not None:
            shape = str(rb.collision_shape)
        if shape not in {"BOX", "CAPSULE", "SPHERE"}:
            shape = "CAPSULE"
        if "rbs_collider_radius" in obj:
            radius = float(obj["rbs_collider_radius"])
        else:
            try:
                radius = float(_proxy_collision_profile(obj)[2])
            except (AttributeError, RuntimeError, TypeError, ValueError):
                radius = 0.12
        return {
            "collider_shape": shape,
            "collider_radius": max(0.001, radius),
        }

    def _read_ik_scale_for_bone(arm, pose_bone):
        if pose_bone is None:
            return None
        bone_data = getattr(pose_bone, "bone", None)
        custom_shape = getattr(pose_bone, "custom_shape", None)
        if (
            (bone_data is not None and bone_data.get("rbs_ik_generated"))
            or (custom_shape is not None and custom_shape.get("rbs_kind") == "IK_SHAPE")
        ):
            scale = getattr(pose_bone, "custom_shape_scale_xyz", None)
            if scale is not None:
                return max(0.05, min(2.0, float(scale[0])))
        for con in pose_bone.constraints:
            if con.type == "IK" and con.name.startswith(f"{PREFIX}IK_"):
                subtarget = str(getattr(con, "subtarget", "") or "")
                ctrl = arm.pose.bones.get(subtarget) if subtarget else None
                if ctrl is not None:
                    scale = getattr(ctrl, "custom_shape_scale_xyz", None)
                    if scale is not None:
                        return max(0.05, min(2.0, float(scale[0])))
        return None

    def _collect_armature_physics_index(arm_name):
        bodies_by_chain = {}
        joints_by_chain = {}
        bone_to_cids = {}
        colliders_by_bone = {}
        for obj in bpy.data.objects:
            if not obj.get("rbs_generated") or obj.get("rbs_armature") != arm_name:
                continue
            kind = obj.get("rbs_kind")
            if kind == "BODY" and obj.rigid_body is not None:
                cid = str(obj.get("rbs_chain_id", "") or "")
                if cid:
                    bodies_by_chain.setdefault(cid, []).append(obj)
                    bone_name = str(obj.get("rbs_bone", "") or "")
                    if bone_name:
                        bone_to_cids.setdefault(bone_name, []).append(cid)
            elif kind == "ANCHOR":
                cid = str(obj.get("rbs_chain_id", "") or "")
                bone_name = str(obj.get("rbs_bone", "") or "")
                if cid and bone_name:
                    bone_to_cids.setdefault(bone_name, []).append(cid)
            elif kind == "CONSTRAINT" and obj.rigid_body_constraint is not None:
                cid = str(obj.get("rbs_chain_id", "") or "")
                if cid:
                    joints_by_chain.setdefault(cid, []).append(obj)
            elif kind == "COLLIDER":
                bone_name = str(obj.get("rbs_bone", "") or "")
                if bone_name:
                    colliders_by_bone.setdefault(bone_name, []).append(obj)
        return bodies_by_chain, joints_by_chain, bone_to_cids, colliders_by_bone

    def sync_selection_if_changed(context, *, force=False, chain_only=False) -> bool:
        """Reflect selected bone parameters into the sidebar on selection change only."""
        global _LAST_SELECTION_SIG, _SYNC_HAS_ACTIVE_CHAIN
        if context is None:
            return False
        if _is_follow_suspended() or not _on_main_thread() or is_syncing_selection_ui():
            return False
        scene = getattr(context, "scene", None)
        if scene is None or _rigid_body_cache_is_baking(scene):
            return False
        settings = getattr(scene, "rbs_settings", None)
        if settings is None:
            return False

        sig = _selection_signature(context)
        if sig is _SKIP_EDIT_MODE:
            return False
        if not force and sig == _LAST_SELECTION_SIG:
            return False
        _LAST_SELECTION_SIG = sig

        if sig is None:
            clear_all_mixed_state()
            return False

        arm = context.object
        ordered_bones = _ordered_selected_bones(context, arm)
        bodies_by_chain, joints_by_chain, bone_to_cids, colliders_by_bone = (
            _collect_armature_physics_index(arm.name)
        )

        # Resolve unique live chains (ignore orphan legacy ANCHORs without BODY proxies)
        selected_cids = []
        seen_cids = set()
        for bname in ordered_bones:
            for cid in bone_to_cids.get(bname, ()):
                if cid not in seen_cids and bodies_by_chain.get(cid):
                    seen_cids.add(cid)
                    selected_cids.append(cid)

        with suspend_selection_sync_callbacks():
            # 1. Rigid-Body Bone Chain section (distance limits intentionally excluded)
            if selected_cids:
                _SYNC_HAS_ACTIVE_CHAIN = True
                chain_records = [
                    read_chain_params(
                        arm,
                        cid,
                        bodies_by_chain[cid],
                        joints_by_chain.get(cid, ()),
                    )
                    for cid in selected_cids
                ]
                resolved_chain, mixed_chain = aggregate_records(chain_records, CHAIN_SYNC_FIELDS)
                for field, value in resolved_chain.items():
                    setattr(settings, field, value)
                for field in CHAIN_SYNC_FIELDS:
                    if field in mixed_chain:
                        _MIXED_FIELDS.add(field)
                    else:
                        _MIXED_FIELDS.discard(field)

                layer_tuples = []
                for cid in selected_cids:
                    for body in bodies_by_chain[cid]:
                        rb = body.rigid_body
                        if rb is not None:
                            layer_tuples.append(
                                tuple(bool(rb.collision_collections[i]) for i in range(MAX_COLLISION_BITS))
                            )
                display_layers, mixed_bits = aggregate_collision_layers(layer_tuples, MAX_COLLISION_BITS)
                settings.chain_collision_layers = list(display_layers)
                _MIXED_COLLISION_BITS.clear()
                _MIXED_COLLISION_BITS.update(mixed_bits)
                if mixed_bits:
                    _MIXED_FIELDS.add("chain_collision_layers")
                else:
                    _MIXED_FIELDS.discard("chain_collision_layers")
                settings.chain_preset = "CURRENT_SELECTION"
            else:
                _SYNC_HAS_ACTIVE_CHAIN = False
                clear_mixed_fields(CHAIN_SYNC_FIELDS)
                clear_mixed_field("chain_collision_layers")

            if not chain_only:
                # 2. Bone Colliders section
                collider_records = []
                for bname in ordered_bones:
                    for col_obj in colliders_by_bone.get(bname, ()):
                        collider_records.append(_read_collider_params(col_obj))
                if collider_records:
                    resolved_col, mixed_col = aggregate_records(collider_records, COLLIDER_SYNC_FIELDS)
                    for field, value in resolved_col.items():
                        setattr(settings, field, value)
                    for field in COLLIDER_SYNC_FIELDS:
                        if field in mixed_col:
                            _MIXED_FIELDS.add(field)
                        else:
                            _MIXED_FIELDS.discard(field)
                    if "collider_shape" in mixed_col:
                        settings.ui_collider_shape_mixed = "MIXED"
                    else:
                        settings.ui_collider_shape_mixed = str(settings.collider_shape)
                else:
                    clear_mixed_fields(COLLIDER_SYNC_FIELDS)

                # 3. Auxiliary Rig Constraints section
                df_records = []
                ik_records = []
                for bname in ordered_bones:
                    pb = arm.pose.bones.get(bname)
                    if pb is None:
                        continue
                    for con in pb.constraints:
                        if con.type == "DAMPED_TRACK" and con.name.startswith(DAMPED_FOLLOW_PREFIX):
                            df_records.append({"damped_follow_strength": float(con.influence)})
                    ik_scale = _read_ik_scale_for_bone(arm, pb)
                    if ik_scale is not None:
                        ik_records.append({"ik_shape_size": ik_scale})

                if df_records:
                    resolved_df, mixed_df = aggregate_records(df_records, ("damped_follow_strength",))
                    if "damped_follow_strength" in resolved_df:
                        settings.damped_follow_strength = resolved_df["damped_follow_strength"]
                    if "damped_follow_strength" in mixed_df:
                        _MIXED_FIELDS.add("damped_follow_strength")
                    else:
                        _MIXED_FIELDS.discard("damped_follow_strength")
                else:
                    _MIXED_FIELDS.discard("damped_follow_strength")

                if ik_records:
                    resolved_ik, mixed_ik = aggregate_records(ik_records, ("ik_shape_size",))
                    if "ik_shape_size" in resolved_ik:
                        settings.ik_shape_size = resolved_ik["ik_shape_size"]
                    if "ik_shape_size" in mixed_ik:
                        _MIXED_FIELDS.add("ik_shape_size")
                    else:
                        _MIXED_FIELDS.discard("ik_shape_size")
                else:
                    _MIXED_FIELDS.discard("ik_shape_size")

        _tag_view3d_redraw_safe()
        return True

    def mark_selection_synced(context) -> None:
        """Record the current selection signature without overwriting panel values."""
        global _LAST_SELECTION_SIG
        sig = _selection_signature(context)
        if sig is not _SKIP_EDIT_MODE:
            _LAST_SELECTION_SIG = sig

    def _deferred_selection_sync():
        global _DEFERRED_SYNC_PENDING
        _DEFERRED_SYNC_PENDING = False
        try:
            ctx = bpy.context
            if ctx is not None and getattr(ctx, "scene", None) is not None:
                sync_selection_if_changed(ctx)
        except (AttributeError, RuntimeError, TypeError, ReferenceError):
            pass
        return None

    def schedule_selection_sync_if_needed(context) -> None:
        """Read-only check safe for ``Panel.draw()``; queues a 0s timer if changed."""
        global _DEFERRED_SYNC_PENDING
        if _DEFERRED_SYNC_PENDING or _is_follow_suspended() or is_syncing_selection_ui():
            return
        sig = _selection_signature(context)
        if sig is _SKIP_EDIT_MODE or sig == _LAST_SELECTION_SIG:
            return
        _DEFERRED_SYNC_PENDING = True
        try:
            bpy.app.timers.register(_deferred_selection_sync, first_interval=0.0)
        except (RuntimeError, ValueError):
            _DEFERRED_SYNC_PENDING = False

    def _on_msgbus_selection_change():
        try:
            ctx = bpy.context
            if ctx is not None and getattr(ctx, "scene", None) is not None:
                sync_selection_if_changed(ctx)
        except (AttributeError, RuntimeError, TypeError, ReferenceError):
            pass

    def register_selection_sync_msgbus() -> None:
        """Subscribe to Blender RNA selection changes for responsive panel updates."""
        unregister_selection_sync_msgbus()
        msgbus = getattr(bpy, "msgbus", None)
        if msgbus is None:
            return
        for key in (
            (bpy.types.ArmatureBones, "active"),
            (bpy.types.LayerObjects, "active"),
            (bpy.types.PoseBone, "select"),
            (bpy.types.Bone, "select"),
        ):
            try:
                msgbus.subscribe_rna(
                    key=key,
                    owner=_MSGBUS_OWNER,
                    args=(),
                    notify=_on_msgbus_selection_change,
                )
            except (AttributeError, TypeError, ValueError, RuntimeError):
                pass

    def unregister_selection_sync_msgbus() -> None:
        """Remove all RNA subscriptions owned by this module."""
        msgbus = getattr(bpy, "msgbus", None)
        if msgbus is None:
            return
        try:
            msgbus.clear_by_owner(_MSGBUS_OWNER)
        except (AttributeError, TypeError, RuntimeError):
            pass

    class AYARBS_OT_resolve_mixed_param(bpy.types.Operator):
        """Clear a mixed-value '-' marker so the user can edit the control directly."""

        bl_idname = "rbs.resolve_mixed_param"
        bl_label = "编辑混合参数"
        bl_description = "当前选中的多个骨骼该参数不一致；点击展开并统一编辑此参数（保持 '-' 则应用时保留各自原值）"
        bl_options = {"INTERNAL"}

        prop_name: bpy.props.StringProperty(default="")

        def execute(self, context):
            clear_mixed_field(self.prop_name)
            _tag_view3d_redraw_safe()
            return {"FINISHED"}

else:
    def _tag_view3d_redraw_safe():
        return None

    def read_chain_params(_arm, _cid, _bodies, _joints):
        return {}

    def sync_selection_if_changed(_context, *, force=False, chain_only=False) -> bool:
        return False

    def mark_selection_synced(_context) -> None:
        return None

    def schedule_selection_sync_if_needed(_context) -> None:
        return None

    def register_selection_sync_msgbus() -> None:
        return None

    def unregister_selection_sync_msgbus() -> None:
        return None


import math  # noqa: E402
