"""Bake the rigid-body simulation onto bone keyframes ("bake to frames").

v1.2.0 highlights:
* Preserves existing keyframes outside ``[start, end]`` instead of wiping entire F-curves.
* Optional non-destructive baking onto a duplicated Action (``frames_bake_new_action``).
* Supports ``QUATERNION``, Euler orders, and ``AXIS_ANGLE`` with quaternion sign continuity
  and Euler compatibility to prevent 360-degree flips on export/interpolation.
* Escapes bone identifiers via ``bpy.utils.escape_identifier`` and matches exact data paths
  so ``scale`` curves and custom properties are never removed.
* Prioritizes Blender 4.4+/5.x slotted action ``layers/strips/channelbags`` matched to
  ``animation_data.action_slot`` before falling back to legacy ``action.fcurves``.
* Uses ``foreach_get`` / ``foreach_set`` for linear-time bulk keyframe writes and batches
  scene metadata writes once at completion.
* Stores only object/scene *names* (never live ``bpy.types.ID`` references) across timer
  ticks, wraps timer callbacks in ``try/except`` with automatic rollback, cancels cleanly
  on ``load_pre`` and add-on ``unregister``, and falls back to synchronous execution in
  background/headless mode.
* Mutes ``RBS_SIMULATION*`` constraints including targetless ``RBS_SIMULATION_LIMIT_ROTATION``.
"""
from .core import *

# Sampling steps per timer tick.
_FRAMES_PER_TICK = 1
# Share of the progress bar given to sampling; writing takes the rest.
_SAMPLE_PROGRESS_SHARE = 0.7
# Above this many bone-frames the key data itself becomes the cost.
_LARGE_BAKE_PAIRS = 200000
_SCENE_MUTED_KEY = "rbs_frames_muted_constraints"
_SCENE_BONES_KEY = "rbs_frames_baked_bones"
_SCENE_PREV_ACTIONS_KEY = "rbs_frames_prev_actions"
_FRAME_EPS = 1e-4

_FRAMES_JOB = {}


def _linear_interpolation_code():
    """Look up Blender's RNA integer code for LINEAR keyframe interpolation."""
    try:
        return int(
            bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def _bone_data_path(bone_name, prop):
    """Return an escaped RNA data_path for one pose bone property."""
    esc = bpy.utils.escape_identifier(str(bone_name))
    return f'pose.bones["{esc}"].{prop}'


def _slot_matches(channelbag, slot):
    """Check whether a slotted-action channelbag matches ``slot``."""
    if slot is None:
        return True
    cb_slot = getattr(channelbag, "slot", None)
    if cb_slot is not None and cb_slot == slot:
        return True
    slot_handle = getattr(slot, "handle", None)
    cb_handle = getattr(channelbag, "slot_handle", None)
    if slot_handle is not None and cb_handle is not None:
        return cb_handle == slot_handle
    return False


def _frames_curve_collections(id_data):
    """Return ``[(fcurves_collection, fcurve)]`` across Blender 4.2–5.x action layouts."""
    animation_data = getattr(id_data, "animation_data", None)
    action = animation_data.action if animation_data is not None else None
    if action is None:
        return []
    # Prefer Blender 4.4+/5.x slotted actions when layers exist, so multi-slot
    # actions on 4.4 (which still exposes a legacy action.fcurves shim) bind to
    # the exact slot owned by this armature.
    layers = getattr(action, "layers", None)
    if layers is not None and len(layers) > 0:
        slot = getattr(animation_data, "action_slot", None)
        pairs = []
        for layer in layers:
            for strip in getattr(layer, "strips", ()):
                for channelbag in getattr(strip, "channelbags", ()):
                    if not _slot_matches(channelbag, slot):
                        continue
                    fcurves = channelbag.fcurves
                    pairs.extend((fcurves, fcurve) for fcurve in fcurves)
        if pairs or not hasattr(action, "fcurves"):
            return pairs
    if hasattr(action, "fcurves"):
        return [(action.fcurves, fcurve) for fcurve in action.fcurves]
    return []


def _tag_view3d_redraw():
    """Request sidebar/3D View redraw so writing-phase progress bars update live."""
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for window in getattr(wm, "windows", ()):
        screen = getattr(window, "screen", None)
        if screen is None:
            continue
        for area in getattr(screen, "areas", ()):
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _clear_fcurve_points(kp):
    """Clear all keyframe points without O(K^2) head removal."""
    clear_fn = getattr(kp, "clear", None)
    if callable(clear_fn):
        clear_fn()
        return
    while len(kp):
        kp.remove(kp[-1], fast=True)


def _merge_keyframe_interval(
    old_frames,
    old_values,
    old_interps,
    new_frames,
    new_values,
    start,
    end,
    linear_code,
):
    """Preserve points strictly outside ``[start, end]`` and insert new baked points."""
    lo = float(start) - _FRAME_EPS
    hi = float(end) + _FRAME_EPS
    before = []
    after = []
    for frame, value, interp in zip(old_frames, old_values, old_interps):
        if frame < lo:
            before.append((float(frame), float(value), interp))
        elif frame > hi:
            after.append((float(frame), float(value), interp))
    middle = [
        (float(frame), float(value), linear_code)
        for frame, value in zip(new_frames, new_values)
    ]
    merged = before + middle + after
    merged.sort(key=lambda item: item[0])
    flat_co = []
    interps = []
    for frame, value, interp in merged:
        flat_co.append(frame)
        flat_co.append(value)
        interps.append(interp)
    return len(merged), flat_co, interps


def _strip_fcurve_interval(fcurve, start, end):
    """Remove keys inside ``[start, end]``; return True if the curve is now empty."""
    kp = fcurve.keyframe_points
    count = len(kp)
    if count == 0:
        return True
    old_co = [0.0] * (count * 2)
    kp.foreach_get("co", old_co)
    linear_code = _linear_interpolation_code()
    has_int_interp = linear_code is not None
    if has_int_interp:
        old_interps = [0] * count
        try:
            kp.foreach_get("interpolation", old_interps)
        except (TypeError, ValueError, RuntimeError):
            has_int_interp = False
    if not has_int_interp:
        old_interps = [kp[i].interpolation for i in range(count)]

    lo = float(start) - _FRAME_EPS
    hi = float(end) + _FRAME_EPS
    kept_co = []
    kept_interps = []
    for idx in range(count):
        frame = old_co[idx * 2]
        if lo <= frame <= hi:
            continue
        kept_co.append(frame)
        kept_co.append(old_co[idx * 2 + 1])
        kept_interps.append(old_interps[idx])
    if not kept_co:
        return True
    if len(kept_interps) == count:
        return False
    _clear_fcurve_points(kp)
    kp.add(len(kept_interps))
    kp.foreach_set("co", kept_co)
    if has_int_interp:
        kp.foreach_set("interpolation", kept_interps)
    else:
        for idx, interp in enumerate(kept_interps):
            kp[idx].interpolation = interp
    fcurve.update()
    return False


def _flush_baked_metadata(scene, baked_entries, muted_entries, prev_actions=None):
    """Persist accumulated bake metadata onto ``scene`` in a single JSON IDProperty write."""
    if baked_entries:
        existing = _read_scene_json_list(scene, _SCENE_BONES_KEY)
        by_key = {(str(item[0]), str(item[1])): list(item) for item in existing if isinstance(item, (list, tuple)) and len(item) >= 2}
        for entry in baked_entries:
            by_key[(str(entry[0]), str(entry[1]))] = list(entry)
        _write_scene_json_list(scene, _SCENE_BONES_KEY, list(by_key.values()))
    if muted_entries:
        existing_muted = _read_scene_json_list(scene, _SCENE_MUTED_KEY)
        seen = {tuple(str(x) for x in item) for item in existing_muted if isinstance(item, (list, tuple)) and len(item) >= 3}
        for entry in muted_entries:
            key = (str(entry[0]), str(entry[1]), str(entry[2]))
            if key not in seen:
                seen.add(key)
                existing_muted.append(list(key))
        _write_scene_json_list(scene, _SCENE_MUTED_KEY, existing_muted)
    if prev_actions:
        existing_prev = _read_scene_json_list(scene, _SCENE_PREV_ACTIONS_KEY)
        prev_map = {str(item[0]): list(item) for item in existing_prev if isinstance(item, (list, tuple)) and len(item) >= 2}
        for entry in prev_actions:
            arm_name = str(entry[0])
            if arm_name not in prev_map:
                prev_map[arm_name] = list(entry)
        _write_scene_json_list(scene, _SCENE_PREV_ACTIONS_KEY, list(prev_map.values()))
    _invalidate_ui_cache()


def _restore_prev_actions(scene, only_armatures=None):
    """Switch armatures back to their original actions when baked onto copies."""
    record = _read_scene_json_list(scene, _SCENE_PREV_ACTIONS_KEY)
    if not record:
        return 0
    restored = 0
    remaining = []
    for entry in record:
        if not isinstance(entry, (list, tuple)) or len(entry) < 3:
            continue
        arm_name, prev_action_name, baked_action_name = str(entry[0]), str(entry[1]), str(entry[2])
        if only_armatures is not None and arm_name not in only_armatures:
            remaining.append(list(entry))
            continue
        arm = bpy.data.objects.get(arm_name)
        if arm is not None and arm.animation_data is not None:
            current = arm.animation_data.action
            if current is not None and current.name == baked_action_name:
                prev_act = bpy.data.actions.get(prev_action_name) if prev_action_name else None
                arm.animation_data.action = prev_act
                restored += 1
                if current.users == 0:
                    try:
                        bpy.data.actions.remove(current)
                    except (RuntimeError, ReferenceError):
                        pass
    _write_scene_json_list(scene, _SCENE_PREV_ACTIONS_KEY, remaining)
    return restored


def _clear_baked_bones(scene, only=None):
    """Remove baked bone fcurve intervals/channels recorded on ``scene``; return count."""
    record = _read_scene_json_list(scene, _SCENE_BONES_KEY)
    if not record:
        return 0
    by_armature = {}
    for entry in record:
        if not isinstance(entry, (list, tuple)) or len(entry) < 2:
            continue
        arm_name = str(entry[0])
        bone_name = str(entry[1])
        if only is not None and (arm_name, bone_name) not in only:
            continue
        by_armature.setdefault(arm_name, []).append(entry)
    cleared = 0
    for arm_name, entries in by_armature.items():
        armature = bpy.data.objects.get(arm_name)
        if armature is None:
            continue
        path_ranges = {}
        for entry in entries:
            bone_name = str(entry[1])
            has_range = len(entry) >= 6
            interval = (int(entry[2]), int(entry[3])) if has_range else None
            rot_channel = str(entry[4]) if has_range and entry[4] else None
            rot_only = bool(entry[5]) if has_range else False
            props = []
            if not rot_only:
                props.append("location")
            if rot_channel:
                props.append(rot_channel)
            else:
                props.extend(("rotation_quaternion", "rotation_euler", "rotation_axis_angle"))
            for prop in props:
                path_ranges[_bone_data_path(bone_name, prop)] = interval
        for collection, fcurve in list(_frames_curve_collections(armature)):
            if fcurve.data_path not in path_ranges:
                continue
            interval = path_ranges[fcurve.data_path]
            try:
                if interval is None or _strip_fcurve_interval(fcurve, interval[0], interval[1]):
                    collection.remove(fcurve)
                cleared += 1
            except (RuntimeError, TypeError, ReferenceError):
                pass
    remaining = [
        list(entry) for entry in record
        if only is not None and isinstance(entry, (list, tuple)) and len(entry) >= 2 and (str(entry[0]), str(entry[1])) not in only
    ]
    _write_scene_json_list(scene, _SCENE_BONES_KEY, remaining)
    _invalidate_ui_cache()
    return cleared


def _proxy_driven_constraints(pose_bone):
    """Constraints on ``pose_bone`` belonging to or reading RBS simulation proxies."""
    found = []
    for constraint in pose_bone.constraints:
        if constraint.name.startswith(f"{PREFIX}SIMULATION"):
            found.append(constraint)
            continue
        target = getattr(constraint, "target", None)
        if target is not None and target.get("rbs_generated"):
            found.append(constraint)
    return found


def _selected_chain_ids_for_armature(context, armature):
    """Return RBS chain IDs touched by the currently selected bones on ``armature``."""
    selected = set(_selected_bone_names(context, armature))
    if not selected:
        return set()
    chain_ids = set()
    for obj in bpy.data.objects:
        if not obj.get("rbs_generated") or obj.get("rbs_armature") != armature.name:
            continue
        if obj.get("rbs_kind") not in (BODY_PROXY_KINDS | {"ANCHOR"}):
            continue
        if obj.get("rbs_bone") in selected and obj.get("rbs_chain_id"):
            chain_ids.add(str(obj.get("rbs_chain_id")))
    return chain_ids


def _frames_bone_targets(context, scope="ACTIVE_ARMATURE"):
    """Return ``[(armature_name, sorted_bone_names)]`` filtered by ``scope``."""
    active_obj = getattr(context, "object", None)
    active_arm = active_obj if active_obj is not None and active_obj.type == "ARMATURE" else None
    filter_arm_name = None
    filter_chain_ids = None
    if scope in {"ACTIVE_ARMATURE", "SELECTED_CHAINS"} and active_arm is not None:
        filter_arm_name = active_arm.name
    if scope == "SELECTED_CHAINS" and active_arm is not None:
        filter_chain_ids = _selected_chain_ids_for_armature(context, active_arm)
        if not filter_chain_ids:
            return []

    grouped = {}
    for obj in bpy.data.objects:
        if not obj.get("rbs_generated"):
            continue
        kind = obj.get("rbs_kind")
        if kind not in BODY_PROXY_KINDS and not (filter_chain_ids and kind == "ANCHOR"):
            continue
        arm_name = str(obj.get("rbs_armature", "") or "")
        if filter_arm_name and arm_name != filter_arm_name:
            continue
        if filter_chain_ids is not None and str(obj.get("rbs_chain_id", "")) not in filter_chain_ids:
            continue
        armature = bpy.data.objects.get(arm_name)
        bone_name = obj.get("rbs_bone")
        if armature is None or armature.type != "ARMATURE" or not bone_name:
            continue
        if bone_name not in armature.pose.bones:
            continue
        grouped.setdefault(armature.name, set()).add(bone_name)

    if filter_chain_ids is None:
        for armature in bpy.data.objects:
            if armature.type != "ARMATURE":
                continue
            if filter_arm_name and armature.name != filter_arm_name:
                continue
            for pose_bone in armature.pose.bones:
                if _proxy_driven_constraints(pose_bone):
                    grouped.setdefault(armature.name, set()).add(pose_bone.name)
    else:
        # Also catch chain roots whose DAMPED_TRACK targets a ROOT_FOLLOW proxy in the selected chains.
        if active_arm is not None:
            for pose_bone in active_arm.pose.bones:
                for con in _proxy_driven_constraints(pose_bone):
                    target = getattr(con, "target", None)
                    if target is not None and str(target.get("rbs_chain_id", "")) in filter_chain_ids:
                        grouped.setdefault(active_arm.name, set()).add(pose_bone.name)
                        break

    return [(arm_name, sorted(grouped[arm_name])) for arm_name in sorted(grouped)]


def _bone_key_channel(pose_bone):
    mode = str(getattr(pose_bone, "rotation_mode", "QUATERNION"))
    if mode == "QUATERNION":
        return "rotation_quaternion"
    if mode == "AXIS_ANGLE":
        return "rotation_axis_angle"
    return "rotation_euler"


def _bone_local_basis(evaluated_armature, pose_bone, evaluated_bone, pose_matrix):
    """Convert an evaluated armature-space pose matrix into local ``matrix_basis``."""
    bone = pose_bone.bone
    inherit_rot = bool(getattr(bone, "use_inherit_rotation", True))
    inherit_scale = str(getattr(bone, "inherit_scale", "FULL"))
    if pose_bone.parent is not None and (not inherit_rot or inherit_scale != "FULL"):
        try:
            return evaluated_armature.convert_space(
                pose_bone=evaluated_bone,
                matrix=pose_matrix,
                from_space="POSE",
                to_space="LOCAL",
            ).copy()
        except (AttributeError, RuntimeError, ValueError):
            pass

    rest = bone.matrix_local
    parent = pose_bone.parent
    if parent is None:
        base = rest
    else:
        parent_rest = parent.bone.matrix_local
        if abs(parent_rest.determinant()) < 1e-12:
            return Matrix.Identity(4)
        evaluated_parent = evaluated_armature.pose.bones.get(parent.name)
        parent_matrix = (
            evaluated_parent.matrix if evaluated_parent is not None else parent.matrix
        )
        base = parent_matrix @ parent_rest.inverted() @ rest
    if abs(base.determinant()) < 1e-12:
        return Matrix.Identity(4)
    return base.inverted() @ pose_matrix


def _extract_channel_series(matrices, channel, rotation_mode="XYZ", rotation_only=False):
    """Extract per-channel float lists with quaternion/Euler continuity."""
    series = {}
    if not rotation_only:
        series[("location", 0)] = []
        series[("location", 1)] = []
        series[("location", 2)] = []
    if channel == "rotation_quaternion":
        for i in range(4):
            series[(channel, i)] = []
    elif channel == "rotation_axis_angle":
        for i in range(4):
            series[(channel, i)] = []
    else:
        for i in range(3):
            series[(channel, i)] = []

    prev_quat = None
    prev_euler = None
    for matrix in matrices:
        if not rotation_only:
            loc = matrix.translation
            series[("location", 0)].append(float(loc.x))
            series[("location", 1)].append(float(loc.y))
            series[("location", 2)].append(float(loc.z))
        if channel == "rotation_quaternion":
            q = matrix.to_quaternion()
            if prev_quat is not None and prev_quat.dot(q) < 0.0:
                q.negate()
            prev_quat = q.copy()
            series[(channel, 0)].append(float(q.w))
            series[(channel, 1)].append(float(q.x))
            series[(channel, 2)].append(float(q.y))
            series[(channel, 3)].append(float(q.z))
        elif channel == "rotation_axis_angle":
            q = matrix.to_quaternion()
            if prev_quat is not None and prev_quat.dot(q) < 0.0:
                q.negate()
            prev_quat = q.copy()
            axis, angle = q.to_axis_angle()
            if axis.length < 1e-8:
                axis = Vector((0.0, 1.0, 0.0))
                angle = 0.0
            series[(channel, 0)].append(float(angle))
            series[(channel, 1)].append(float(axis.x))
            series[(channel, 2)].append(float(axis.y))
            series[(channel, 3)].append(float(axis.z))
        else:
            euler = (
                matrix.to_euler(rotation_mode, prev_euler)
                if prev_euler is not None
                else matrix.to_euler(rotation_mode)
            )
            prev_euler = euler.copy()
            series[(channel, 0)].append(float(euler.x))
            series[(channel, 1)].append(float(euler.y))
            series[(channel, 2)].append(float(euler.z))
    return series


def _write_bone_frames_bulk(
    armature,
    bone_name,
    matrices,
    frames,
    start,
    end,
    channel,
    rotation_mode,
    rotation_only=False,
):
    """Merge sampled frames into ``[start, end]`` using ``foreach_set``."""
    loc_path = _bone_data_path(bone_name, "location")
    rot_path = _bone_data_path(bone_name, channel)
    wanted = {}
    for _collection, fcurve in _frames_curve_collections(armature):
        if not rotation_only and fcurve.data_path == loc_path:
            wanted[("location", fcurve.array_index)] = fcurve
        elif fcurve.data_path == rot_path:
            wanted[(channel, fcurve.array_index)] = fcurve

    series = _extract_channel_series(matrices, channel, rotation_mode, rotation_only)
    if any(key not in wanted for key in series):
        return 0

    linear_code = _linear_interpolation_code()
    for key, new_values in series.items():
        fcurve = wanted[key]
        kp = fcurve.keyframe_points
        count = len(kp)
        old_frames = []
        old_values = []
        use_int_interp = linear_code is not None
        if count > 0:
            old_co = [0.0] * (count * 2)
            kp.foreach_get("co", old_co)
            old_frames = old_co[0::2]
            old_values = old_co[1::2]
            if use_int_interp:
                old_interps = [0] * count
                try:
                    kp.foreach_get("interpolation", old_interps)
                except (TypeError, ValueError, RuntimeError):
                    use_int_interp = False
            if not use_int_interp:
                old_interps = [kp[i].interpolation for i in range(count)]
        else:
            old_interps = []

        total, flat_co, interps = _merge_keyframe_interval(
            old_frames,
            old_values,
            old_interps,
            frames,
            new_values,
            start,
            end,
            linear_code if use_int_interp else "LINEAR",
        )
        _clear_fcurve_points(kp)
        kp.add(total)
        kp.foreach_set("co", flat_co)
        if use_int_interp:
            kp.foreach_set("interpolation", interps)
        else:
            for idx, interp in enumerate(interps):
                kp[idx].interpolation = interp
        fcurve.update()
    return len(frames)


def _write_bone_frames(armature, bone_name, matrices, frames, start, end, rotation_only=False):
    """Write one bone's sampled bases as keyframes; return ``(frames_written, channel)``."""
    if not matrices or not frames:
        return 0, "rotation_quaternion"
    pose_bone = armature.pose.bones.get(bone_name)
    if pose_bone is None:
        return 0, "rotation_quaternion"
    channel = _bone_key_channel(pose_bone)
    # Seed the action, slot (4.4+/5.x), and F-curves through the supported API.
    saved_basis = pose_bone.matrix_basis.copy()
    pose_bone.matrix_basis = matrices[0]
    if not rotation_only:
        pose_bone.keyframe_insert("location", frame=frames[0])
    pose_bone.keyframe_insert(channel, frame=frames[0])
    written = _write_bone_frames_bulk(
        armature,
        bone_name,
        matrices,
        frames,
        start,
        end,
        channel,
        pose_bone.rotation_mode,
        rotation_only=rotation_only,
    )
    if not written:
        for frame, matrix in zip(frames[1:], matrices[1:]):
            pose_bone.matrix_basis = matrix
            if not rotation_only:
                pose_bone.keyframe_insert("location", frame=frame)
            pose_bone.keyframe_insert(channel, frame=frame)
    pose_bone.matrix_basis = saved_basis
    return len(frames), channel


def _duplicate_action_for_bake(armature):
    """Duplicate ``armature``'s active action so original keyframes stay untouched."""
    ad = armature.animation_data_create()
    prev_action = ad.action
    prev_name = prev_action.name if prev_action is not None else ""
    if prev_action is not None:
        prev_slot = getattr(ad, "action_slot", None)
        prev_slot_id = getattr(prev_slot, "identifier", None) if prev_slot is not None else None
        new_action = prev_action.copy()
        new_action.name = f"{prev_action.name}_RBS_Baked"
        ad.action = new_action
        if prev_slot_id and hasattr(new_action, "slots") and hasattr(ad, "action_slot"):
            matched = next(
                (s for s in new_action.slots if getattr(s, "identifier", None) == prev_slot_id),
                None,
            )
            if matched is not None:
                try:
                    ad.action_slot = matched
                except (AttributeError, RuntimeError, TypeError):
                    pass
    else:
        new_action = bpy.data.actions.new(name=f"{armature.name}_RBS_Baked")
        ad.action = new_action
    return [armature.name, prev_name, new_action.name]


def _restore_muted_constraints(scene, only=None):
    """Un-mute constraints muted by bake-to-frames; return count restored."""
    record = _read_scene_json_list(scene, _SCENE_MUTED_KEY)
    restored = 0
    remaining = []
    for entry in record:
        if not isinstance(entry, (list, tuple)) or len(entry) < 3:
            continue
        arm_name, bone_name, constraint_name = str(entry[0]), str(entry[1]), str(entry[2])
        if only is not None and (arm_name, bone_name) not in only:
            remaining.append(list(entry))
            continue
        armature = bpy.data.objects.get(arm_name)
        if armature is None or armature.type != "ARMATURE":
            continue
        pose_bone = armature.pose.bones.get(bone_name)
        if pose_bone is None:
            continue
        constraint = pose_bone.constraints.get(constraint_name)
        if constraint is None:
            continue
        constraint.mute = False
        restored += 1
    _write_scene_json_list(scene, _SCENE_MUTED_KEY, remaining)
    _invalidate_ui_cache()
    return restored


def _state_scene_and_settings(state):
    """Resolve current scene & settings by name (never keep stale ID pointers)."""
    scene = bpy.data.scenes.get(state.get("scene_name", ""))
    if scene is None:
        return None, None
    return scene, getattr(scene, "rbs_settings", None)


def _bake_to_frames_step(state):
    """Sample one frame. Return False once the frame list is complete."""
    sample_index = state["sample_index"]
    sample_frames = state["sample_frames"]
    if sample_index >= len(sample_frames):
        return False
    scene, settings = _state_scene_and_settings(state)
    if scene is None or settings is None:
        raise RuntimeError("Target scene was removed during bake-to-frames")
    frame = sample_frames[sample_index]
    scene.frame_set(frame)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for arm_name, bone_names in state["targets"]:
        armature = bpy.data.objects.get(arm_name)
        if armature is None or armature.type != "ARMATURE":
            continue
        evaluated_armature = armature.evaluated_get(depsgraph)
        for bone_name in bone_names:
            evaluated_bone = evaluated_armature.pose.bones.get(bone_name)
            pose_bone = armature.pose.bones.get(bone_name)
            if evaluated_bone is None or pose_bone is None:
                continue
            state["data"][(arm_name, bone_name)].append(
                _bone_local_basis(
                    evaluated_armature, pose_bone, evaluated_bone, evaluated_bone.matrix
                )
            )
    state["sample_index"] = sample_index + 1
    done = state["sample_index"]
    total = max(len(sample_frames), 1)
    settings.frames_bake_progress = _SAMPLE_PROGRESS_SHARE * done / total
    settings.frames_bake_status = _ui_text(
        bpy.context,
        f"正在采样骨骼第 {frame} 帧（{done}/{total}）",
        f"Sampling frame {frame} ({done}/{total})",
    )
    return True


def _write_frames_step(state):
    """Key one bone and mute its simulation constraints. False when all are done."""
    index = state["write_index"]
    entries = state["entries"]
    if index >= len(entries):
        return False
    scene, settings = _state_scene_and_settings(state)
    if scene is None or settings is None:
        raise RuntimeError("Target scene was removed during bake-to-frames")
    arm_name, bone_name = entries[index]
    armature = bpy.data.objects.get(arm_name)
    if armature is not None and armature.type == "ARMATURE":
        if state["new_action"] and arm_name not in state["duplicated_armatures"]:
            state["duplicated_armatures"].add(arm_name)
            state["prev_actions"].append(_duplicate_action_for_bake(armature))
        matrices = state["data"].get((arm_name, bone_name)) or []
        frames = state["sample_frames"][: len(matrices)]
        written, channel = _write_bone_frames(
            armature,
            bone_name,
            matrices,
            frames,
            state["start"],
            state["end"],
            rotation_only=state["rotation_only"],
        )
        pose_bone = armature.pose.bones.get(bone_name)
        muted_now = 0
        if pose_bone is not None:
            for constraint in _proxy_driven_constraints(pose_bone):
                if constraint.mute:
                    continue
                constraint.mute = True
                state["muted_records"].append([arm_name, bone_name, constraint.name])
                muted_now += 1
        state["baked_records"].append(
            [arm_name, bone_name, state["start"], state["end"], channel, bool(state["rotation_only"])]
        )
        state["written"] += written
        state["muted"] += muted_now
    state["write_index"] = index + 1
    settings.frames_bake_progress = _SAMPLE_PROGRESS_SHARE + (
        (1.0 - _SAMPLE_PROGRESS_SHARE) * state["write_index"] / max(len(entries), 1)
    )
    settings.frames_bake_status = _ui_text(
        bpy.context,
        f"正在写入骨骼关键帧 {state['write_index']} / {len(entries)} 根骨骼",
        f"Writing keys {state['write_index']} / {len(entries)} bones",
    )
    _tag_view3d_redraw()
    return True


def _revert_partial_frames(state):
    """Undo bones written so far by the in-flight job so Stop/error leaves no debris."""
    if not state:
        return 0
    scene, _settings = _state_scene_and_settings(state)
    if scene is None:
        return 0
    # Flush in-memory records first so the standard clear/restore helpers handle them.
    _flush_baked_metadata(
        scene,
        state.get("baked_records", ()),
        state.get("muted_records", ()),
        state.get("prev_actions", ()),
    )
    written_keys = {
        (arm_name, bone_name)
        for arm_name, bone_name in state["entries"][: state.get("write_index", 0)]
    }
    reverted = _clear_baked_bones(scene, only=written_keys) if written_keys else 0
    _restore_muted_constraints(scene, only=written_keys if written_keys else None)
    if state.get("duplicated_armatures"):
        _restore_prev_actions(scene, only_armatures=state["duplicated_armatures"])
    original_frame = state.get("original_frame")
    if original_frame is not None:
        try:
            scene.frame_set(int(original_frame))
        except (RuntimeError, TypeError):
            pass
    return reverted


def _finalize_frames_bake(state):
    """Commit batched metadata, restore frame, push Undo step, and clear job state."""
    scene, settings = _state_scene_and_settings(state)
    if scene is not None:
        _flush_baked_metadata(
            scene,
            state["baked_records"],
            state["muted_records"],
            state["prev_actions"],
        )
        try:
            scene.frame_set(int(state["original_frame"]))
        except (RuntimeError, TypeError):
            pass
    if settings is not None:
        settings.frames_bake_running = False
        settings.frames_bake_progress = 1.0
        settings.frames_bake_status = _ui_text(
            bpy.context,
            f"已完成：{len(state['entries'])} 根骨骼，第 {state['start']}-{state['end']} 帧",
            f"Done: {len(state['entries'])} bones, frames {state['start']}-{state['end']}",
        )
    print(
        "RBS bake to frames finished: "
        f"{len(state['entries'])} bones, frames {state['start']}-{state['end']}, "
        f"step {state['step']}, {state['written']} bone-frames, {state['muted']} constraints muted"
    )
    _FRAMES_JOB.clear()
    _tag_view3d_redraw()
    try:
        bpy.ops.ed.undo_push(message="RBS Bake to Frames")
    except (AttributeError, RuntimeError):
        pass


def cancel_active_frames_bake(revert=False):
    """Unregister any running bake-to-frames timer and clear transient state."""
    state = _FRAMES_JOB.pop("state", None)
    try:
        if bpy.app.timers.is_registered(_frames_bake_timer):
            bpy.app.timers.unregister(_frames_bake_timer)
    except (AttributeError, RuntimeError, ValueError):
        pass
    reverted = _revert_partial_frames(state) if (revert and state) else 0
    if state:
        _scene, settings = _state_scene_and_settings(state)
        if settings is not None:
            settings.frames_bake_running = False
            settings.frames_bake_progress = 0.0
            settings.frames_bake_status = ""
    return reverted


@persistent
def _rbs_load_pre(_dummy):
    """Stop any running bake-to-frames timer before Blender unloads the current file."""
    cancel_active_frames_bake(revert=False)


def _run_frames_bake_sync(state):
    """Execute the full sample + write pipeline synchronously (background/headless mode)."""
    try:
        while _bake_to_frames_step(state):
            pass
        state["phase"] = "write"
        while _write_frames_step(state):
            pass
        _finalize_frames_bake(state)
    except Exception as exc:
        _revert_partial_frames(state)
        _scene, settings = _state_scene_and_settings(state)
        if settings is not None:
            settings.frames_bake_running = False
            settings.frames_bake_progress = 0.0
            settings.frames_bake_status = f"烘焙失败：{exc}"
        _FRAMES_JOB.clear()
        raise


def _has_already_muted_targets(scene, entries):
    """Return True when target bones already have constraints muted by a prior bake."""
    muted_record = {
        (str(item[0]), str(item[1]))
        for item in _read_scene_json_list(scene, _SCENE_MUTED_KEY)
        if isinstance(item, (list, tuple)) and len(item) >= 3
    }
    return any((arm_name, bone_name) in muted_record for arm_name, bone_name in entries)


class AYARBS_OT_bake_to_frames(bpy.types.Operator):
    """Turn the simulated chain into ordinary bone keyframes."""

    bl_idname = "rbs.bake_to_frames"
    bl_label = "烘焙到关键帧"
    bl_description = (
        "把刚体模拟的结果烘焙成骨骼关键帧：保留范围外的原有动画，支持仅旋转通道、"
        "采样步长、当前骨架/仅选中链范围以及复制到新 Action。前后台均可安全运行并支持随时停止"
    )
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return context.scene is not None

    def execute(self, context):
        scene = context.scene
        settings = getattr(scene, "rbs_settings", None)
        if settings is None:
            self.report({"ERROR"}, "缺少插件设置，无法烘焙到关键帧")
            return {"CANCELLED"}
        if _FRAMES_JOB or settings.frames_bake_running:
            self.report({"WARNING"}, "关键帧烘焙已经在进行中")
            return {"CANCELLED"}
        if _rigid_body_cache_is_baking(scene):
            self.report({"WARNING"}, "刚体缓存正在烘焙中，请先等待它完成")
            return {"CANCELLED"}

        _apply_bake_frame_range(settings, context)
        cache = _rigid_body_cache_point_cache(scene)
        if cache is None:
            self.report({"ERROR"}, "当前场景没有刚体世界，无法烘焙到关键帧")
            return {"CANCELLED"}
        start = int(cache.frame_start)
        end = int(cache.frame_end)
        if end < start:
            self.report({"ERROR"}, "刚体缓存帧范围无效，请先设置结束帧")
            return {"CANCELLED"}

        scope = str(getattr(settings, "frames_bake_scope", "ACTIVE_ARMATURE") or "ACTIVE_ARMATURE")
        targets = _frames_bone_targets(context, scope=scope)
        entries = [(arm_name, name) for arm_name, names in targets for name in names]
        if not entries:
            self.report(
                {"WARNING"},
                _ui_text(
                    context,
                    "当前范围内没有找到由刚体代理驱动的骨骼",
                    "No rigid-body driven bones found in the selected scope",
                ),
            )
            return {"CANCELLED"}

        if _has_already_muted_targets(scene, entries):
            self.report(
                {"WARNING"},
                _ui_text(
                    context,
                    "目标骨骼的物理约束已被上次关键帧烘焙静音，请先点击「删除关键帧」恢复物理驱动后再重新烘焙",
                    "Target physics constraints are already muted by a prior keyframe bake; delete keyframes first",
                ),
            )
            return {"CANCELLED"}

        muted_arms = [
            arm_name for arm_name, _names in targets
            if (arm_obj := bpy.data.objects.get(arm_name)) is not None
            and arm_obj.get("rbs_physics_muted")
        ]
        if muted_arms:
            self.report(
                {"WARNING"},
                _ui_text(
                    context,
                    f"骨架 {', '.join(muted_arms)} 的物理驱动当前处于手动静音状态，请先取消静音后再烘焙关键帧",
                    f"Physics is currently muted on {', '.join(muted_arms)}; unmute before baking keyframes",
                ),
            )
            return {"CANCELLED"}

        step = max(1, int(getattr(settings, "frames_bake_step", 1) or 1))
        sample_frames = list(range(start, end + 1, step))
        if sample_frames[-1] != end:
            sample_frames.append(end)
        rotation_only = bool(getattr(settings, "frames_bake_rotation_only", False))
        new_action = bool(getattr(settings, "frames_bake_new_action", False))

        pairs = len(entries) * len(sample_frames)
        channels_per_bone = 4 if rotation_only else 7
        if pairs > _LARGE_BAKE_PAIRS:
            self.report(
                {"WARNING"},
                f"本次共 {pairs} 个「骨骼×帧」（约 {pairs * channels_per_bone} 个关键帧）："
                "写入分片进行、可随时停止，但关键帧数据本身会明显增加文件体积",
            )

        state = {
            "scene_name": scene.name,
            "targets": targets,
            "entries": entries,
            "data": {(arm_name, name): [] for arm_name, name in entries},
            "start": start,
            "end": end,
            "step": step,
            "sample_frames": sample_frames,
            "sample_index": 0,
            "original_frame": int(scene.frame_current),
            "phase": "sample",
            "write_index": 0,
            "written": 0,
            "muted": 0,
            "rotation_only": rotation_only,
            "new_action": new_action,
            "duplicated_armatures": set(),
            "baked_records": [],
            "muted_records": [],
            "prev_actions": [],
            "source": "已烘焙缓存" if getattr(cache, "is_baked", False) else "实时模拟",
        }
        _FRAMES_JOB.clear()
        _FRAMES_JOB["state"] = state
        settings.frames_bake_running = True
        settings.frames_bake_progress = 0.0
        settings.frames_bake_status = f"准备采样第 {start}-{end} 帧"

        # Background/headless runs have no interactive event loop for app timers.
        if getattr(bpy.app, "background", False):
            try:
                _run_frames_bake_sync(state)
            except Exception as exc:
                self.report({"ERROR"}, f"关键帧烘焙失败：{exc}")
                return {"CANCELLED"}
            self.report(
                {"INFO"},
                f"已完成关键帧烘焙：{len(entries)} 根骨骼（{len(targets)} 个骨架），"
                f"第 {start}-{end} 帧（步长 {step}，来源：{state['source']}）",
            )
            return {"FINISHED"}

        try:
            bpy.app.timers.register(_frames_bake_timer, first_interval=0.01)
        except (RuntimeError, ValueError) as exc:
            _FRAMES_JOB.clear()
            settings.frames_bake_running = False
            settings.frames_bake_status = ""
            self.report({"ERROR"}, f"无法启动关键帧烘焙：{exc}")
            return {"CANCELLED"}
        self.report(
            {"INFO"},
            f"已开始烘焙到关键帧：{len(entries)} 根骨骼（{len(targets)} 个骨架），"
            f"第 {start}-{end} 帧（步长 {step}，来源：{state['source']}）",
        )
        return {"FINISHED"}


class AYARBS_OT_bake_cache_and_frames(bpy.types.Operator):
    """Bake the rigid-body point cache first, then bake bone keyframes."""

    bl_idname = "rbs.bake_cache_and_frames"
    bl_label = "缓存并转关键帧"
    bl_description = "先烘焙刚体点缓存确保结果可复现，再自动开始烘焙骨骼关键帧"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return context.scene is not None

    def execute(self, context):
        cache_result = bpy.ops.rbs.bake_cache()
        if "FINISHED" not in cache_result:
            self.report({"WARNING"}, "点缓存烘焙未完成，已取消后续关键帧烘焙")
            return {"CANCELLED"}
        return bpy.ops.rbs.bake_to_frames()


class AYARBS_OT_stop_frames_bake(bpy.types.Operator):
    """Stop a running bake-to-frames and leave no half-baked state."""

    bl_idname = "rbs.stop_frames_bake"
    bl_label = "停止关键帧烘焙"
    bl_description = (
        "中断正在进行的「烘焙到关键帧」：采样阶段丢弃已采样数据，"
        "写入阶段撤回本次已写入的关键帧区间并恢复被静音的约束"
    )
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        settings = getattr(context.scene, "rbs_settings", None)
        return bool(_FRAMES_JOB) or (settings is not None and bool(settings.frames_bake_running))

    def execute(self, context):
        settings = context.scene.rbs_settings
        reverted = cancel_active_frames_bake(revert=True)
        settings.frames_bake_running = False
        settings.frames_bake_progress = 0.0
        settings.frames_bake_status = _ui_text(
            context, "已停止（未留下关键帧）", "Stopped (reverted)"
        )
        _tag_view3d_redraw()
        if reverted:
            self.report(
                {"INFO"},
                f"已停止关键帧烘焙：撤回了 {reverted} 条已写入的关键帧通道，并恢复被静音的约束",
            )
        else:
            self.report({"INFO"}, "已停止关键帧烘焙，未写入任何关键帧")
        return {"FINISHED"}


class AYARBS_OT_delete_frames_bake(bpy.types.Operator):
    """Remove the baked bone keyframes and give the bones back to the proxies."""

    bl_idname = "rbs.delete_frames_bake"
    bl_label = "删除关键帧烘焙"
    bl_description = (
        "删除「烘焙到关键帧」写入的骨骼关键帧区间（保留区间外原有动画），"
        "恢复被静音的物理约束，并在烘焙到新动作时切回原动作"
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.scene is not None

    def execute(self, context):
        scene = context.scene
        settings = getattr(scene, "rbs_settings", None)
        if _FRAMES_JOB or (settings is not None and settings.frames_bake_running):
            self.report({"WARNING"}, "关键帧烘焙正在进行中，请先停止")
            return {"CANCELLED"}
        cleared = _clear_baked_bones(scene)
        restored = _restore_muted_constraints(scene)
        restored_actions = _restore_prev_actions(scene)
        if settings is not None:
            settings.frames_bake_progress = 0.0
            settings.frames_bake_status = ""
        if not cleared and not restored and not restored_actions:
            self.report({"WARNING"}, "没有找到由「烘焙到关键帧」生成的骨骼动画")
            return {"CANCELLED"}
        msg = f"已清理 {cleared} 条骨骼关键帧通道，并恢复 {restored} 个被静音的约束"
        if restored_actions:
            msg += f"（已恢复 {restored_actions} 个骨架的原始动作）"
        self.report({"INFO"}, msg)
        return {"FINISHED"}


def _frames_bake_timer():
    """Advance the bake-to-frames job; re-registers itself until done or errored."""
    state = _FRAMES_JOB.get("state")
    if state is None:
        return None
    try:
        while True:
            if state["phase"] == "sample":
                remaining = _FRAMES_PER_TICK
                while remaining > 0:
                    if _bake_to_frames_step(state):
                        remaining -= 1
                        continue
                    state["phase"] = "write"
                    _scene, settings = _state_scene_and_settings(state)
                    if settings is not None:
                        settings.frames_bake_status = _ui_text(
                            bpy.context, "正在写入骨骼关键帧", "Writing bone keyframes"
                        )
                    _tag_view3d_redraw()
                    break
                return 0.001
            if _write_frames_step(state):
                return 0.001
            _finalize_frames_bake(state)
            return None
    except Exception as exc:
        print(f"RBS bake to frames failed: {exc}")
        try:
            _revert_partial_frames(state)
        except Exception:
            pass
        _scene, settings = _state_scene_and_settings(state)
        if settings is not None:
            settings.frames_bake_running = False
            settings.frames_bake_progress = 0.0
            settings.frames_bake_status = _ui_text(
                bpy.context, f"烘焙中断：{exc}", f"Bake failed: {exc}"
            )
        _FRAMES_JOB.clear()
        _tag_view3d_redraw()
        return None
