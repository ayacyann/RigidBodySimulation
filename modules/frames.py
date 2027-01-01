"""Bake the rigid-body simulation onto bone keyframes ("bake to frames").

Keyframe handling in Blender 5.2
* Preserves existing keyframes outside ``[start, end]`` instead of wiping entire F-curves.
* Optional non-destructive baking onto a duplicated Action (``frames_bake_new_action``).
* Supports ``QUATERNION``, Euler orders, and ``AXIS_ANGLE`` with quaternion sign continuity
  and Euler compatibility to prevent 360-degree flips on export/interpolation.
* Escapes bone identifiers via ``bpy.utils.escape_identifier`` and matches exact data paths
  so ``scale`` curves and custom properties are never removed.
* Reads only channelbags bound to the animated object's Action slot.
* Uses ``foreach_get`` / ``foreach_set`` for linear-time bulk keyframe writes and batches
  scene metadata writes once at completion.
* Stores only object/scene *names* (never live ``bpy.types.ID`` references) across timer
  ticks, wraps timer callbacks in ``try/except`` with automatic rollback, cancels cleanly
  on ``load_pre`` and add-on ``unregister``, and falls back to synchronous execution in
  background/headless mode.
* Mutes ``RBS_SIMULATION*`` constraints including targetless ``RBS_SIMULATION_LIMIT_ROTATION``.
"""
from array import array
from bisect import bisect_left, bisect_right
from typing import NamedTuple

from .core import *
from . import segments

# Sampling steps per timer tick.
_FRAMES_PER_TICK = 1
# Share of the progress bar given to sampling; writing takes the rest.
_SAMPLE_PROGRESS_SHARE = 0.7
# Above this many bone-frames the key data itself becomes the cost.
_LARGE_BAKE_PAIRS = 200000
_SCENE_MUTED_KEY = segments.MUTED
_SCENE_BONES_KEY = segments.BONES
_SCENE_PREV_ACTIONS_KEY = "rbs_frames_prev_actions"
_SOURCE_ACTIONS = "_rbs_source_actions"
_WRITTEN_ACTIONS = segments.WRITTEN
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


def _frames_curve_collections(id_data):
    """Read only this object's Blender 5.2 Action slot, including every keyframe strip."""
    animation_data = getattr(id_data, "animation_data", None)
    if not animation_data or not animation_data.action or not animation_data.action_slot:
        return []
    slot = animation_data.action_slot
    pairs = []
    for layer in animation_data.action.layers:
        for strip in layer.strips:
            bag = strip.channelbag(slot)
            if bag is not None:
                curves = bag.fcurves
                pairs.extend((curves, curve) for curve in curves)
    return pairs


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
    """Remove only the interval, keeping all surviving key attributes and handles."""
    points = fcurve.keyframe_points
    co = [0.0] * (len(points) * 2)
    if not co:
        return True
    points.foreach_get("co", co)
    frames = co[0::2]
    first = bisect_left(frames, start - _FRAME_EPS)
    stop = bisect_right(frames, end + _FRAME_EPS)
    if first == 0 and stop == len(points):
        return True
    # Recreating the remaining points or calling update() would replace
    # user handles and change a later shot even when its values are equal.
    for index in range(stop - 1, first - 1, -1):
        points.remove(points[index], fast=True)
    return False


def _flush_baked_metadata(scene, baked_entries, muted_entries, prev_actions=None):
    """Persist accumulated bake metadata onto ``scene`` in a single JSON IDProperty write."""
    if baked_entries:
        existing = _read_scene_json_list(scene, _SCENE_BONES_KEY)
        by_key = {(str(item[0]), str(item[1]), segments.interval(item)): list(item)
                  for item in existing if isinstance(item, (list, tuple)) and len(item) >= 2}
        for entry in baked_entries:
            by_key[(str(entry[0]), str(entry[1]), segments.interval(entry))] = list(entry)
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


def _remember_written_actions(scene, state):
    """Identify the actual animation targeted by this bake, including multi-slot Actions."""
    settings = scene.rbs_settings
    if _WRITTEN_ACTIONS not in settings:
        settings[_WRITTEN_ACTIONS] = {}
    for name, _bones in state["targets"]:
        arm = bpy.data.objects.get(name)
        ad = arm.animation_data if arm is not None else None
        if ad is not None and ad.action is not None:
            settings[_WRITTEN_ACTIONS][name] = {
                "action": ad.action, "slot": getattr(ad, "action_slot_handle", 0), "gpu": state["gpu"],
            }


def _restore_prev_actions(scene, only_armatures=None):
    """Switch armatures back to their original actions when baked onto copies."""
    record = _read_scene_json_list(scene, _SCENE_PREV_ACTIONS_KEY)
    if not record:
        return 0
    restored = 0
    remaining = []
    sources = scene.rbs_settings.get(_SOURCE_ACTIONS, {})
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
            written = scene.rbs_settings.get(_WRITTEN_ACTIONS, {}).get(arm_name)
            if current is not None and (
                current == written.get("action") if written is not None else current.name == baked_action_name
            ):
                prev_act = sources.get(arm_name) or bpy.data.actions.get(prev_action_name)
                arm.animation_data.action = prev_act
                if prev_act and len(entry) > 3 and entry[3]:
                    slot = next((s for s in prev_act.slots if s.identifier == entry[3]), None)
                    if slot is not None:
                        arm.animation_data.action_slot = slot
                if arm_name in sources:
                    del sources[arm_name]
                restored += 1
                if written is not None:
                    del scene.rbs_settings[_WRITTEN_ACTIONS][arm_name]
                if current.users == 0:
                    try:
                        bpy.data.actions.remove(current)
                    except (RuntimeError, ReferenceError):
                        pass
    _write_scene_json_list(scene, _SCENE_PREV_ACTIONS_KEY, remaining)
    return restored


def _key_data(points):
    """Copy key data including handle positions, interpolation and selection."""
    fields = {}
    if points:
        for prop in points[0].bl_rna.properties:
            if prop.is_readonly or prop.identifier == "co_ui":
                continue
            # Long sequences can contain millions of points by the last shot.
            # Keep rollback data in packed arrays rather than per-key Python objects.
            typecode = {"FLOAT": "f", "BOOLEAN": "b", "ENUM": "i"}.get(prop.type)
            if typecode is not None:
                values = array(typecode, [0]) * (len(points) * max(1, getattr(prop, "array_length", 0)))
                points.foreach_get(prop.identifier, values)
                fields[prop.identifier] = values
    return fields


def _isolate_source_keys(curve, windows, end):
    """Strip earlier results on a temporary curve, in one pass even for many long shots."""
    points = curve.keyframe_points
    if not points:
        return False
    co = array("f", [0]) * (len(points) * 2)
    points.foreach_get("co", co)
    frames = co[::2]
    spans = []
    cursor = 0
    for start, stop in sorted(windows):
        lo = bisect_left(frames, start - _FRAME_EPS, cursor)
        if lo > cursor:
            spans.append((cursor, lo))
        cursor = bisect_right(frames, stop + _FRAME_EPS, lo)
    if cursor < len(points):
        spans.append((cursor, len(points)))
    if not spans or frames[spans[0][0]] > end:
        return False
    count = sum(b - a for a, b in spans)
    if count != len(points):
        fields = _key_data(points)
        _clear_fcurve_points(points)
        points.add(count)
        for prop in sorted(fields, key=lambda k: k in {"handle_left", "handle_right"}):
            old = fields[prop]
            width = len(old) // len(frames)
            values = array(old.typecode)
            for a, b in spans:
                values.extend(old[a * width:b * width])
            points.foreach_set(prop, values)
    return True


def _snapshot_write_curves(armature, state):
    """Keep original points in memory only until an in-place write succeeds or stops."""
    paths = set()
    for arm_name, bone_name in state["entries"]:
        if arm_name != armature.name:
            continue
        bone = armature.pose.bones.get(bone_name)
        if bone is None:
            continue
        paths.add(_bone_data_path(bone_name, _bone_key_channel(bone)))
        if not state["rotation_only"] and (not state["gpu"] or state["gpu_samples"][bone_name].shape[1] == 7):
            paths.add(_bone_data_path(bone_name, "location"))
    snapshot = {}
    for _collection, curve in _frames_curve_collections(armature):
        if curve.data_path not in paths:
            continue
        points = curve.keyframe_points
        snapshot[(curve.data_path, curve.array_index)] = _key_data(points)
    return snapshot


def _restore_outside_key_attributes(state):
    """The seed insert and bulk write can recompute handles even outside the bake."""
    for arm_name, snapshot in state["saved_curves"].items():
        arm = bpy.data.objects.get(arm_name)
        if not snapshot or arm is None:
            continue
        for _collection, curve in _frames_curve_collections(arm):
            fields = snapshot.get((curve.data_path, curve.array_index))
            if not fields:
                continue
            frames = fields["co"][::2]
            left = bisect_left(frames, state["start"] - _FRAME_EPS)
            right = len(frames) - bisect_right(frames, state["end"] + _FRAME_EPS)
            if not (left or right):
                continue
            # _merge_keyframe_interval preserves the leading/trailing key order.
            # Set handles last, after any changes to interpolation and handle types.
            points = curve.keyframe_points
            for prop in sorted(fields, key=lambda key: key in {"handle_left", "handle_right"}):
                if prop == "co":
                    continue
                old = fields[prop]
                width = len(old) // len(frames)
                values = array(old.typecode, [0]) * (len(points) * width)
                points.foreach_get(prop, values)
                if left:
                    values[:left * width] = old[:left * width]
                if right:
                    values[-right * width:] = old[-right * width:]
                points.foreach_set(prop, values)


def _clear_baked_bones(scene, only=None, saved_curves=None, fallback_range=None, *, window=None, transient=None):
    """Remove baked bone fcurve intervals/channels recorded on ``scene``; return count."""
    record = transient if transient is not None else _read_scene_json_list(scene, _SCENE_BONES_KEY)
    if not record:
        return 0
    by_armature = {}
    remaining = []
    for entry in record:
        if not isinstance(entry, (list, tuple)) or len(entry) < 2:
            continue
        arm_name = str(entry[0])
        bone_name = str(entry[1])
        if ((only is not None and (arm_name, bone_name) not in only)
                or (window is not None and segments.interval(entry) not in {None, window})):
            remaining.append(list(entry))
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
            interval = (int(entry[2]), int(entry[3])) if has_range else fallback_range
            rot_channel = str(entry[4]) if has_range and entry[4] else None
            rot_only = bool(entry[5]) if has_range else False
            # Removing curves does not reset unkeyed components in Blender.
            if len(entry) >= 7 and rot_channel in {"rotation_euler", "rotation_axis_angle", "rotation_quaternion"}:
                pb = armature.pose.bones.get(bone_name)
                if pb is not None:
                    rotation, location = entry[6]
                    setattr(pb, rot_channel, rotation)
                    if location is not None:
                        pb.location = location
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
            if saved_curves:
                fields = saved_curves.get(arm_name, {}).get((fcurve.data_path, fcurve.array_index))
                if fields is not None:
                    points = fcurve.keyframe_points
                    _clear_fcurve_points(points)
                    if fields:
                        points.add(len(fields["co"]) // 2)
                        for prop in sorted(fields, key=lambda name: name in {"handle_left", "handle_right"}):
                            points.foreach_set(prop, fields[prop])
                    cleared += 1
                    continue
            interval = path_ranges[fcurve.data_path]
            try:
                if interval is None or _strip_fcurve_interval(fcurve, interval[0], interval[1]):
                    collection.remove(fcurve)
                cleared += 1
            except (RuntimeError, TypeError, ReferenceError):
                pass
    if transient is None:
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


def _frames_bone_targets(context, scope="ACTIVE_ARMATURE"):
    """Use the same chain ownership for baking, deletion and manual reset."""
    from .chain import _chain_pose_targets

    arm = getattr(context, "object", None)
    if arm is None or arm.type != "ARMATURE":
        return []
    bodies, anchors, _ = _chain_pose_targets(context.scene, arm)
    if scope in {"ALL_CHAINS", "SELECTED_CHAINS"}:
        proxies = bodies + anchors
        if scope == "SELECTED_CHAINS":
            selected = set(_selected_bone_names(context, arm))
            ids = {obj["rbs_chain_id"] for obj in proxies
                   if obj["rbs_bone"] in selected and obj.get("rbs_chain_id")}
            proxies = [obj for obj in proxies if obj.get("rbs_chain_id") in ids]
        names = {obj["rbs_bone"] for obj in proxies}
    else:
        names = {obj["rbs_bone"] for obj in bodies}
        names.update(bone.name for bone in arm.pose.bones if _proxy_driven_constraints(bone))
    return [(arm.name, sorted(names))] if names else []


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
    series=None,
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

    if series is None:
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
    # Seed the action, slot and F-curves through the supported API.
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


def _write_gpu_bone_frames(armature, bone, rows, frames, start, end, rotation_only):
    channel = _bone_key_channel(bone)
    rotation = []
    previous_quat = previous_euler = None
    for row in rows:
        quat = Quaternion(tuple(float(value) for value in row[:4]))
        if previous_quat is not None and previous_quat.dot(quat) < 0:
            quat.negate()
        previous_quat = quat
        if channel == "rotation_quaternion":
            value = tuple(quat)
        elif channel == "rotation_axis_angle":
            axis, angle = quat.to_axis_angle()
            value = (angle, *axis)
        else:
            euler = (quat.to_euler(bone.rotation_mode, previous_euler)
                     if previous_euler is not None else quat.to_euler(bone.rotation_mode))
            previous_euler = euler
            value = tuple(euler)
        rotation.append(value)
    series = {(channel, i): values for i, values in enumerate(zip(*rotation))}
    props = [channel]
    if not rotation_only:
        props.append("location")
        series.update({("location", i): rows[:, i + 4].tolist() for i in range(3)})
    for prop in props:
        if not bone.keyframe_insert(prop, frame=frames[0]):
            raise RuntimeError(f"无法创建关键帧通道：{bone.name}.{prop}")
    written = _write_bone_frames_bulk(
        armature, bone.name, None, frames, start, end, channel, bone.rotation_mode,
        rotation_only=rotation_only, series=series,
    )
    if not written:
        raise RuntimeError(f"无法写入 GPU 缓存中的骨骼关键帧：{bone.name}")
    return written, channel


def _duplicate_action_for_bake(scene, armature):
    """Duplicate ``armature``'s active action so original keyframes stay untouched."""
    ad = armature.animation_data_create()
    prev_action = ad.action
    prev_name = prev_action.name if prev_action is not None else ""
    prev_slot_id = None
    if prev_action is not None:
        prev_slot = getattr(ad, "action_slot", None)
        prev_slot_id = getattr(prev_slot, "identifier", None) if prev_slot is not None else None
        new_action = prev_action.copy()
        new_action.name = f"{prev_action.name}_RBS_Baked"
        # A name alone cannot keep a zero-user Action alive across save/load.
        if _SOURCE_ACTIONS not in scene.rbs_settings:
            scene.rbs_settings[_SOURCE_ACTIONS] = {}
        scene.rbs_settings[_SOURCE_ACTIONS][armature.name] = prev_action
        ad.action = new_action
        if prev_slot_id:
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
    return [armature.name, prev_name, new_action.name, prev_slot_id]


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
    if index == 0 and not state["gpu"]:
        segments.sync_bullet_preview(scene, suspend=True)
    arm_name, bone_name = entries[index]
    armature = bpy.data.objects.get(arm_name)
    if armature is None or armature.type != "ARMATURE":
        raise RuntimeError(f"缓存的目标骨架已缺失：{arm_name}")
    bone = armature.pose.bones.get(bone_name)
    if bone is None:
        raise RuntimeError(f"缓存中的骨骼已缺失：{bone_name}")
    if arm_name not in state["duplicated_armatures"] and arm_name not in state["saved_curves"]:
        if state["new_action"] or getattr(armature.animation_data, "action", None) is None:
            state["prev_actions"].append(_duplicate_action_for_bake(scene, armature))
            state["duplicated_armatures"].add(arm_name)
        state["saved_curves"][arm_name] = _snapshot_write_curves(armature, state)

    rotation_only = state["rotation_only"] or (state["gpu"] and state["gpu_samples"][bone_name].shape[1] == 4)
    channel = _bone_key_channel(bone)
    original = (tuple(getattr(bone, channel)), None if rotation_only else tuple(bone.location))
    # Include the current bone in rollback even if writing fails halfway through it.
    state["baked_records"].append(
        [arm_name, bone_name, state["start"], state["end"], channel, rotation_only, original]
    )
    if state["gpu"]:
        rows = state["gpu_samples"][bone_name][state["gpu_offsets"]]
        written, _ = _write_gpu_bone_frames(
            armature, bone, rows, state["sample_frames"], state["start"], state["end"], rotation_only,
        )
    else:
        matrices = state["data"].get((arm_name, bone_name)) or []
        written, _ = _write_bone_frames(
            armature, bone_name, matrices, state["sample_frames"][:len(matrices)],
            state["start"], state["end"], rotation_only=rotation_only,
        )
    if not written:
        raise RuntimeError(f"未写入骨骼关键帧：{bone_name}")
    for constraint in _proxy_driven_constraints(bone):
        if not constraint.mute:
            constraint.mute = True
            state["muted_records"].append([arm_name, bone_name, constraint.name])
            state["muted"] += 1
    state["written"] += written
    state["write_index"] = index + 1
    sample_share = 0.0 if state.get("gpu") else _SAMPLE_PROGRESS_SHARE
    settings.frames_bake_progress = sample_share + (
        (1.0 - sample_share) * state["write_index"] / max(len(entries), 1)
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
    # A cancelled second shot must never flush over a completed shot's
    # records, mute list or original Action reference.
    reverted = _clear_baked_bones(
        scene, saved_curves=state["saved_curves"], transient=state["baked_records"],
    )
    for name, bone_name, constraint_name in state["muted_records"]:
        arm = bpy.data.objects.get(name)
        bone = arm.pose.bones.get(bone_name) if arm else None
        con = bone.constraints.get(constraint_name) if bone else None
        if con is not None:
            con.mute = False
    if state.get("duplicated_armatures"):
        _flush_baked_metadata(scene, (), (), state.get("prev_actions", ()))
        _restore_prev_actions(scene, only_armatures=state["duplicated_armatures"])
    original_frame = state.get("original_frame")
    if original_frame is not None:
        try:
            _restore_bake_time(scene, int(original_frame), state.get("original_subframe", 0.0))
        except (RuntimeError, TypeError):
            pass
    return reverted


def _resume_gpu_bake(state):
    if state and state.pop("gpu_suspended", False):
        from . import gpu_cache

        scene, _settings = _state_scene_and_settings(state)
        if scene is not None:
            settings = getattr(scene, "rbs_settings", None)
            if settings is not None:
                settings.frames_bake_running = False
            gpu_cache.resume(scene)


def _finalize_frames_bake(state):
    """Commit batched metadata, restore frame, push Undo step, and clear job state."""
    scene, settings = _state_scene_and_settings(state)
    if scene is not None:
        _restore_outside_key_attributes(state)
        segments.record_empty_tails(scene, state)
        _remember_written_actions(scene, state)
        _flush_baked_metadata(
            scene,
            state["baked_records"],
            state["muted_records"],
            state["prev_actions"],
        )
        if settings is not None:
            settings.frames_bake_running = False
        try:
            _restore_bake_time(scene, int(state["original_frame"]), state.get("original_subframe", 0.0))
        except (RuntimeError, TypeError):
            pass
    if settings is not None:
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
    _resume_gpu_bake(state)
    _FRAMES_JOB.clear()
    _tag_view3d_redraw()
    if not bpy.app.background:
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
    try:
        reverted = _revert_partial_frames(state) if (revert and state) else 0
    finally:
        _resume_gpu_bake(state)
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
        if not state.get("gpu"):
            while _bake_to_frames_step(state):
                pass
        state["phase"] = "write"
        while _write_frames_step(state):
            pass
        _finalize_frames_bake(state)
    except Exception as exc:
        try:
            _revert_partial_frames(state)
        finally:
            _resume_gpu_bake(state)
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
    return any((arm_name, bone_name) in muted_record
               and not segments.missing_action(scene, scene.objects.get(arm_name))
               for arm_name, bone_name in entries)


class AYARBS_OT_bake_to_frames(bpy.types.Operator):
    """Turn the simulated chain into ordinary bone keyframes."""

    bl_idname = "rbs.bake_to_frames"
    bl_label = "写入关键帧"
    bl_description = (
        "只替换当前帧段内目标骨骼的写入通道，保留其他段和普通骨骼。"
        "首段可复制到新动作，后续各段沿用同一动作与槽位。预热不写键"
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
        from .bake import bake_cache_info
        info = bake_cache_info(context)
        if info is None:
            self.report({"WARNING"}, _ui_text(context, "请先烘焙缓存，预览后再写入关键帧", "Bake and preview the cache before writing keys"))
            return {"CANCELLED"}
        start, end = info["frame_start"], info["frame_end"]
        if (start, end) != (settings.bake_frame_start, settings.bake_frame_end):
            self.report({"WARNING"}, "缓存范围与当前烘焙范围不匹配")
            return {"CANCELLED"}
        if not info["playing"]:
            self.report({"WARNING"}, _ui_text(context, "缓存回放未启用或已写入关键帧", "Cache playback paused or keyframes already written"))
            return {"CANCELLED"}
        # Existing bakes keep their original writer even after a device switch.
        gpu = info["is_gpu"]
        arm = context.object
        if not info["on_target"] or arm is None or arm.type != "ARMATURE":
            self.report({"WARNING"}, "请切回缓存对应的骨架")
            return {"CANCELLED"}
        if segments.missing_action(scene, arm):
            segments.detach_missing_actions(scene)
        err = segments.append_error(scene, arm, (start, end))
        if err:
            self.report({"WARNING"}, err)
            return {"CANCELLED"}
        appending = bool(segments.written_ranges(scene, arm))
        new_action = bool(settings.frames_bake_new_action) and not appending
        if not new_action and not _can_edit_chain_action(self, context, arm):
            return {"CANCELLED"}
        scope = settings.frames_bake_scope
        if gpu:
            from . import gpu_cache

            if not info["on_target"]:
                self.report({"WARNING"}, "当前骨架没有可写入的 GPU 缓存")
                return {"CANCELLED"}
            armature = info["armature"]
            try:
                bake = gpu_cache.get_bake(scene, armature)
            except (TypeError, ValueError) as exc:
                self.report({"WARNING"}, str(exc))
                return {"CANCELLED"}
            missing = [name for name in bake.samples if name not in armature.pose.bones]
            if missing:
                self.report({"WARNING"}, f"GPU 缓存中的骨骼已缺失：{', '.join(missing)}")
                return {"CANCELLED"}
            # The scope is chosen at write time. An XPBD bake only contains the
            # simulated rig, even if the scene contains additional armatures.
            names = set(bake.samples)
            if scope in {"SELECTED_CHAINS", "ALL_CHAINS"}:
                selected = dict(_frames_bone_targets(context, scope))
                names.intersection_update(selected.get(armature.name, ()))
            targets = [(armature.name, sorted(names))]
        else:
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

        if not appending and _has_already_muted_targets(scene, entries):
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
            "original_subframe": scene.frame_subframe,
            "phase": "write" if gpu else "sample",
            "gpu": gpu,
            "write_index": 0,
            "written": 0,
            "muted": 0,
            "rotation_only": rotation_only,
            "new_action": new_action,
            "duplicated_armatures": set(),
            "saved_curves": {},
            "baked_records": [],
            "muted_records": [],
            "prev_actions": [],
            "source": info["backend"],
        }
        _FRAMES_JOB.clear()
        if gpu:
            state["gpu_offsets"] = [frame - start for frame in sample_frames]
            state["gpu_samples"] = bake.samples
            state["gpu_suspended"] = True
            # Suspending cache playback also evaluates the parked frame. Keep
            # the shot-preview handlers out of this transition until commit.
            settings.frames_bake_running = True
            try:
                gpu_cache.suspend(scene)
            except Exception as exc:
                _resume_gpu_bake(state)
                self.report({"ERROR"}, f"无法暂停 GPU 缓存回放：{exc}")
                return {"CANCELLED"}
        _FRAMES_JOB["state"] = state
        settings.frames_bake_running = True
        settings.frames_bake_progress = 0.0
        settings.frames_bake_status = "正在写入骨骼关键帧" if gpu else f"准备采样第 {start}-{end} 帧"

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
            _resume_gpu_bake(state)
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
    """Explicit shortcut, kept separate from the cache-only operator."""

    bl_idname = "rbs.bake_cache_and_frames"
    bl_label = "一键：缓存并转关键帧"
    bl_description = "复用已烘焙的缓存，或按所选后端烘焙后写入关键帧。只需预览请使用「烘焙缓存」"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        scene = context.scene
        settings = getattr(scene, "rbs_settings", None)
        return bool(settings and not settings.frames_bake_running and not _rigid_body_cache_is_baking(scene))

    def invoke(self, context, event):
        from .bake import has_bake
        if has_bake(context.scene):
            from .bake import bake_cache_info
            info = bake_cache_info(context)
            if (info["frame_start"], info["frame_end"]) == segments.requested(context.scene.rbs_settings):
                return self.execute(context)
        return context.window_manager.invoke_confirm(
            self, event,
            title=_ui_text(context, "缓存并转关键帧", "Bake Cache & Keys"),
            message=_ui_text(
                context,
                f"将替换第 {context.scene.rbs_settings.bake_frame_start}–{context.scene.rbs_settings.bake_frame_end} 帧内的目标通道，预热不写键。",
                "Replace target keys in this segment only. Preroll is not written.",
            ),
            confirm_text=_ui_text(context, "烘焙并写入", "Bake & Write"),
        )

    def execute(self, context):
        from .bake import bake_cache_info
        scene = context.scene
        info = bake_cache_info(context)
        if not info or (info["frame_start"], info["frame_end"]) != segments.requested(scene.rbs_settings):
            if "FINISHED" not in bpy.ops.rbs.bake_cache() or not bake_cache_info(context):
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


def _window_records(scene, arm, window):
    if segments.missing_action(scene, arm):
        return {}
    return {
        str(row[1]): row for row in _read_scene_json_list(scene, _SCENE_BONES_KEY)
        if isinstance(row, (list, tuple)) and len(row) >= 2 and row[0] == arm.name
        and segments.interval(row) in {None, window}
    }


def _finish_segment_deletion(scene, arm, targets):
    """Release a bone only after its last interval, and an Action after its last bone."""
    remaining = {
        (row[0], row[1]) for row in _read_scene_json_list(scene, _SCENE_BONES_KEY)
        if isinstance(row, (list, tuple)) and len(row) >= 2 and row[0] == arm.name
    }
    free = targets - remaining
    restored = _restore_muted_constraints(scene, only=free) if free else 0
    actions = 0
    if not remaining:
        actions = _restore_prev_actions(scene, only_armatures={arm.name})
        written = scene.rbs_settings.get(_WRITTEN_ACTIONS, {})
        if arm.name in written:
            del written[arm.name]
    return free, restored, actions


class AYARBS_OT_delete_frames_bake(bpy.types.Operator):
    """Remove only the current armature's exact output window and keep the cache."""

    bl_idname = "rbs.delete_frames_bake"
    bl_label = "删除本段关键帧"
    bl_description = "仅删除当前骨架、当前整段的插件写入记录，保留其他段和缓存。删除最后一段后再切回原动作"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.scene is not None

    def execute(self, context):
        from . import gpu_cache
        scene, arm = context.scene, context.object
        settings = scene.rbs_settings
        if (_FRAMES_JOB or settings.frames_bake_running or _rigid_body_cache_is_baking(scene)
                or not arm or arm.type != "ARMATURE" or arm.mode == "EDIT"):
            return {"CANCELLED"}
        window = segments.requested(settings)
        rows = _window_records(scene, arm, window)
        if not rows:
            self.report({"WARNING"}, "请先选中要删除的已写入整段，其他段会保留")
            return {"CANCELLED"}
        if not segments.binding_matches(scene, arm):
            self.report({"WARNING"}, f"请将 {arm.name} 切回写入时的动作和槽位")
            return {"CANCELLED"}
        if not arm.is_editable or not _can_edit_chain_action(self, context, arm):
            return {"CANCELLED"}
        targets = {(arm.name, name) for name in rows}
        from . import gpu_solver
        session = gpu_solver._ACTIVE_SESSION
        if (session is not None and session._scene_uid == scene.session_uid
                and session._armature_uid == arm.session_uid):
            gpu_solver.stop_gpu_preview(restore_backend_prop=False)
        written = settings.get(_WRITTEN_ACTIONS, {}).get(arm.name, {})
        gpu = gpu_cache.has_bake(scene) or bool(written.get("gpu"))
        cleared = _clear_baked_bones(scene, only=targets, window=window, fallback_range=window)
        _free, restored, _actions = _finish_segment_deletion(scene, arm, targets)
        settings.frames_bake_progress = 0.0
        settings.frames_bake_status = ""
        if gpu:
            _restore_bake_time(scene, scene.frame_current, scene.frame_subframe)
            gpu_cache.resume(scene)
        segments.sync_bullet_preview(scene)
        if settings.solver_backend == "XPBD_GPU" and not gpu_cache.has_bake(scene):
            from .gpu_solver import on_solver_backend_updated
            on_solver_backend_updated(settings, context)
        msg = f"已删除第 {window[0]}–{window[1]} 帧的 {cleared} 条烘焙通道"
        if restored:
            msg += f"，恢复 {restored} 个约束"
        if segments.written_ranges(scene, arm):
            msg += "，其余段的关键帧已保留"
        self.report({"INFO"}, msg)
        return {"FINISHED"}


def _dense_zero_location_run(curve, start, end):
    """Recognize a complete run of near-zero, linearly sampled position keys."""
    points = curve.keyframe_points
    count = end - start + 1
    if (count < 3 or len(points) < count or curve.lock or curve.modifiers
            or (curve.group and curve.group.lock)):
        return None
    co = [0.0] * (2 * len(points))
    points.foreach_get("co", co)
    first = next((i for i in range(len(points)) if co[2 * i] >= start - _FRAME_EPS), len(points))
    stop = first + count
    if stop > len(points) or (stop < len(points) and co[2 * stop] <= end + _FRAME_EPS):
        return None
    for i in range(first, stop):
        if not (abs(co[2 * i] - (start + i - first)) <= _FRAME_EPS and abs(co[2 * i + 1]) <= 1e-5):
            return None
    # An edit at a shot boundary can change only the outgoing interpolation.
    if points[stop - 1].interpolation not in {"LINEAR", "CONSTANT"}:
        return None
    if any(points[i].interpolation != "LINEAR" for i in range(first, stop - 1)):
        return None
    return first, stop


def _chain_location_runs(scene, arm, start, end):
    """Find legacy XYZ samples. Never infer ownership of arbitrary manual keys."""
    from .chain import _chain_pose_targets

    bodies, anchors, _helpers = _chain_pose_targets(scene, arm)
    ranges = {obj["rbs_bone"]: (start, end) for obj in bodies + anchors}
    return _location_runs_by_range(arm, ranges)


def _location_runs_by_range(arm, ranges):
    """A recorded bake has priority over subsequent changes to the panel range."""
    paths = {_bone_data_path(name, "location"): name for name in ranges}
    by_bone = {}
    for collection, curve in _frames_curve_collections(arm):
        name = paths.get(curve.data_path)
        if name is not None:
            by_bone.setdefault(name, []).append((collection, curve))
    runs = {}
    for name, entries in by_bone.items():
        if len(entries) != 3 or {curve.array_index for _, curve in entries} != {0, 1, 2}:
            continue
        group = []
        for collection, curve in entries:
            indices = _dense_zero_location_run(curve, *ranges[name])
            if indices is not None:
                group.append((collection, curve, *indices))
        if len(group) == 3:
            runs[name] = group
    return runs


def _remove_chain_key_runs(runs):
    """Remove only reviewed samples. Leave all surviving keys and handles intact."""
    removed = 0
    for group in runs.values():
        for collection, curve, first, stop in group:
            points = curve.keyframe_points
            if first == 0 and stop == len(points) and not curve.modifiers:
                collection.remove(curve)
            else:
                for i in range(stop - 1, first - 1, -1):
                    points.remove(points[i], fast=True)
            removed += stop - first
    return removed


def _can_edit_chain_action(operator, context, arm):
    """Check ownership before removing any keys, cache or mute state."""
    ad = arm.animation_data
    action = getattr(ad, "action", None)
    if action is None:
        return True
    slot = getattr(ad, "action_slot", None)
    if not action.is_editable or (getattr(action, "slots", None) and slot is None):
        operator.report({"WARNING"}, _ui_text(context, "当前动作或槽位不可编辑", "The active action or slot is not editable"))
        return False
    if slot is not None and hasattr(slot, "users"):
        shared = any(owner != arm for owner in slot.users())
    else:
        shared = action.users - int(action.use_fake_user) > 1
    if shared:
        operator.report({"WARNING"}, _ui_text(context, "当前动作槽位被其他对象共用，请先复制动作", "Duplicate this shared action before cleanup"))
        return False
    return True


class AYARBS_OT_cleanup_chain_location_keys(bpy.types.Operator):
    """Review old position samples when the original bake metadata is gone."""
    bl_idname = "rbs.cleanup_chain_location_keys"
    bl_label = "清理刚体链残留位置键"
    bl_description = (
        "检查当前骨架所有刚体链在烘焙范围内逐帧采样且接近零的 XYZ 位置键，含静音曲线。"
        "确认后仅清理这些位置键，保留旋转、缩放、区间外和链外关键帧"
    )
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        arm = context.object
        return (arm is not None and arm.type == "ARMATURE" and arm.mode != "EDIT"
                and getattr(arm.animation_data, "action", None) is not None)

    def _review(self, context):
        scene, arm = context.scene, context.object
        settings = scene.rbs_settings
        if (_FRAMES_JOB or settings.frames_bake_running or _rigid_body_cache_is_baking(scene)
                or _armature_stats_cached(arm, scene)[-1]):
            self.report({"WARNING"}, _ui_text(context, "请先完成烘焙并删除已记录的关键帧", "Finish baking and delete recorded keys first"))
            return None
        ad = arm.animation_data
        action = ad.action
        if not _can_edit_chain_action(self, context, arm):
            return None
        start, end = settings.bake_frame_start, settings.bake_frame_end
        runs = _chain_location_runs(scene, arm, start, end)
        if not runs:
            self.report({"INFO"}, _ui_text(context, "当前范围没有连续逐帧、接近零的刚体链 XYZ 位置键", "No dense, near-zero XYZ samples found in this range"))
            return None
        signature = (scene.session_uid, arm.session_uid, action.session_uid,
                     getattr(ad, "action_slot_handle", 0), start, end, tuple(sorted(runs)))
        return signature, runs

    def invoke(self, context, event):
        review = self._review(context)
        if not review:
            return {"CANCELLED"}
        self._confirmed_target = review[0]
        return context.window_manager.invoke_props_dialog(
            self, width=460, confirm_text=_ui_text(context, "清理位置键", "Remove Position Keys"),
        )

    def draw(self, context):
        _scene, _arm, _action, _slot, start, end, names = self._confirmed_target
        arm = context.object
        count = len(names) * 3 * (end - start + 1)
        layout = self.layout
        layout.label(text=f"{arm.name}  ·  {arm.animation_data.action.name}", icon="ACTION")
        layout.label(text=_ui_text(
            context, f"第 {start}–{end} 帧，{len(names)} 根链骨骼，{count:,} 个位置键",
            f"Frames {start}–{end} on {len(names)} chain bones, {count:,} position keys",
        ))
        layout.label(text=_ui_text(context, "将删除逐帧接近零的 XYZ 位置键，包含静音曲线。", "Remove dense near-zero XYZ keys, including muted curves."), icon="ERROR")
        layout.label(text=_ui_text(context, "没有烘焙记录，手工制作的同类位置键也可能被清理。", "Without bake records, matching hand-authored keys can also be removed."))
        layout.label(text=_ui_text(context, "保留旋转、缩放、区间外及链外关键帧。", "Keep rotation, scale, other bones and keys outside the range."))

    def execute(self, context):
        # No destructive fallback on a direct call, repeat or changed target.
        target = getattr(self, "_confirmed_target", None)
        review = self._review(context) if target else None
        if not review or review[0] != target:
            self.report({"WARNING"}, _ui_text(context, "请重新检查并确认清理范围", "Review the cleanup range first"))
            return {"CANCELLED"}
        count = _remove_chain_key_runs(review[1])
        context.object.animation_data.action.update_tag()
        _tag_view3d_redraw()
        self.report({"INFO"}, _ui_text(context, f"已清理 {len(review[1])} 根刚体链骨骼的 {count:,} 个位置键", f"Removed {count:,} position keys from {len(review[1])} chain bones"))
        return {"FINISHED"}


def _restore_chain_drivers(arm, drivers):
    """Recover stale per-constraint mutes and the matching part of the manual mute list."""
    restored = 0
    for _name, constraint in drivers:
        if constraint.mute:
            constraint.mute = False
            restored += 1
    saved = [list(row) for row in arm.get("rbs_physics_muted_list", ())]
    owned = {(name, constraint.name) for name, constraint in drivers}
    kept = [row for row in saved if tuple(row[:2]) not in owned]
    if kept != saved or (arm.get("rbs_physics_muted") and not saved):
        if kept:
            arm["rbs_physics_muted_list"] = kept
        elif "rbs_physics_muted_list" in arm:
            del arm["rbs_physics_muted_list"]
        arm["rbs_physics_muted"] = bool(kept)
    return restored


def _clean_chain_positions(arm, ranges, restored_action):
    """When baking to a copy, preserve the original Action even if it contains old samples."""
    runs = _location_runs_by_range(arm, ranges)
    if not runs:
        return 0
    ad = arm.animation_data
    if restored_action:
        original = ad.action
        slot_id = getattr(getattr(ad, "action_slot", None), "identifier", None)
        clean = original.copy()
        clean.name = f"{original.name}_RBS_Clean"
        ad.action = clean
        if slot_id is not None:
            ad.action_slot = next(slot for slot in clean.slots if slot.identifier == slot_id)
        if not original.users:
            original.use_fake_user = True
        runs = _location_runs_by_range(arm, ranges)
    count = _remove_chain_key_runs(runs)
    ad.action.update_tag()
    return count


class _ChainDeleteReview(NamedTuple):
    """Values safe to keep between drawing the confirmation and pressing Delete."""
    identity: tuple
    arm_name: str
    action_name: str
    interval: tuple
    scope: str
    chain_ids: tuple
    names: tuple
    recorded: tuple
    locations: int
    rotations: int
    locked: bool


def _segment_transform_runs(arm, names, interval):
    """Exact active-slot transform paths, including muted and non-current rotation modes."""
    paths = {_bone_data_path(name, prop): (name, prop) for name in names
             for prop in ("location", "rotation_quaternion", "rotation_euler", "rotation_axis_angle")}
    runs = {}
    positions = rotations = 0
    locked = False
    start, end = interval
    for collection, curve in _frames_curve_collections(arm):
        pair = paths.get(curve.data_path)
        points = curve.keyframe_points
        if not pair or not points:
            continue
        co = array("f", [0]) * (2 * len(points))
        points.foreach_get("co", co)
        times = co[::2]
        first, stop = bisect_left(times, start), bisect_right(times, end)
        if first >= stop:
            continue
        name, prop = pair
        runs.setdefault(name, []).append((collection, curve, first, stop))
        if prop == "location":
            positions += stop - first
        else:
            rotations += stop - first
        if curve.lock or (curve.group and curve.group.lock):
            locked = True
    return runs, positions, rotations, locked


def _review_segment_chains(operator, context):
    from .chain import _chain_pose_targets

    scene, arm = context.scene, context.object
    settings = scene.rbs_settings
    if _FRAMES_JOB or settings.frames_bake_running or _rigid_body_cache_is_baking(scene):
        operator.report({"WARNING"}, "正在烘焙，请先等待完成或停止")
        return None
    if not arm.is_editable or not segments.binding_matches(scene, arm):
        operator.report({"WARNING"}, "请使用可编辑的原骨架及写入时的动作和槽位")
        return None
    ad = arm.animation_data
    if not ad or not ad.action:
        operator.report({"INFO"}, "当前骨架没有活动动作")
        return None
    if ad.use_tweak_mode:
        operator.report({"WARNING"}, "请先退出非线性动画微调模式，再按动作帧段删除")
        return None
    if not _can_edit_chain_action(operator, context, arm):
        return None
    interval = segments.requested(settings)
    windows = segments.written_ranges(scene, arm)
    error = segments.append_error(scene, arm, interval) if interval not in windows else ""
    if error:
        operator.report({"WARNING"}, error)
        return None

    bodies, anchors, _ = _chain_pose_targets(scene, arm)
    proxies = bodies + anchors
    scope = settings.frames_delete_scope
    # Never fall back to an active, deselected bone or to the entire armature.
    if scope == "SELECTED_CHAINS":
        selected = set(_selected_bone_names_in_armature(arm))
        if arm.mode == "POSE":
            selected = {pb.name for pb in context.selected_pose_bones or () if pb.id_data == arm}
        ids = {o["rbs_chain_id"] for o in proxies if o.get("rbs_chain_id") and o["rbs_bone"] in selected}
    elif scope == "ALL_CHAINS":
        ids = {o["rbs_chain_id"] for o in proxies if o.get("rbs_chain_id")}
    else:
        return None
    if not ids:
        operator.report({"WARNING"}, _ui_text(context, "请先选中刚体链上的骨骼，或明确选择「全部链」",
                                               "Select a chain bone or choose All Chains"))
        return None
    names = {o["rbs_bone"] for o in proxies if o.get("rbs_chain_id") in ids}
    recorded = names.intersection(_window_records(scene, arm, interval))
    runs, locations, rotations, locked = _segment_transform_runs(arm, names, interval)
    if not runs and not recorded:
        operator.report({"INFO"}, _ui_text(context, "目标链在本段没有位置键、旋转键或写入记录",
                                           "No position keys, rotation keys or records for these chains in this segment"))
        return None
    identity = (scene.session_uid, arm.session_uid, ad.action.session_uid, getattr(ad, "action_slot_handle", 0))
    review = _ChainDeleteReview(identity, arm.name, ad.action.name, interval, scope,
                                tuple(sorted(ids)), tuple(sorted(names)), tuple(sorted(recorded)),
                                locations, rotations, locked)
    return review, runs, proxies


def _discard_chain_records(scene, arm, names, interval):
    """Keep other shots and bones live in the ledger, and stay on the edited Action."""
    rows = _read_scene_json_list(scene, _SCENE_BONES_KEY)
    remaining = [row for row in rows if not (
        isinstance(row, (list, tuple)) and len(row) >= 2 and row[0] == arm.name
        and row[1] in names and segments.interval(row) == interval
    )]
    if len(remaining) != len(rows):
        _write_scene_json_list(scene, _SCENE_BONES_KEY, remaining)

    # Switching back after the last segment would resurrect hand-keyed transforms
    # and lose unrelated edits made on the working copy. Keep the source available.
    previous = _read_scene_json_list(scene, _SCENE_PREV_ACTIONS_KEY)
    keep = [row for row in previous if not row or row[0] != arm.name]
    if len(keep) != len(previous):
        sources = scene.rbs_settings.get(_SOURCE_ACTIONS, {})
        source = sources.get(arm.name)
        if source is not None and source.is_editable:
            if source.users <= 1:
                source.use_fake_user = True
            del sources[arm.name]
        _write_scene_json_list(scene, _SCENE_PREV_ACTIONS_KEY, keep)


class AYARBS_OT_delete_segment_chain_frames(bpy.types.Operator):
    """Explicit cleanup of recorded and hand-keyed transforms on selected chains."""
    bl_idname = "rbs.delete_segment_chain_frames"
    bl_label = "删除本段刚体链关键帧"
    bl_description = (
        "按上方删除范围清理当前骨架刚体链根骨骼及子骨骼的位置和旋转键，含手工键和静音曲线。"
        "包含起止帧，不含预热帧。保留普通骨骼、缩放、自定义属性和段外键。确认后恢复对应物理驱动"
    )
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        arm = context.object
        return arm is not None and arm.type == "ARMATURE" and arm.mode != "EDIT"

    def invoke(self, context, event):
        result = _review_segment_chains(self, context)
        if result is None:
            return {"CANCELLED"}
        self._reviewed = result[0]
        return context.window_manager.invoke_props_dialog(
            self, width=465, confirm_text=_ui_text(context, "删除本段关键帧", "Delete Segment Keys"),
        )

    def draw(self, context):
        plan = self._reviewed
        layout = self.layout
        start, end = plan.interval
        chains, bones = len(plan.chain_ids), len(plan.names)
        label = (_ui_text(context, "仅选中链", "Selected Chains") if plan.scope == "SELECTED_CHAINS"
                 else _ui_text(context, "全部链", "All Chains"))
        layout.label(text=f"{plan.arm_name}  ·  {plan.action_name}", icon="ACTION")
        layout.label(text=_ui_text(context, f"{label}  ·  第 {start}–{end} 帧  ·  {chains} 条链，{bones} 根骨骼",
                                   f"{label}  ·  Frames {start}–{end}  ·  {chains} chains, {bones} bones"))
        layout.label(text=_ui_text(context, f"将删除 {plan.locations:,} 个位置键和 {plan.rotations:,} 个旋转键",
                                   f"Remove {plan.locations:,} position keys and {plan.rotations:,} rotation keys"),
                     icon="ERROR")
        layout.label(text=_ui_text(context, "包含手工键、烘焙键及静音曲线上的键。", "Includes hand-keyed, baked and muted channels."))
        if plan.locked:
            layout.label(text=_ui_text(context, "本次也会删除锁定曲线上的目标键。", "Includes matching keys on locked channels."), icon="LOCKED")
        layout.label(text=_ui_text(context, "保留普通骨骼、缩放、自定义属性及段外键。", "Other bones, scale, custom properties and outside keys stay intact."))
        if plan.recorded:
            layout.label(text=_ui_text(context, "恢复目标链驱动，释放本段对应的独占缓存。", "Resume chain drivers and release this segment’s exclusive cache."))

    def execute(self, context):
        result = _review_segment_chains(self, context)
        if result is None:
            return {"CANCELLED"}
        plan, runs, proxies = result
        if plan != getattr(self, "_reviewed", plan):
            self.report({"WARNING"}, "删除目标或键数已变化，请重新确认")
            return {"CANCELLED"}
        return _delete_chain_keys(self, context, proxies, set(plan.names), plan.interval, runs=runs, review=plan)


class AYARBS_OT_delete_rigid_chain_frames(bpy.types.Operator):
    """Return just this armature's baked chain bones to live simulation."""

    bl_idname = "rbs.delete_rigid_chain_frames"
    bl_label = "清除链烘焙键并恢复物理"
    bl_description = (
        "仅删除当前完整帧段的刚体链烘焙键及段内连续逐帧、接近零的 XYZ 位置键（含静音曲线），"
        "释放对应的独占缓存并恢复物理驱动。无烘焙记录时使用面板范围。"
        "同样特征的手工位置键也会清理。保留普通骨骼动作、缩放及范围外的关键帧"
    )
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        arm = context.object
        return arm is not None and arm.type == "ARMATURE" and arm.mode != "EDIT"

    def execute(self, context):
        from .chain import _chain_pose_targets

        scene, arm = context.scene, context.object
        settings = scene.rbs_settings
        if _FRAMES_JOB or settings.frames_bake_running or _rigid_body_cache_is_baking(scene):
            self.report({"WARNING"}, "正在烘焙，请先等待完成或停止")
            return {"CANCELLED"}
        bodies, anchors, _ = _chain_pose_targets(scene, arm)
        proxies = bodies + anchors
        names = {obj["rbs_bone"] for obj in proxies}
        interval = segments.requested(settings)
        records = _window_records(scene, arm, interval)
        if not records and segments.written_ranges(scene, arm):
            self.report({"WARNING"}, "当前范围没有完整写入记录，请先选择要删除的整段")
            return {"CANCELLED"}
        # A selected-chain bake must never widen to any unbaked chain, even
        # when the user has since changed selection or the panel range.
        if records:
            names.intersection_update(records)
        elif settings.frames_bake_scope == "SELECTED_CHAINS":
            selected = dict(_frames_bone_targets(context, "SELECTED_CHAINS"))
            names.intersection_update(selected.get(arm.name, ()))
        if not names:
            self.report({"WARNING"}, "当前骨架或所选范围没有可清理的刚体链")
            return {"CANCELLED"}
        if not segments.binding_matches(scene, arm):
            self.report({"WARNING"}, f"请先将 {arm.name} 切回写入烘焙时的动作和槽位")
            return {"CANCELLED"}
        if not arm.is_editable:
            self.report({"WARNING"}, "当前骨架不可编辑")
            return {"CANCELLED"}
        if not _can_edit_chain_action(self, context, arm):
            return {"CANCELLED"}

        return _delete_chain_keys(self, context, proxies, names, interval)


def _delete_chain_keys(operator, context, proxies, names, interval, *, runs=None, review=None):
    """Apply one validated scope. Legacy cleanup only removes matching bake data."""
    from . import bake, gpu_cache, gpu_solver
    from .chain import _chain_simulation_drivers

    scene, arm = context.scene, context.object
    settings = scene.rbs_settings
    ad = arm.animation_data
    if segments.missing_action(scene, arm):
        segments.detach_missing_actions(scene)
    targets = {(arm.name, name) for name in names}
    ranges = {name: interval for name in names}
    records = _window_records(scene, arm, interval)
    drivers = [(name, con) for name, con in _chain_simulation_drivers(arm, proxies) if name in names]
    session = gpu_solver._ACTIVE_SESSION
    own_preview = (session is not None and session._scene_uid == scene.session_uid
                   and session._armature_uid == arm.session_uid)
    # Live XPBD and cached playback deliberately mute Bullet. Do not
    # mistake these temporary overrides for an old, muted chain.
    original_mutes = {(bn, cn): old for bn, cn, old in session.muted} if own_preview else {}
    temporary = gpu_cache.playback_mutes(scene, arm)
    stale = any(original_mutes.get((name, con.name), con.mute)
                for name, con in drivers if (name, con.name) not in temporary)
    recorded_mutes = _has_already_muted_targets(scene, targets)
    world = scene.rigidbody_world
    paused = (world is not None and not world.enabled and session is None
              and not bake.has_bake(scene) and bake._exclusive_bullet_world(scene, arm))
    if not (review or records or recorded_mutes or stale or arm.get("rbs_physics_muted") or paused
            or _location_runs_by_range(arm, ranges)):
        operator.report({"INFO"}, "当前范围没有残留位置键或需要恢复的刚体链")
        return {"CANCELLED"}

    complete = records.keys() <= names
    released = False
    release_matching = complete if review is None else bool(review.recorded)
    if release_matching and bake.has_bake(scene):
        try:
            released = bake._release_chain_cache(context, arm, set(ranges.values()))
        except RuntimeError as exc:
            operator.report({"WARNING"}, f"无法释放缓存，未删除关键帧。{exc}")
            return {"CANCELLED"}
    live_names = names if review is not None else None
    if own_preview:
        if live_names is not None and getattr(session, "live_window", None) == interval:
            live_names = live_names.union(session.live_names)
        gpu_solver.stop_gpu_preview(restore_backend_prop=False)

    if review is not None:
        _remove_chain_key_runs(runs)
        _discard_chain_records(scene, arm, names, interval)
    else:
        cleared = _clear_baked_bones(scene, only=targets, window=interval, fallback_range=interval) if records else 0
    free, restored, restored_action = _finish_segment_deletion(scene, arm, targets)
    drivers = [(name, con) for name, con in drivers if (arm.name, name) in free]
    removed = _clean_chain_positions(arm, ranges, restored_action) if review is None else 0
    if temporary and not released:
        drivers = [(name, con) for name, con in drivers if (name, con.name) not in temporary]
    restored += _restore_chain_drivers(arm, drivers)
    _invalidate_ui_cache()
    settings.frames_bake_progress = 0.0
    settings.frames_bake_status = ""
    arm.update_tag(refresh={"DATA"})
    if ad is not None and ad.action is not None:
        ad.action.update_tag()
    warning = ""
    if bake.has_bake(scene):
        warning = "保留了共享或其他范围的缓存，重置前请先检查并删除缓存"
    elif gpu_solver._ACTIVE_SESSION is not None:
        warning = "其他骨架仍在使用 XPBD 预览"
    else:
        if world is not None and not world.enabled and bake._exclusive_bullet_world(scene, arm):
            world.enabled = True
        segments.start_bullet_preview(scene, arm, only=live_names)
        context.view_layer.update()
        if settings.solver_backend == "XPBD_GPU":
            if live_names is not None:
                try:
                    gpu_solver.start_xpbd_preview(context, armature=arm, live_names=live_names)
                except RuntimeError as exc:
                    warning = f"XPBD 预览未启动。{exc}"
            elif complete and not arm.get("rbs_physics_muted"):
                gpu_solver.on_solver_backend_updated(settings, context)
        if settings.solver_backend == "XPBD_GPU" and not settings.gpu_preview_active and not warning:
            warning = "XPBD 预览未启动，请检查其他烘焙记录或静音设置"
        elif settings.solver_backend == "BULLET_CPU" and world is not None and not world.enabled:
            warning = "共享刚体世界仍暂停，请确认其他动态刚体后再启用"
    _tag_view3d_redraw()
    if review is not None:
        msg = (f"第 {interval[0]}–{interval[1]} 帧，{len(review.chain_ids)} 条刚体链"
               f"已删除 {review.locations:,} 个位置键和 {review.rotations:,} 个旋转键")
    else:
        msg = f"第 {interval[0]}–{interval[1]} 帧已清理 {cleared} 条烘焙通道"
    if removed:
        msg += f"、{removed:,} 个残留位置键"
    if released:
        msg += "，已释放缓存"
    # The remaining shots still own the mute records. In this case zero
    # permanently unmuted constraints does not mean the preview failed.
    if not warning and settings.gpu_preview_active:
        msg += "。本段已恢复 XPBD 预览"
    elif not warning and settings.get(segments.BULLET_OUTPUT, {}).get("live"):
        msg += "。本段已恢复 Bullet 物理驱动"
    elif restored:
        msg += f"。已恢复 {restored} 个刚体链约束"
    if segments.written_ranges(scene, arm):
        msg += "。已保留其他写入记录"
    if restored_action and removed:
        msg += "。已在副本中清理，原动作保留"
    operator.report({"WARNING"} if warning else {"INFO"}, msg + ("。" + warning if warning else ""))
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
        finally:
            _resume_gpu_bake(state)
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
