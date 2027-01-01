"""Inclusive output windows shared by the cache, key writer and panel."""
from contextlib import contextmanager
from functools import lru_cache
import json

import bpy
from bpy.app.handlers import persistent

from .core import (
    BAKE_FRAME_MIN, BAKE_FRAME_MAX, _on_main_thread, _read_scene_json_list, _write_scene_json_list,
    _rigid_body_cache_is_baking, _rigid_body_cache_point_cache,
)


BONES = "rbs_frames_baked_bones"
MUTED = "rbs_frames_muted_constraints"
WRITTEN = "_rbs_written_actions"
BULLET_OUTPUT = "_rbs_bullet_output"


def requested(settings):
    return int(settings.bake_frame_start), int(settings.bake_frame_end)


def interval(row):
    if len(row) >= 6:
        try:
            return int(row[2]), int(row[3])
        except (TypeError, ValueError, OverflowError):
            pass
    return None  # Old, unbounded records cannot be safely appended to.


def _ranges(rows, name):
    return tuple(sorted({interval(row) or (BAKE_FRAME_MIN, BAKE_FRAME_MAX)
                         for row in rows if isinstance(row, (list, tuple))
                         and len(row) >= 2 and row[0] == name}))


@lru_cache(maxsize=4)
def _json_ranges(raw, name):
    # The record string changes with undo, file loads and successful writes.
    try:
        rows = json.loads(raw)
    except ValueError:
        return ()
    return _ranges(rows, name) if isinstance(rows, list) else ()


def _recorded_ranges(scene, arm):
    if scene is None or arm is None:
        return ()
    raw = scene.get(BONES)
    if isinstance(raw, str):
        return _json_ranges(raw, arm.name)
    return _ranges(_read_scene_json_list(scene, BONES), arm.name)


def missing_action(scene, arm):
    """Distinguish a removed Action from a real bake temporarily switched out."""
    if scene is None or arm is None:
        return False
    settings = getattr(scene, "rbs_settings", None)
    saved = settings.get(WRITTEN, {}).get(arm.name) if settings is not None else None
    if saved is not None:
        # Retain the guard when the Action exists but another Action or slot is active.
        return saved.get("action") is None
    # Before the plugin tracked pointers, absence of all Actions is unambiguous.
    return not bpy.data.actions and bool(_recorded_ranges(scene, arm))


def written_ranges(scene, arm):
    if scene is None or arm is None or missing_action(scene, arm):
        return ()
    return _recorded_ranges(scene, arm)


def detach_missing_actions(scene):
    """Park outdated per-rig metadata when an extracted scene has lost its source Action.

    Run on load or before a new write, never from draw. Do not edit any Action,
    keyframe, camera, user shot list or rig. Retain the detached data for recovery.
    """
    settings = getattr(scene, "rbs_settings", None)
    if not settings or not scene.is_editable or settings.frames_bake_running:
        return
    written = settings.get(WRITTEN, {})
    if (not written and not scene.get(BONES)) or (
            bpy.data.actions and all(record.get("action") is not None for record in written.values())):
        return
    rows = _read_scene_json_list(scene, BONES)
    names = set(written.keys()) | {r[0] for r in rows if isinstance(r, (list, tuple)) and r and isinstance(r[0], str)}
    lost = {name for name in names if (obj := scene.objects.get(name)) is not None
            and obj.type == "ARMATURE" and missing_action(scene, obj)}
    if not lost:
        return
    from . import frames, gpu_cache

    detached = {}
    remaining = {}
    for key in (BONES, MUTED, frames._SCENE_PREV_ACTIONS_KEY):
        data = rows if key == BONES else _read_scene_json_list(scene, key)
        old, keep = [], []
        for row in data:
            if isinstance(row, (list, tuple)) and row and row[0] in lost:
                old.append(row)
            else:
                keep.append(row)
        if old:
            detached[key] = json.dumps(old, ensure_ascii=False, separators=(",", ":"))
            remaining[key] = keep
    for key in (WRITTEN, frames._SOURCE_ACTIONS):
        entries = settings.get(key, {})
        found = {name: entries[name] for name in lost if name in entries}
        if found:
            detached[key] = found
    orphan_ranges = {(row[0], interval(row)) for row in rows if isinstance(row, (list, tuple))
                     and len(row) >= 6 and row[0] in lost}
    # Only detach a committed XPBD result belonging to exactly this lost write.
    # A new uncommitted preview or a cache for a different armature remains live.
    cache = settings.get(gpu_cache._BAKE)
    if gpu_cache.is_detached(scene, cache):
        detached[gpu_cache._BAKE] = cache
    if not detached:
        return
    # Keep the backup separate even if a character is extracted more than once.
    index = 1
    while f"_rbs_detached_{index}" in settings:
        index += 1
    settings[f"_rbs_detached_{index}"] = detached
    for key, data in remaining.items():
        _write_scene_json_list(scene, key, data)
    for key in (WRITTEN, frames._SOURCE_ACTIONS):
        for name in detached.get(key, {}):
            del settings[key][name]
    if gpu_cache._BAKE in detached:
        del settings[gpu_cache._BAKE]

    current = requested(settings)
    if not any(isinstance(row, (list, tuple)) and row and row[0] not in lost for row in rows):
        settings.frames_bake_progress = 0.0
        settings.frames_bake_status = ""
        # Preserve user-entered ranges. An inherited shot completely outside
        # the new timeline cannot represent the character's current range.
        if (any(span == current for _, span in orphan_ranges)
                and (current[0] > scene.frame_end or current[1] < scene.frame_start)
                and not gpu_cache.has_bake(scene)):
            settings.bake_frame_start, settings.bake_frame_end = scene.frame_start, scene.frame_end


def overlap(windows, window):
    start, end = window
    return next(((a, b) for a, b in windows if a <= end and start <= b), None)


def binding_matches(scene, arm):
    """An in-place append must use the same Action and slot as the first write."""
    record = scene.rbs_settings.get(WRITTEN, {}).get(arm.name)
    if record is None or record.get("action") is None:
        return True
    ad = arm.animation_data
    return (ad is not None and ad.action is not None and ad.action == record.get("action")
            and getattr(ad, "action_slot_handle", 0) == record.get("slot", 0))


def append_error(scene, arm, window):
    start, end = window
    if end < start:
        return "结束帧不能早于起始帧"
    windows = written_ranges(scene, arm)
    if not windows:
        return ""
    if not binding_matches(scene, arm):
        return f"请将 {arm.name} 切回首段写入的动作和槽位，再继续分段烘焙"
    conflict = overlap(windows, window)
    if conflict:
        return f"与已写入的第 {conflict[0]}–{conflict[1]} 帧重叠，请选择新段，或先删除要重烘的整段"
    return ""


def _listed_ranges(scene):
    """Optional shot grouping from old projects. The list alone cannot prove a cut."""
    raw = scene.get("RBS分段烘焙")
    if not raw:
        return ()
    try:
        rows = json.loads(raw) if isinstance(raw, str) else raw
        return tuple(sorted({(int(a), int(b)) for a, b in rows
                             if BAKE_FRAME_MIN <= int(a) <= int(b) <= BAKE_FRAME_MAX}))
    except (ValueError, TypeError, OverflowError):
        return ()


def shot_ranges(scene):
    """Camera cuts in this scene. Ignore notes and copied shot tables without cameras."""
    start, end = scene.frame_start, scene.frame_end
    cameras = {}
    for marker in scene.timeline_markers:
        camera = marker.camera
        if (marker.frame <= end and camera is not None and camera.type == "CAMERA"
                and scene.objects.get(camera.name) == camera):
            cameras[marker.frame] = camera
    # At the start of a trimmed timeline the most recent prior binding still applies.
    previous = None
    cuts = []
    for frame, camera in sorted(cameras.items()):
        if frame > start and previous is not None and previous != camera:
            cuts.append(frame)
        previous = camera
    if not cuts:
        return ()

    # Original productions can intentionally combine several shots in one bake.
    # Only use the grouping when the entire current timeline is covered and all
    # interior boundaries still coincide with real, camera-bound transitions.
    groups = tuple((max(start, a), min(end, b)) for a, b in _listed_ranges(scene)
                   if a <= end and start <= b)
    if groups and start == 0 and groups[0][0] == 1 and min(cameras) == 1:
        groups = ((start, groups[0][1]),) + groups[1:]
    if (len(groups) > 1 and groups[0][0] == start and groups[-1][1] == end
            and all(b + 1 == c and c in cuts for (_, b), (c, _) in zip(groups, groups[1:]))):
        return groups
    return tuple(zip([start] + cuts, [frame - 1 for frame in cuts] + [end]))


def navigation(scene, arm):
    """An actual written interval wins over a nominal shot (e.g. 0–288 vs 1–288)."""
    baked = written_ranges(scene, arm)
    shots = tuple(pair for pair in shot_ranges(scene) if not overlap(baked, pair))
    if not baked and not shots:
        window = requested(scene.rbs_settings)
        return (window,) if window[0] <= window[1] else ()
    return tuple(sorted(set(baked).union(shots)))


def navigate(scene, arm, direction):
    start, end = requested(scene.rbs_settings)
    windows = navigation(scene, arm)
    if direction == "CURRENT":
        return overlap(windows, (scene.frame_current, scene.frame_current))
    if direction == "PREVIOUS":
        return next((w for w in reversed(windows) if w[1] < start), None)
    following = next((w for w in windows if w[0] > end), None)
    if following:
        return following
    # A fresh single-range rig has no synthetic next segment. Preserve manual
    # continuation once an actual interval has been written.
    if not written_ranges(scene, arm):
        return None
    # Without a shot list, propose a contiguous range of the same duration.
    # Both endpoints remain editable before any simulation is started.
    if shot_ranges(scene) or end >= scene.frame_end or end >= BAKE_FRAME_MAX or end < start:
        return None
    return end + 1, min(scene.frame_end, BAKE_FRAME_MAX, end + (end - start + 1))


class AYARBS_OT_bake_segment(bpy.types.Operator):
    bl_idname = "rbs.bake_segment"
    bl_label = "选择烘焙段"
    bl_description = (
        "按相机切镜和实际写入记录定位帧段，不改动关键帧。"
        "无切镜时使用当前烘焙范围，写入后可按相同长度续接"
    )
    bl_options = {"UNDO"}

    direction: bpy.props.EnumProperty(items=(
        ("PREVIOUS", "上一段", ""),
        ("CURRENT", "当前帧所在段", ""),
        ("NEXT", "下一段", ""),
    ))

    def execute(self, context):
        from .bake import bake_cache_info, cache_written, _release_chain_cache
        scene, arm = context.scene, context.object
        settings = scene.rbs_settings
        if not arm or arm.type != "ARMATURE" or settings.frames_bake_running or _rigid_body_cache_is_baking(scene):
            return {"CANCELLED"}
        target = navigate(scene, arm, self.direction)
        if target is None:
            self.report({"INFO"}, "没有对应的分段，可以直接填写起止帧")
            return {"CANCELLED"}
        cache = bake_cache_info(context)
        if cache and target != (cache["frame_start"], cache["frame_end"]):
            if not cache_written(scene, arm, cache):
                self.report({"WARNING"}, "请先写入或删除当前缓存，已写入的段会保留")
                return {"CANCELLED"}
            try:
                if not _release_chain_cache(context, arm, written_ranges(scene, arm)):
                    self.report({"WARNING"}, "请先检查并手动删除共享缓存，已写入的段会保留")
                    return {"CANCELLED"}
            except RuntimeError as exc:
                self.report({"WARNING"}, str(exc))
                return {"CANCELLED"}
        settings.bake_frame_start, settings.bake_frame_end = target
        settings.frames_bake_status = ""
        scene.frame_set(target[0])
        return {"FINISHED"}


def bullet_window(scene, point_cache):
    """The point cache may contain extra settle frames before the output range."""
    actual = int(point_cache.frame_start), int(point_cache.frame_end)
    settings = getattr(scene, "rbs_settings", None)
    saved = settings.get(BULLET_OUTPUT) if settings is not None else None
    if point_cache.is_baked and saved and (saved["from"], saved["end"]) == actual:
        return int(saved["start"]), actual[1]
    return actual


def record_empty_tails(scene, state):
    """Remember the old constant extrapolation only for entirely unkeyed later shots."""
    from .chain import _NEUTRAL_CHANNELS, _chain_pose_targets
    from .frames import _bone_data_path

    previous = {}
    for row in _read_scene_json_list(scene, BONES):
        if not isinstance(row, (list, tuple)) or len(row) < 6 or interval(row) is None:
            continue
        for prop in ((row[4],) if row[5] else (row[4], "location")):
            previous[row[0], row[1], prop, row[3]] = row
    if not previous:
        return
    owners = {}
    for row in state["baked_records"]:
        name, bone, start, _end, rotation, rotation_only = row[:6]
        if name not in owners:
            arm = scene.objects.get(name)
            if arm is None:
                continue
            bodies, anchors, _ = _chain_pose_targets(scene, arm)
            owners[name] = {obj["rbs_bone"]: obj.name for obj in bodies + anchors}
        if bone not in owners[name]:
            continue
        old = state["saved_curves"][name]
        holds = {}
        for prop in ((rotation,) if rotation_only else (rotation, "location")):
            path = _bone_data_path(bone, prop)
            coords = [old.get((path, i), {}).get("co") for i in range(len(_NEUTRAL_CHANNELS[prop]))]
            # Never replace a later keyed pose, or one component of a partially keyed vector.
            if not all(coords) or any(c[-2] != coords[0][-2] for c in coords):
                continue
            last = coords[0][-2]
            prior = previous.get((name, bone, prop, last))
            if last >= start or not prior:
                continue
            anchor = prior[7].get(prop, last) if len(prior) > 7 and isinstance(prior[7], dict) else last
            if (name, bone, prop, anchor) not in previous:
                anchor = last
            holds[prop] = int(anchor)
        if holds:
            row.extend((holds, owners[name][bone]))


@lru_cache(maxsize=4)
def _empty_tails(raw):
    """Index simple values only. Undo, deletion or an append automatically changes the key."""
    from .frames import _bone_data_path

    try:
        rows = json.loads(raw)
    except ValueError:
        return {}
    if not isinstance(rows, list):
        return {}
    ends = {(r[0], r[1], r[3]) for r in rows if isinstance(r, list) and len(r) >= 6
            and isinstance(r[0], str) and isinstance(r[1], str) and isinstance(r[3], int)}
    result = {}
    for r in rows:
        if (not isinstance(r, list) or len(r) < 9 or not isinstance(r[7], dict)
                or not isinstance(r[8], str) or not isinstance(r[3], int)
                or not isinstance(r[0], str) or not isinstance(r[1], str)):
            continue
        for prop, anchor in r[7].items():
            if (prop not in ("rotation_quaternion", "rotation_euler", "rotation_axis_angle", "location")
                    or not isinstance(anchor, int) or (r[0], r[1], anchor) not in ends):
                continue
            paths = result.setdefault(r[0], {})
            path = _bone_data_path(r[1], prop)
            if path not in paths or r[3] > paths[path][0]:
                paths[path] = (r[3], anchor, r[1], prop, r[8])
    return result


def apply_empty_tails(scene):
    """Keep the old unkeyed hold after a cut without adding keys or masking future edits."""
    from .chain import _NEUTRAL_CHANNELS
    from .frames import _frames_curve_collections

    raw = scene.get(BONES)
    if not isinstance(raw, str):
        return
    tails = _empty_tails(raw)
    if not tails:
        return
    from . import gpu_cache

    settings = scene.rbs_settings
    frame = scene.frame_current
    if settings.gpu_preview_active and settings.bake_frame_start <= frame <= settings.bake_frame_end:
        return
    if gpu_cache.is_playing(scene):
        info = gpu_cache.cache_info(scene)
        if info and info["frame_start"] <= frame <= info["frame_end"]:
            return
    bullet = settings.get(BULLET_OUTPUT)
    if bullet and bullet["start"] <= frame <= bullet["end"]:
        return
    for name, paths in tails.items():
        active = {p: data for p, data in paths.items() if frame > data[0]}
        if not active:
            continue
        arm = scene.objects.get(name)
        ad = getattr(arm, "animation_data", None)
        if (not ad or not ad.action or missing_action(scene, arm) or not binding_matches(scene, arm)
                or (ad.use_nla and any(not track.mute for track in ad.nla_tracks))):
            continue
        for driver in ad.drivers:
            active.pop(driver.data_path, None)
        values = {}
        for _, fc in _frames_curve_collections(arm):
            data = active.get(fc.data_path)
            if not data:
                continue
            end, anchor, bone, prop, owner = data
            if (fc.mute or fc.modifiers or fc.extrapolation != "CONSTANT" or not fc.keyframe_points
                    or fc.keyframe_points[-1].co.x != end):
                active.pop(fc.data_path, None)
                continue
            values.setdefault(fc.data_path, {})[fc.array_index] = fc.evaluate(anchor)
        for path, (end, anchor, bone, prop, owner) in active.items():
            v = values.get(path, {})
            obj = scene.objects.get(owner)
            pb = arm.pose.bones.get(bone)
            if (not pb or not obj or not obj.get("rbs_generated") or obj.get("rbs_armature") != name
                    or obj.get("rbs_bone") != bone or obj.get("rbs_kind") not in {"BODY", "ANCHOR"}
                    or prop not in _NEUTRAL_CHANNELS or set(v) != set(range(len(_NEUTRAL_CHANNELS[prop])))):
                continue
            pose = tuple(v[i] for i in range(len(v)))
            if tuple(getattr(pb, prop)) != pose:
                # Blender evaluates tagged transforms after frame_change_post.
                # Never re-enter the depsgraph from this handler during a cut.
                setattr(pb, prop, pose)


def _bullet_drivers(scene, arm, muted, only=None):
    for row in _read_scene_json_list(scene, MUTED):
        if len(row) < 3 or row[0] != arm.name or (only is not None and row[1] not in only):
            continue
        bone = arm.pose.bones.get(row[1])
        con = bone.constraints.get(row[2]) if bone else None
        if con is not None and con.mute != muted:
            con.mute = muted


@persistent
def sync_bullet_preview(scene, _depsgraph=None, *, suspend=False):
    """Let a new CPU cache drive previously keyed bones only inside its own shot."""
    settings = getattr(scene, "rbs_settings", None)
    if settings is None or not _on_main_thread():
        return
    saved = settings.get(BULLET_OUTPUT)
    if not saved or not saved.get("previous") or _rigid_body_cache_is_baking(scene):
        return
    arm = saved.get("arm")
    if arm is None or arm.pose is None or missing_action(scene, arm):
        return
    window = saved["start"], saved["end"]
    pc = _rigid_body_cache_point_cache(scene)
    live = saved.get("live", False)
    only = _live_chain_names(saved) if live else None
    window_ok = ((settings.solver_backend == "BULLET_CPU" and requested(settings) == window)
                 if live else (pc is not None and pc.is_baked))
    active = (not suspend and pc is not None and window_ok and scene.rigidbody_world.enabled
              and not settings.gpu_preview_active and window[0] <= scene.frame_current <= window[1]
              and binding_matches(scene, arm)
              and (only is not None or not overlap(written_ranges(scene, arm), window)))
    _bullet_drivers(scene, arm, not active, only)


def _live_chain_names(saved):
    if "only" not in saved:
        return None
    try:
        return set(json.loads(saved["only"]))
    except (TypeError, ValueError):
        return set()


def start_bullet_preview(scene, arm, *, only=None):
    """After deleting just one segment, the other shots must stay key-driven."""
    settings = scene.rbs_settings
    start, end = requested(settings)
    last = settings.get(BULLET_OUTPUT)
    if last and last.get("live") and last.get("arm") == arm:
        if only is not None and (last["start"], last["end"]) == (start, end):
            only = set(only).union(_live_chain_names(last) or ())
        # Once the last segment is deleted the rig is fully live again.
        forget_bullet(scene)
    if (settings.solver_backend == "BULLET_CPU" and written_ranges(scene, arm)
            and (only is not None or not append_error(scene, arm, (start, end)))):
        forget_bullet(scene)
        settings[BULLET_OUTPUT] = {
            "start": start, "from": start, "end": end, "arm": arm, "previous": True, "live": True,
        }
        if only is not None:
            # A different chain may still have keys covering this very same shot.
            settings[BULLET_OUTPUT]["only"] = json.dumps(sorted(only), ensure_ascii=False)
        sync_bullet_preview(scene)


def forget_bullet(scene):
    settings = scene.rbs_settings
    if BULLET_OUTPUT in settings:
        sync_bullet_preview(scene, suspend=True)
        del settings[BULLET_OUTPUT]


@contextmanager
def simulation_inputs(scene, arm, start, *, settle=False):
    """On a temporary Action, remove earlier solver output and hold the first pose for Bullet."""
    from .chain import _NEUTRAL_CHANNELS
    from .core import _RESET_RANGES
    from .frames import _bone_data_path, _frames_curve_collections, _isolate_source_keys, _strip_fcurve_interval

    ad = getattr(arm, "animation_data", None)
    original = getattr(ad, "action", None)
    end = int(scene.rbs_settings.bake_frame_end)
    if not original or (not settle and not written_ranges(scene, arm)):
        yield
        return
    slot = getattr(ad, "action_slot", None)
    old_ranges = {}
    for row in _read_scene_json_list(scene, BONES):
        if len(row) < 6 or row[0] != arm.name or interval(row) is None:
            continue
        for prop in ((row[4],) if row[5] else (row[4], "location")):
            if prop in _NEUTRAL_CHANNELS:
                path = _bone_data_path(row[1], prop)
                old_ranges.setdefault(path, (row[1], prop, []))[2].append(interval(row))
    key = (scene.session_uid, arm.session_uid)
    temp = original.copy()
    temp.use_fake_user = False
    reset = _RESET_RANGES.pop(key, None)
    restore = []
    try:
        ad.action = temp
        if slot is not None:
            ad.action_slot = next(s for s in temp.slots if s.identifier == slot.identifier)
        for curves, fc in _frames_curve_collections(arm):
            old = old_ranges.get(fc.data_path)
            if old:
                name, prop, windows = old
                if not _isolate_source_keys(fc, windows, end):
                    # An adjacent shot must not contribute its final or first pose
                    # by constant extrapolation when this shot has no source keys.
                    pb = arm.pose.bones.get(name)
                    if pb is not None and not fc.mute:
                        values = getattr(pb, prop)
                        index = fc.array_index
                        restore.append((pb, prop, index, values[index]))
                        values[index] = _NEUTRAL_CHANNELS[prop][index]
                    curves.remove(fc)
                    continue
            if settle and fc.keyframe_points and not fc.mute and not fc.modifiers:
                # Bullet advances real time through its preroll. Hold this rig
                # at the *new* shot's first pose, not the preceding camera cut.
                points = fc.keyframe_points
                value = fc.evaluate(start)
                if points[0].co.x < start:
                    if _strip_fcurve_interval(fc, -float("inf"), start - 0.001):
                        points.clear()
                    if not points or abs(points[0].co.x - start) > 1e-4:
                        points.insert(start, value, options={"FAST"})
                fc.extrapolation = "CONSTANT"
        temp.update_tag()
        yield
    finally:
        ad.action = original
        if slot is not None:
            ad.action_slot = slot
        for pb, prop, index, value in restore:
            getattr(pb, prop)[index] = value
        if reset is not None:
            _RESET_RANGES[key] = reset
        if not temp.users:
            bpy.data.actions.remove(temp)
