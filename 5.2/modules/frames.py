"""Bake the rigid-body simulation onto bone keyframes ("bake to frames").

The rigid-body cache only lives inside the scene and cannot be exported as
animation, and the chains are attached to the armature through constraints that
read generated proxy objects.  This module samples the *resulting bone poses*,
writes them as keyframes on the bones, and mutes the proxy-reading constraints --
which is what turns a simulated chain into ordinary, exportable bone animation
(the same idea as MMD Tools' physics bake).

How it works, and why:

* Sampling reads the **evaluated pose bone matrices** (constraint results
  included) and converts each one back into that bone's local basis, which is
  exactly what a location/rotation key stores.  Sampling raw ``matrix_basis``
  instead would return the animated basis and miss everything the constraints did.
* The work is split into a sampling phase and a writing phase, and **both** run one
  step per timer tick: the interface stays responsive, the current frame advances,
  the sidebar shows progress for both phases, and Stop always works.
* Sampling finishes before any key is written, so the bake cannot perturb the very
  simulation it is reading.
* Writing a bone's constraint-muted state happens per bone: the keys go in first,
  then every constraint on that bone that reads a generated proxy is muted (and
  recorded on the scene, so Delete Keyframes restores it).  Constraints are
  evaluated *after* F-curves, so leaving them active would simply override the
  keys and the timeline would look empty again.
* Keys are created with ``keyframe_insert`` for the first frame (the supported
  path that creates the action, slot and channels) and the remaining frames are
  appended in bulk into those fcurves; per-key insertion re-resolves the RNA path
  and rescans the curve every time, which made long bakes crawl.
* Nothing else is touched: the proxies keep simulating, other add-ons' rigid
  bodies are left alone, and Delete Keyframes returns the armature to
  proxy-driven simulation.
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


def _frames_curve_collections(id_data):
    """[(collection, fcurve)] for one ID's animation, across action layouts."""
    animation_data = getattr(id_data, "animation_data", None)
    action = animation_data.action if animation_data is not None else None
    if action is None:
        return []
    if hasattr(action, "fcurves"):
        return [(action.fcurves, fcurve) for fcurve in action.fcurves]
    # Blender 4.4+/5.x slotted actions: curves live under layers/strips.
    slot = getattr(animation_data, "action_slot", None)
    pairs = []
    for layer in action.layers:
        for strip in layer.strips:
            for channelbag in strip.channelbags:
                if slot is not None and getattr(channelbag, "slot", None) != slot:
                    continue
                pairs.extend(
                    (channelbag.fcurves, fcurve) for fcurve in channelbag.fcurves
                )
    return pairs


def _record_baked_bone(scene, armature, bone_name):
    record = list(scene.get(_SCENE_BONES_KEY) or [])
    entry = [armature.name, bone_name]
    if entry not in record:
        record.append(entry)
        scene[_SCENE_BONES_KEY] = record


def _clear_baked_bones(scene, only=None):
    """Remove the baked bone fcurves recorded on the scene; returns the count."""
    record = list(scene.get(_SCENE_BONES_KEY) or [])
    if not record:
        return 0
    by_armature = {}
    for armature_name, bone_name in record:
        if only is not None and (armature_name, bone_name) not in only:
            continue
        by_armature.setdefault(armature_name, []).append(bone_name)
    cleared = 0
    for armature_name, bone_names in by_armature.items():
        armature = bpy.data.objects.get(armature_name)
        if armature is None:
            continue
        prefixes = tuple(f'pose.bones["{name}"]' for name in bone_names)
        for collection, fcurve in _frames_curve_collections(armature):
            if not fcurve.data_path.startswith(prefixes):
                continue
            try:
                collection.remove(fcurve)
                cleared += 1
            except (RuntimeError, TypeError):
                pass
    remaining = [
        entry for entry in record
        if only is not None and tuple(entry) not in only
    ]
    if remaining:
        scene[_SCENE_BONES_KEY] = remaining
    elif _SCENE_BONES_KEY in scene.keys():
        del scene[_SCENE_BONES_KEY]
    return cleared
_FRAMES_JOB = {}


def _frames_bone_targets():
    """Per armature, the bones the generated proxies drive.

    That is every bone owning a body proxy plus every bone carrying a constraint
    that reads a generated proxy -- the second set catches the chain root, whose
    DAMPED_TRACK follows the root-follow helper rather than owning a body.  Both
    have to be keyed, or muting their constraints would leave them behind.
    """
    grouped = {}
    for obj in bpy.data.objects:
        if not obj.get("rbs_generated") or obj.get("rbs_kind") not in BODY_PROXY_KINDS:
            continue
        armature = bpy.data.objects.get(obj.get("rbs_armature", ""))
        bone_name = obj.get("rbs_bone")
        if armature is None or armature.type != "ARMATURE" or not bone_name:
            continue
        if bone_name not in armature.pose.bones:
            continue
        grouped.setdefault(armature.name, set()).add(bone_name)
    for armature in bpy.data.objects:
        if armature.type != "ARMATURE":
            continue
        for pose_bone in armature.pose.bones:
            if not _proxy_driven_constraints(pose_bone):
                continue
            grouped.setdefault(armature.name, set()).add(pose_bone.name)
    targets = []
    for armature_name in sorted(grouped):
        armature = bpy.data.objects.get(armature_name)
        if armature is not None:
            targets.append((armature, sorted(grouped[armature_name])))
    return targets


def _bone_key_channel(pose_bone):
    return "rotation_quaternion" if pose_bone.rotation_mode == "QUATERNION" else "rotation_euler"


def _bone_local_basis(armature, evaluated_armature, pose_bone, pose_matrix):
    """Convert an evaluated armature-space pose matrix into the local basis.

    ``pose.matrix = parent.matrix @ parent_rest.inverted() @ rest @ basis`` holds for
    a bone with a parent, so the basis is the inverse of that base applied to the
    pose matrix.  The **evaluated** parent matrix must be used: a parent that is
    itself constraint-driven only has its real pose on the evaluated copy, and using
    the original's stale matrix is what made the baked bones drift away from the
    simulated pose.  ``convert_space(..., to_space='LOCAL')`` is deliberately not
    used: LOCAL is not the same space as ``matrix_basis``.
    """
    rest = pose_bone.bone.matrix_local
    parent = pose_bone.parent
    if parent is None:
        base = rest
    else:
        evaluated_parent = evaluated_armature.pose.bones.get(parent.name)
        parent_matrix = (
            evaluated_parent.matrix if evaluated_parent is not None else parent.matrix
        )
        base = parent_matrix @ parent.bone.matrix_local.inverted() @ rest
    return base.inverted() @ pose_matrix


def _frames_action_fcurves(id_data):
    """The fcurves of one ID's animation, across Blender's action layouts."""
    animation_data = getattr(id_data, "animation_data", None)
    action = animation_data.action if animation_data is not None else None
    if action is None:
        return []
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    # Blender 4.4+/5.x slotted actions: curves live under layers/strips.
    slot = getattr(animation_data, "action_slot", None)
    curves = []
    for layer in action.layers:
        for strip in layer.strips:
            for channelbag in strip.channelbags:
                if slot is not None and getattr(channelbag, "slot", None) != slot:
                    continue
                curves.extend(channelbag.fcurves)
    return curves


def _bone_values(matrix, channel, rotation_mode="XYZ"):
    """The location and rotation channel values of one local basis matrix."""
    location = matrix.translation
    if channel == "rotation_quaternion":
        rotation = matrix.to_quaternion()
        return (
            ("location", 0, location.x),
            ("location", 1, location.y),
            ("location", 2, location.z),
            (channel, 0, rotation.w),
            (channel, 1, rotation.x),
            (channel, 2, rotation.y),
            (channel, 3, rotation.z),
        )
    euler = matrix.to_euler(rotation_mode)
    return (
        ("location", 0, location.x),
        ("location", 1, location.y),
        ("location", 2, location.z),
        (channel, 0, euler.x),
        (channel, 1, euler.y),
        (channel, 2, euler.z),
    )


def _append_bone_frames_in_bulk(id_data, path_prefix, matrices, frames, channel, rotation_mode):
    """Append frames 1..n straight into the fcurves; 0 when not possible."""
    def path_for(prop):
        return f'{path_prefix}.{prop}' if path_prefix else prop

    wanted = {}
    for fcurve in _frames_action_fcurves(id_data):
        if fcurve.data_path == path_for("location"):
            wanted[("location", fcurve.array_index)] = fcurve
        elif fcurve.data_path == path_for(channel):
            wanted[(channel, fcurve.array_index)] = fcurve
    first_values = _bone_values(matrices[0], channel, rotation_mode)
    channels = [(path, index) for path, index, _value in first_values]
    if any(key not in wanted for key in channels):
        return 0
    curves = [wanted[key] for key in channels]
    # Rebuild the curves instead of appending: a bone may already carry animation
    # (the chain root usually has some), and appending would misalign the index
    # arithmetic below and leave uninitialised points behind.
    for fcurve in curves:
        while len(fcurve.keyframe_points):
            fcurve.keyframe_points.remove(fcurve.keyframe_points[0], fast=True)
        fcurve.keyframe_points.add(len(matrices))
    for offset, matrix in enumerate(matrices):
        values = _bone_values(matrix, channel, rotation_mode)
        frame = frames[offset]
        for (_path, _index, value), fcurve in zip(values, curves):
            point = fcurve.keyframe_points[offset]
            point.co = (frame, value)
            point.interpolation = "LINEAR"
    for fcurve in curves:
        fcurve.update()
    return len(matrices)


def _write_bone_frames(armature, bone_name, matrices, first_frame):
    """Write one bone's sampled bases as keyframes; returns the frames written."""
    if not matrices:
        return 0
    pose_bone = armature.pose.bones.get(bone_name)
    if pose_bone is None:
        return 0
    channel = _bone_key_channel(pose_bone)
    frames = list(range(first_frame, first_frame + len(matrices)))
    pose_bone.matrix_basis = matrices[0]
    pose_bone.keyframe_insert("location", frame=frames[0])
    pose_bone.keyframe_insert(channel, frame=frames[0])
    if len(matrices) > 1:
        prefix = f'pose.bones["{bone_name}"]'
        written = _append_bone_frames_in_bulk(
            armature, prefix, matrices, frames, channel, pose_bone.rotation_mode
        )
        if not written:
            for frame, matrix in zip(frames[1:], matrices[1:]):
                pose_bone.matrix_basis = matrix
                pose_bone.keyframe_insert("location", frame=frame)
                pose_bone.keyframe_insert(channel, frame=frame)
    return len(matrices)


def _proxy_driven_constraints(pose_bone):
    """Constraints on this bone that read a generated proxy object."""
    found = []
    for constraint in pose_bone.constraints:
        target = getattr(constraint, "target", None)
        if target is not None and target.get("rbs_generated"):
            found.append(constraint)
    return found


def _mute_proxy_constraints(armature, bone_name, scene):
    """Mute the proxy-reading constraints of one bone and record them."""
    pose_bone = armature.pose.bones.get(bone_name)
    if pose_bone is None:
        return 0
    muted = 0
    record = list(scene.get(_SCENE_MUTED_KEY) or [])
    for constraint in _proxy_driven_constraints(pose_bone):
        if constraint.mute:
            continue
        constraint.mute = True
        record.append([armature.name, bone_name, constraint.name])
        muted += 1
    if muted:
        # Stored on the scene so deleting the bake survives save/load.
        scene[_SCENE_MUTED_KEY] = record
    return muted


def _restore_muted_constraints(scene):
    """Un-mute everything the bake muted; returns how many were restored."""
    record = list(scene.get(_SCENE_MUTED_KEY) or [])
    restored = 0
    for armature_name, bone_name, constraint_name in record:
        armature = bpy.data.objects.get(armature_name)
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
    if _SCENE_MUTED_KEY in scene.keys():
        del scene[_SCENE_MUTED_KEY]
    return restored


def _bake_to_frames_step(state):
    """Sample one frame.  Returns False once the range is done."""
    frame = state["frame"]
    if frame > state["end"]:
        return False
    scene = state["scene"]
    scene.frame_set(frame)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for armature, bone_names in state["targets"]:
        evaluated_armature = armature.evaluated_get(depsgraph)
        for bone_name in bone_names:
            evaluated_bone = evaluated_armature.pose.bones.get(bone_name)
            pose_bone = armature.pose.bones.get(bone_name)
            if evaluated_bone is None or pose_bone is None:
                continue
            state["data"][(armature.name, bone_name)].append(
                # The evaluated matrix already contains what the constraints did.
                _bone_local_basis(
                    armature, evaluated_armature, pose_bone, evaluated_bone.matrix
                )
            )
    state["frame"] = frame + 1
    settings = state["settings"]
    done = frame - state["start"] + 1
    total = max(state["end"] - state["start"] + 1, 1)
    settings.frames_bake_progress = _SAMPLE_PROGRESS_SHARE * done / total
    settings.frames_bake_status = f"正在采样骨骼第 {frame} 帧 / 共 {total} 帧"
    return True


def _write_frames_step(state):
    """Key one bone and mute its proxy constraints.  False when all are done."""
    index = state["write_index"]
    entries = state["entries"]
    if index >= len(entries):
        return False
    armature, bone_name = entries[index]
    matrices = state["data"].get((armature.name, bone_name)) or []
    written = _write_bone_frames(armature, bone_name, matrices, state["start"])
    muted = _mute_proxy_constraints(armature, bone_name, state["scene"])
    _record_baked_bone(state["scene"], armature, bone_name)
    state["write_index"] = index + 1
    state["written"] += written
    state["muted"] += muted
    settings = state["settings"]
    settings.frames_bake_progress = _SAMPLE_PROGRESS_SHARE + (
        (1.0 - _SAMPLE_PROGRESS_SHARE) * state["write_index"] / max(len(entries), 1)
    )
    settings.frames_bake_status = (
        f"正在写入骨骼关键帧 {state['write_index']} / {len(entries)} 根骨骼"
    )
    return True


def _revert_partial_frames(state):
    """Undo the bones that were already written, so Stop leaves nothing behind."""
    written = {
        (armature.name, bone_name)
        for armature, bone_name in state["entries"][: state.get("write_index", 0)]
    }
    reverted = _clear_baked_bones(state["scene"], only=written) if written else 0
    _restore_muted_constraints(state["scene"])
    return reverted


class AYARBS_OT_bake_to_frames(bpy.types.Operator):
    """Turn the simulated chain into ordinary bone keyframes."""

    bl_idname = "rbs.bake_to_frames"
    bl_label = "烘焙到关键帧"
    bl_description = (
        "把刚体模拟的结果烘焙成骨骼关键帧：逐帧采样骨架最终姿态（含约束结果）"
        "写成骨骼的位置/旋转关键帧，然后静音这些骨骼上「读取刚体代理」的约束，"
        "让动作完全由关键帧驱动——这样才能像普通动画一样播放与导出。采样与写入"
        "都分片进行，界面不卡死、当前帧同步推进、面板显示两阶段进度、随时可停止"
    )
    bl_options = {"REGISTER", "UNDO"}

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

        targets = _frames_bone_targets()
        entries = [(armature, name) for armature, names in targets for name in names]
        if not entries:
            self.report(
                {"WARNING"},
                "没有找到由刚体代理驱动的骨骼，无法烘焙到关键帧",
            )
            return {"CANCELLED"}

        pairs = len(entries) * (end - start + 1)
        if pairs > _LARGE_BAKE_PAIRS:
            self.report(
                {"WARNING"},
                f"本次共 {pairs} 个「骨骼×帧」（约 {pairs * 7} 个关键帧）："
                "写入分片进行、可随时停止，但关键帧数据本身会明显增加文件体积",
            )

        _FRAMES_JOB.clear()
        _FRAMES_JOB["state"] = {
            "scene": scene,
            "settings": settings,
            "targets": targets,
            "entries": entries,
            "data": {(armature.name, name): [] for armature, name in entries},
            "start": start,
            "end": end,
            "frame": start,
            "phase": "sample",
            "write_index": 0,
            "written": 0,
            "muted": 0,
            "source": "已烘焙缓存" if getattr(cache, "is_baked", False) else "实时模拟",
        }
        settings.frames_bake_running = True
        settings.frames_bake_progress = 0.0
        settings.frames_bake_status = f"准备采样第 {start}-{end} 帧"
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
            f"第 {start}-{end} 帧（数据来源：{_FRAMES_JOB['state']['source']}）",
        )
        return {"FINISHED"}


class AYARBS_OT_stop_frames_bake(bpy.types.Operator):
    """Stop a running bake-to-frames and leave no half-baked state."""

    bl_idname = "rbs.stop_frames_bake"
    bl_label = "停止关键帧烘焙"
    bl_description = (
        "中断正在进行的「烘焙到关键帧」：采样阶段会丢弃已采样的数据，"
        "写入阶段会撤回已写入的关键帧并恢复被静音的约束，不会留下半截结果"
    )
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        settings = getattr(context.scene, "rbs_settings", None)
        return settings is not None and bool(settings.frames_bake_running)

    def execute(self, context):
        settings = context.scene.rbs_settings
        state = _FRAMES_JOB.pop("state", None)
        try:
            bpy.app.timers.unregister(_frames_bake_timer)
        except (RuntimeError, ValueError):
            pass
        reverted = _revert_partial_frames(state) if state else 0
        settings.frames_bake_running = False
        settings.frames_bake_progress = 0.0
        settings.frames_bake_status = "已停止（未留下关键帧）"
        if reverted:
            self.report(
                {"INFO"},
                f"已停止关键帧烘焙：撤回了 {reverted} 个骨架已写入的关键帧，"
                "并恢复被静音的约束",
            )
        else:
            self.report({"INFO"}, "已停止关键帧烘焙，未写入任何关键帧")
        return {"FINISHED"}


class AYARBS_OT_delete_frames_bake(bpy.types.Operator):
    """Remove the baked bone keyframes and give the bones back to the proxies."""

    bl_idname = "rbs.delete_frames_bake"
    bl_label = "删除关键帧烘焙"
    bl_description = (
        "删除「烘焙到关键帧」写入的骨骼关键帧，并恢复被静音的「读取刚体代理」约束，"
        "让骨架重新由刚体模拟驱动"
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
        if settings is not None:
            settings.frames_bake_progress = 0.0
            settings.frames_bake_status = ""
        if not cleared and not restored:
            self.report({"WARNING"}, "没有找到由「烘焙到关键帧」生成的骨骼动画")
            return {"CANCELLED"}
        self.report(
            {"INFO"},
            f"已删除 {cleared} 条骨骼关键帧通道，并恢复 {restored} 个被静音的约束",
        )
        return {"FINISHED"}


def _frames_bake_timer():
    """Advance the bake-to-frames job; re-registers itself until it is done."""
    state = _FRAMES_JOB.get("state")
    if state is None:
        return None
    while True:
        if state["phase"] == "sample":
            remaining = _FRAMES_PER_TICK
            while remaining > 0:
                if _bake_to_frames_step(state):
                    remaining -= 1
                    continue
                state["phase"] = "write"
                state["settings"].frames_bake_status = "正在写入骨骼关键帧"
                break
            return 0.001
        if _write_frames_step(state):
            return 0.001
        settings = state["settings"]
        settings.frames_bake_running = False
        settings.frames_bake_progress = 1.0
        settings.frames_bake_status = (
            f"已完成：{len(state['entries'])} 根骨骼，第 {state['start']}-{state['end']} 帧"
        )
        print(
            "RBS bake to frames finished: "
            f"{len(state['entries'])} bones, frames {state['start']}-{state['end']}, "
            f"{state['written']} keyframes, {state['muted']} constraints muted"
        )
        _FRAMES_JOB.clear()
        return None
