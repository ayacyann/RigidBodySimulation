"""Rigid-body cache bake operators for Bullet and XPBD.

One scene has one bake. Its source controls playback and deletion even when
the next bake will use the other backend.
Neither backend writes animation until the explicit keyframe operation.

In CPU mode the buttons mirror Blender's *Physics Properties >
Rigid Body World > Cache* buttons and run the same ``ptcache`` operators over the
same settings, so the result is the bake Blender itself would produce.

The bake runs **synchronously on the main thread**, not as a window-manager job.
That is deliberate: the add-on's chains are attached by callbacks that move the
root anchors, the root follow targets and the static IK helpers, and those writes
must happen on the same thread as the rest of the UI state.  Blender's own bake
button runs the bake on a job thread, where the frame-change callback fires;
writing scene data from that thread produced two hard crashes
(``deg_graph_detect_cycles`` and ``wm_event_do_notifiers``).  With a main-thread
bake there is no second thread, so the follow updates are safe and the baked
chain follows its bones exactly like live playback.

A main-thread bake blocks the interface for its whole duration, so a long range
only produces a warning (with the predicted duration when an estimate exists) --
it is never refused, because only the user knows how long their bake has to be.
"""
from .core import *
from . import gpu_cache, segments

import time
from datetime import datetime, timedelta

# Warn once a bake is long enough to block the interface for a while; the range
# itself is never restricted.
LONG_BAKE_WARN_FRAMES = 300
# The estimate slices over 5-10 frames, which is what the button promises.
PROBE_MIN_SAMPLES = 5
PROBE_MAX_SAMPLES = 10


def _gpu_mode(scene):
    return getattr(getattr(scene, "rbs_settings", None), "solver_backend", None) == "XPBD_GPU"


def has_bake(scene):
    return gpu_cache.has_bake(scene) or _rigid_body_cache_is_baked(scene)


def _empty_bullet_cache(point_cache):
    """Blender may set is_baked even when a disabled world produced zero samples."""
    if point_cache.use_external or point_cache.use_disk_cache:
        return False
    # The number of in-memory samples is only exposed via PointCache.info.
    # Check the leading count, without depending on the UI language or unit.
    info = point_cache.info.lstrip()
    return bool(info) and info[0] == "0" and not info[1:2].isdigit()


def bake_cache_info(context):
    """Return the shared result without starting a solver or copying any poses."""
    scene = context.scene
    info = gpu_cache.cache_info(scene)
    if info is not None:
        from .unity_bridge import resolve_target_armature
        info["on_target"] = info["armature"] is not None and info["armature"] == resolve_target_armature(context)
        return info
    point_cache = _rigid_body_cache_point_cache(scene)
    if point_cache is None or not point_cache.is_baked:
        return None
    start, end = segments.bullet_window(scene, point_cache)
    empty = _empty_bullet_cache(point_cache)
    return {
        "backend": "BULLET_CPU",
        "frame_start": start,
        "frame_end": end,
        "is_gpu": False,
        "on_target": True,
        "empty": empty,
        "playing": bool(scene.rigidbody_world.enabled) and not empty,
    }


def _bake_xpbd_cache(operator, context):
    from . import gpu_solver
    from .unity_bridge import resolve_target_armature

    scene = context.scene
    settings = scene.rbs_settings
    arm = resolve_target_armature(context)
    if arm is None:
        operator.report({"WARNING"}, _ui_text(context, "请先选择骨架", "Select an armature first"))
        return {"CANCELLED"}
    start, end = settings.bake_frame_start, settings.bake_frame_end
    try:
        bake = gpu_solver.bake_gpu_xpbd_cache(context, arm, start, end, preroll=settings.bake_preroll_frames)
    except Exception as exc:
        operator.report({"WARNING"}, _ui_text(context, f"GPU 缓存烘焙失败：{exc}", f"GPU cache bake failed: {exc}"))
        return {"CANCELLED"}
    operator.report({"INFO"}, _ui_text(
        context,
        f"已缓存 {start}–{end} 帧（{bake.backend}），可播放预览，未写入关键帧",
        f"Cached frames {start}–{end} ({bake.backend}). Ready to preview. No keys written.",
    ))
    return {"FINISHED"}


def _free_rigidbody_cache(context, point_cache):
    override = {"point_cache": point_cache}
    if getattr(context, "scene", None) is not None:
        override["scene"] = context.scene
    with context.temp_override(**override):
        return bpy.ops.ptcache.free_bake()


def _exclusive_bullet_world(scene, arm):
    """Only release or restart a world whose dynamic bodies belong to this rig."""
    collection = getattr(scene.rigidbody_world, "collection", None)
    if collection is None:
        return False
    owned = False
    for obj in collection.all_objects:
        rb = obj.rigid_body
        if rb is None or rb.type != "ACTIVE":
            continue
        if obj.get("rbs_generated") and obj.get("rbs_armature") == arm.name:
            if obj.get("rbs_kind") == "BODY":
                owned = True
        elif not rb.kinematic or obj.get("rbs_kind") in {"BODY", "DISTANCE_LINK"}:
            return False
    return owned


def _resume_bullet_world(scene, arm):
    """Resume an owned world on an explicit switch, reset or bake request."""
    world = scene.rigidbody_world
    if (world and not world.enabled and arm and not arm.get("rbs_physics_muted")
            and not has_bake(scene) and not world.point_cache.use_external
            and _exclusive_bullet_world(scene, arm)):
        world.enabled = True
    if world and world.enabled:
        _sync_bullet_drape(scene)
        return True
    return False


def _bullet_bake_error(scene, arm):
    world = scene.rigidbody_world
    if not world or not world.collection:
        return "当前场景没有可模拟的刚体，请先生成刚体链"
    if world.point_cache.use_external:
        return "当前刚体世界使用外部缓存，请先切回本地缓存"
    if world.time_scale <= 0:
        return "刚体世界的速度为 0，请先在场景属性中调高速度"
    if not world.enabled and not (arm and _exclusive_bullet_world(scene, arm)):
        return "刚体世界已停用且不专属于当前骨架，请先在场景属性中启用刚体世界"
    for obj in world.collection.all_objects:
        rb = obj.rigid_body
        if not rb or rb.type != "ACTIVE" or not rb.enabled:
            continue
        if arm:
            if (obj.get("rbs_generated") and obj.get("rbs_kind") == "BODY"
                    and obj.get("rbs_armature") == arm.name):
                return ""
        elif not rb.kinematic or (obj.get("rbs_generated") and obj.get("rbs_kind") == "BODY"):
            return ""
    return "当前骨架没有启用的动态刚体，请检查刚体链和刚体世界集合" if arm else "刚体世界没有启用的动态刚体"


def _release_chain_cache(context, arm, ranges):
    """Release only the cache for the cleared bake. Never free another rig's simulation."""
    scene = context.scene
    cache = bake_cache_info(context)
    if not cache or (cache["frame_start"], cache["frame_end"]) not in ranges:
        return False
    if cache["is_gpu"]:
        if cache["armature"] != arm:
            return False
        gpu_cache.delete_bake(scene)
    else:
        point_cache = _rigid_body_cache_point_cache(scene)
        if getattr(point_cache, "use_external", False) or not _exclusive_bullet_world(scene, arm):
            return False
        result = _free_rigidbody_cache(context, point_cache)
        if "FINISHED" not in result or _rigid_body_cache_is_baked(scene):
            raise RuntimeError("刚体缓存仍被占用，请先检查缓存状态")
        segments.forget_bullet(scene)
    return True


def cache_written(scene, arm, cache):
    """Only a cache whose output is already written may be replaced automatically."""
    if not cache or not arm or not cache["on_target"] or not segments.binding_matches(scene, arm):
        return False
    if not cache["is_gpu"]:
        marker = scene.rbs_settings.get(segments.BULLET_OUTPUT)
        if marker and marker.get("arm") != arm:
            return False
    return (cache["frame_start"], cache["frame_end"]) in segments.written_ranges(scene, arm)


def _bake_bullet_segment(context, point_cache):
    """Warm the current shot, then expose only its requested output interval."""
    from .chain import _chain_pose_targets, _chain_simulation_drivers, _reset_chain_proxies
    from .unity_bridge import resolve_target_armature

    scene = context.scene
    settings = scene.rbs_settings
    arm = resolve_target_armature(context)
    previous = bool(segments.written_ranges(scene, arm))
    start, end = segments.requested(settings)
    first = max(BAKE_FRAME_MIN, start - int(settings.bake_preroll_frames))
    parked = int(scene.frame_current), scene.frame_subframe
    segments.forget_bullet(scene)
    point_cache.frame_start = first
    point_cache.frame_end = end
    world = scene.rigidbody_world
    try:
        with segments.simulation_inputs(scene, arm, start, settle=first < start):
            if arm and (previous or first < start):
                bodies, roots, helpers = _chain_pose_targets(scene, arm)
                if bodies:
                    # Start from the new shot's evaluated rig. No body transform
                    # or velocity should come from the previous shot's cache.
                    drivers = [con for _, con in _chain_simulation_drivers(arm, bodies + roots)
                               if not con.mute]
                    enabled = world.enabled
                    with _suspend_follow_handlers():
                        try:
                            world.enabled = False
                            for con in drivers:
                                con.mute = True
                            scene.frame_set(start)
                            context.view_layer.update()
                            _reset_chain_proxies(scene, arm, bodies, roots, helpers)
                            scene.frame_set(first)
                            context.view_layer.update()
                        finally:
                            for con in drivers:
                                con.mute = False
                            world.enabled = enabled
            # Prime Bullet at the first chronological frame, even after a
            # skipped live preview or when returning from a paused GPU world.
            scene.frame_set(first)
            context.view_layer.update()
            result = _bake_rigidbody_cache(context, point_cache)
        if "FINISHED" in result and point_cache.is_baked and not _empty_bullet_cache(point_cache):
            marker = {"start": start, "end": end, "from": first, "previous": previous}
            if arm:
                marker["arm"] = arm
            settings[segments.BULLET_OUTPUT] = marker
        return result
    finally:
        if not point_cache.is_baked:
            point_cache.frame_start = start
        if previous or first != start or (scene.frame_current, scene.frame_subframe) != parked:
            _restore_bake_time(scene, *parked)


def _bake_rigidbody_cache(context, point_cache):
    override = {"point_cache": point_cache}
    if getattr(context, "scene", None) is not None:
        override["scene"] = context.scene
    with context.temp_override(**override):
        return bpy.ops.ptcache.bake(bake=True)


def _timed_probe_bake(context, point_cache, frame_start, probe_end):
    """Free the bake, then bake ``frame_start..probe_end``; return (seconds, frames).

    The cache is freed first on purpose.  Blender reuses an already baked cache
    instead of simulating again, so a second timing without freeing measured
    ~0 s/frame -- which is what made the prediction read "0.00s/帧 / 0.1 秒" --
    and it is also why a bake after Delete Bake looked instant.  Freeing also
    guarantees the probe leaves no cache behind for the real bake to reuse.
    """
    count = max(int(probe_end) - frame_start + 1, 1)
    elapsed = 0.0
    result = {"CANCELLED"}
    try:
        # The first timed slice leaves a baked, read-only point cache. Free
        # it *before* resizing for the next slice. Keep the UI range untouched.
        _free_rigidbody_cache(context, point_cache)
        if point_cache.is_baked:
            return None, count
        point_cache.frame_end = probe_end
        # A fractional playhead can leave Bullet with zero integer samples.
        # Start each slice exactly like the real bake, on an integer frame.
        context.scene.frame_set(frame_start)
        context.view_layer.update()
        started = time.perf_counter()
        result = _bake_rigidbody_cache(context, point_cache)
        elapsed = time.perf_counter() - started
        if count > 1 and (not point_cache.is_baked or _empty_bullet_cache(point_cache)):
            result = {"CANCELLED"}
    except RuntimeError:
        pass
    if "CANCELLED" in result:
        return None, count
    return elapsed, count


def _probe_bake_cost(context, point_cache, frame_start, frame_end, samples):
    """Predict ``(setup_seconds, seconds_per_frame)`` for the real bake.

    Blender exposes neither progress nor timing for a bake and the point cache
    cannot be stepped from Python, so the cost is measured by baking short slices
    from scratch and timing them.  ``t(n) = setup + n * per_frame`` is solved from
    a 1-frame slice and an ``samples``-frame slice; the difference is taken over
    enough frames to stay well above timer noise, and the per-frame value falls
    back to the measured average rather than ever reporting zero.
    """
    one_seconds, _one_count = _timed_probe_bake(
        context, point_cache, frame_start, frame_start
    )
    long_end = min(frame_start + samples - 1, frame_end)
    long_seconds, long_count = _timed_probe_bake(
        context, point_cache, frame_start, long_end
    )
    if long_seconds is None:
        return None
    per_frame = 0.0
    if one_seconds is not None and long_count > 1:
        per_frame = max((long_seconds - one_seconds) / (long_count - 1), 0.0)
    if per_frame <= 0.0:
        per_frame = long_seconds / long_count
    setup = max((one_seconds or 0.0) - per_frame, 0.0)
    return setup, per_frame


def _probe_samples(frames):
    """How many frames the estimate slices over: the promised 5-10."""
    if frames <= PROBE_MIN_SAMPLES:
        return max(frames, 1)
    return max(PROBE_MIN_SAMPLES, min(PROBE_MAX_SAMPLES, frames // 10))


def bake_estimate_signature(context) -> str:
    """Identify the current target and solver settings for the shared panel."""
    from .unity_bridge import resolve_target_armature

    scene = context.scene
    settings = getattr(scene, "rbs_settings", None)
    if settings is None:
        return ""
    arm = resolve_target_armature(context)
    rig = arm.session_uid if arm is not None else None
    if not _gpu_mode(scene):
        cache = _rigid_body_cache_point_cache(scene)
        if cache is None:
            return ""
        return repr(("BULLET_CPU", rig, _bake_estimate_signature(
            scene, cache.frame_start, cache.frame_end,
        )))
    start, end = settings.bake_frame_start, settings.bake_frame_end
    return repr((
        "XPBD_GPU", rig, _bake_estimate_signature(scene, start, end),
        scene.render.fps, scene.render.fps_base, segments.shot_ranges(scene),
        settings.bake_preroll_frames, settings.gpu_quality_preset,
        settings.gpu_substeps, settings.gpu_constraint_iters, settings.gpu_joint_damping,
        settings.gpu_body_collisions, settings.gpu_lin_stiff_scale,
        settings.gpu_ang_stiff_scale, settings.gpu_damping_scale,
        settings.gpu_inertia_inflation,
    ))


def _store_estimate(
    scene, settings, frame_start, frame_end, setup, per_frame, context=None
):
    """Write the prediction onto the scene so the sidebar can show it."""
    frames = max(int(frame_end) - int(frame_start) + 1, 1)
    total = setup + per_frame * frames
    finish = datetime.now() + timedelta(seconds=total)
    settings.bake_frame_seconds = per_frame
    settings.bake_estimate_frames = frames
    settings.bake_estimate_signature = (
        bake_estimate_signature(context) if context is not None
        else _bake_estimate_signature(scene, frame_start, frame_end)
    )
    settings.bake_estimate_text = (
        f"{_format_duration(total, context).replace(' ', '')} → "
        f"{finish.strftime('%H:%M:%S')}"
        if per_frame > 0.0
        else ""
    )
    return total, finish


class AYARBS_OT_estimate_bake_cache(bpy.types.Operator):
    """Measure the bake speed and show the prediction in the sidebar.

    This is a separate step on purpose: a sidebar can only be redrawn once the
    operator returns, so an estimate measured inside the Bake operator would
    never be visible before the (blocking) bake is over.
    """

    bl_idname = "rbs.estimate_bake"
    bl_label = "预估烘焙耗时"
    bl_description = (
        "先预烘焙 5-10 帧测速，把「每秒约多少帧、预计总耗时、预计结束时间」显示到面板上，"
        "然后你再点「烘焙」按起始帧/结束帧正式烘焙；预烘焙的结果会被清除、不留缓存"
    )
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        scene = context.scene
        settings = getattr(scene, "rbs_settings", None)
        if (settings is None or has_bake(scene) or settings.frames_bake_running
                or _simulation_callbacks_suspended() or _rigid_body_cache_is_baking(scene)):
            return False
        if _gpu_mode(scene):
            from .unity_bridge import resolve_target_armature
            return resolve_target_armature(context) is not None
        return _rigid_body_cache_point_cache(scene) is not None

    def execute(self, context):
        scene = context.scene
        settings = getattr(scene, "rbs_settings", None)
        world = getattr(scene, "rigidbody_world", None)
        if not self.poll(context):
            return {"CANCELLED"}

        gpu_mode = _gpu_mode(scene)
        if gpu_mode:
            frame_start, frame_end = settings.bake_frame_start, settings.bake_frame_end
        else:
            _apply_bake_frame_range(settings, context)
            _apply_bake_iteration_settings(settings, context)
            from .unity_bridge import resolve_target_armature
            arm = resolve_target_armature(context)
            error = _bullet_bake_error(scene, arm)
            if error or not _resume_bullet_world(scene, arm):
                self.report({"WARNING"}, error or "刚体世界已停用，请先恢复物理驱动")
                return {"CANCELLED"}
            _normalize_rigid_body_animation(objects=world.collection.all_objects)
            context.view_layer.update()
            point_cache = world.point_cache
            frame_start, frame_end = int(point_cache.frame_start), int(point_cache.frame_end)
        if frame_end < frame_start:
            self.report({"ERROR"}, "刚体缓存帧范围无效，请先设置结束帧")
            return {"CANCELLED"}
        frames = frame_end - frame_start + 1

        samples = _probe_samples(frames)
        error = ""
        if gpu_mode:
            from .gpu_solver import probe_gpu_bake_cost
            from .unity_bridge import resolve_target_armature
            try:
                measured = probe_gpu_bake_cost(
                    context, resolve_target_armature(context), frame_start,
                    frame_start + samples - 1, settings.bake_preroll_frames,
                )
            except Exception as exc:
                measured = None
                error = f"：{exc}"
        else:
            parked = scene.frame_current, scene.frame_subframe
            try:
                measured = _probe_bake_cost(
                    context, point_cache, frame_start, frame_end, samples
                )
            finally:
                try:
                    _free_rigidbody_cache(context, point_cache)
                except RuntimeError:
                    pass
                if not point_cache.is_baked:
                    point_cache.frame_end = frame_end
                _restore_bake_time(scene, *parked)
            if point_cache.is_baked:
                measured = None
                error = "，请先释放本次测速缓存"
        if not measured:
            settings.bake_estimate_text = ""
            settings.bake_estimate_frames = 0
            settings.bake_estimate_signature = ""
            settings.bake_frame_seconds = 0.0
            self.report({"ERROR"}, "预烘焙测速失败" + error)
            return {"CANCELLED"}

        setup, per_frame = measured
        total, finish = _store_estimate(
            scene, settings, frame_start, frame_end, setup, per_frame, context
        )
        fps = 1.0 / per_frame if per_frame > 0.0 else 0.0
        verbose = (
            f"预烘焙 {samples} 帧测速：约 {fps:.1f} 帧/秒"
            f"（{per_frame:.3f} 秒/帧，固定开销 {setup:.2f} 秒）"
            f"→ {frames} 帧预计总耗时 {_format_duration(total, context)}，"
            f"预计 {finish.strftime('%H:%M:%S')} 完成（已清除预烘焙结果）"
        )
        print("RBS bake estimate: " + verbose)
        self.report({"INFO"}, verbose)
        return {"FINISHED"}


class AYARBS_OT_bake_rigid_body_cache(bpy.types.Operator):
    bl_idname = "rbs.bake_cache"
    bl_label = "烘焙刚体缓存"
    bl_description = (
        "按当前后端和帧范围同步烘焙，完成后可播放或拖动时间轴预览，不写入关键帧。"
        "CPU 使用场景刚体点缓存，GPU 缓存当前骨架的逐帧姿态"
    )
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return context.scene is not None

    def execute(self, context):
        scene = context.scene
        if _simulation_callbacks_suspended() or _rigid_body_cache_is_baking(scene):
            self.report({"WARNING"}, "刚体缓存正在烘焙中，请等待完成")
            return {"CANCELLED"}
        settings = getattr(scene, "rbs_settings", None)
        if settings is not None and settings.frames_bake_running:
            self.report({"WARNING"}, "正在写入关键帧，请先等待完成或停止")
            return {"CANCELLED"}
        from .unity_bridge import resolve_target_armature
        arm = resolve_target_armature(context)
        if segments.missing_action(scene, arm):
            segments.detach_missing_actions(scene)
        error = segments.append_error(scene, arm, segments.requested(settings))
        if error:
            self.report({"WARNING"}, error)
            return {"CANCELLED"}
        if arm and arm.get("rbs_physics_muted"):
            self.report({"WARNING"}, "请先恢复当前骨架的物理驱动")
            return {"CANCELLED"}
        if not _gpu_mode(scene):
            error = _bullet_bake_error(scene, arm)
            if error:
                self.report({"WARNING"}, error)
                return {"CANCELLED"}
        if has_bake(scene):
            try:
                if (not cache_written(scene, arm, bake_cache_info(context))
                        or not _release_chain_cache(context, arm, segments.written_ranges(scene, arm))):
                    self.report({"WARNING"}, "请先写入或删除已有缓存，已写入的分段会保留")
                    return {"CANCELLED"}
            except RuntimeError as exc:
                self.report({"WARNING"}, str(exc))
                return {"CANCELLED"}
        segments.forget_bullet(scene)
        if _gpu_mode(scene):
            return _bake_xpbd_cache(self, context)
        world = scene.rigidbody_world
        if not _resume_bullet_world(scene, arm):
            self.report({"WARNING"}, "刚体世界已停用，请先恢复物理驱动")
            return {"CANCELLED"}

        # The panel is the single source of truth: the cache frame range and the
        # two iteration values are written to the very settings Blender's own
        # Bake reads, so both bakes cover the same frames with the same solver.
        if settings is not None:
            _apply_bake_frame_range(settings, context)
            _apply_bake_iteration_settings(settings, context)

        # A body left on "Animated" is baked as a static input, so the cached
        # chain would come out frozen.  Normalize everything before the bake.
        released, reasserted = _normalize_rigid_body_animation(objects=world.collection.all_objects)
        if released or reasserted:
            self.report(
                {"INFO"},
                f"烘焙前已校正动画选项：{released} 个刚体代理关闭，"
                f"{reasserted} 个被动刚体保持勾选",
            )

        point_cache = world.point_cache
        frame_start = int(point_cache.frame_start)
        frame_end = int(point_cache.frame_end)
        if frame_end < frame_start:
            self.report({"ERROR"}, "刚体缓存帧范围无效，请先设置结束帧")
            return {"CANCELLED"}
        frames = frame_end - frame_start + 1
        if frames > LONG_BAKE_WARN_FRAMES:
            predicted = ""
            if (
                settings is not None
                and settings.bake_estimate_signature
                == bake_estimate_signature(context)
            ):
                total = settings.bake_frame_seconds * frames
                if total > 0.0:
                    predicted = f"，按上次预估约 {_format_duration(total, context)}"
            self.report(
                {"WARNING"},
                f"即将烘焙 {frames} 帧{predicted}：同步烘焙期间界面无响应，"
                "可先用「预估耗时」了解时长（逐帧进度见系统控制台）",
            )

        detail = (
            f"第 {frame_start}-{frame_end} 帧（每帧步数 {world.substeps_per_frame}，"
            f"求解器迭代次数 {world.solver_iterations}）"
        )

        # A probe is run only when the user explicitly requests an estimate.
        # Clear any probe cache before simulating the complete range from scratch.
        try:
            _free_rigidbody_cache(context, point_cache)
        except RuntimeError:
            pass

        workspace = getattr(context, "workspace", None)
        set_status = getattr(workspace, "status_text_set", None)
        if callable(set_status):
            status = f"正在烘焙刚体缓存 {detail} …"
            if (settings is not None and settings.bake_estimate_text
                    and settings.bake_estimate_signature == bake_estimate_signature(context)):
                status = f"{status}｜{settings.bake_estimate_text}"
            try:
                set_status(status)
            except (RuntimeError, TypeError):
                set_status = None
        bake_started = time.perf_counter()
        try:
            result = _bake_bullet_segment(context, point_cache)
        finally:
            elapsed_total = time.perf_counter() - bake_started
            if callable(set_status):
                try:
                    # Blender 5.2 exposes status_text_set only; None clears it.
                    set_status(None)
                except (RuntimeError, TypeError):
                    pass

        if ("FINISHED" not in result or not point_cache.is_baked or _empty_bullet_cache(point_cache)):
            if point_cache.is_baked:
                _free_rigidbody_cache(context, point_cache)
            segments.forget_bullet(scene)
            _apply_bake_frame_range(settings, context)
            self.report({"WARNING"}, "Bullet 没有生成可用的刚体缓存，请检查刚体世界和烘焙范围")
            return {"CANCELLED"}
        actual = f"实际耗时 {_format_duration(elapsed_total, context)}"
        print(f"RBS bake finished: {detail}, {actual}")
        self.report({"INFO"}, f"已烘焙{detail}，{actual}")
        return {"FINISHED"}


class AYARBS_OT_delete_bake(bpy.types.Operator):
    bl_idname = "rbs.delete_bake"
    bl_label = "删除烘焙"
    bl_description = (
        "删除 CPU 和 GPU 共用的烘焙缓存，保留已经写入的关键帧"
    )
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        scene = context.scene
        return scene is not None and (gpu_cache.has_bake(scene) or scene.rigidbody_world is not None)

    def execute(self, context):
        scene = context.scene
        if _rigid_body_cache_is_baking(scene):
            self.report({"WARNING"}, "刚体缓存正在烘焙中，完成后才能删除烘焙")
            return {"CANCELLED"}
        if scene.rbs_settings.frames_bake_running:
            self.report({"WARNING"}, "正在写入关键帧，请先等待完成或停止")
            return {"CANCELLED"}
        from .gpu_solver import on_solver_backend_updated
        if gpu_cache.has_bake(scene):
            gpu_cache.delete_bake(scene)
            on_solver_backend_updated(scene.rbs_settings, context)
            self.report({"INFO"}, _ui_text(context, "已删除共享缓存，关键帧不变", "Shared bake deleted. Keyframes unchanged."))
            return {"FINISHED"}
        world = scene.rigidbody_world
        point_cache = getattr(world, "point_cache", None)
        if point_cache is None:
            self.report({"WARNING"}, "当前刚体世界没有点缓存")
            return {"CANCELLED"}
        was_baked = bool(getattr(point_cache, "is_baked", False))
        if not was_baked:
            self.report({"INFO"}, _ui_text(context, "当前场景没有已烘焙的缓存", "No baked cache in this scene"))
            return {"CANCELLED"}

        try:
            result = _free_rigidbody_cache(context, point_cache)
        except RuntimeError as exc:
            self.report({"ERROR"}, f"删除烘焙失败：{exc}")
            return {"CANCELLED"}

        if "FINISHED" not in result:
            self.report({"ERROR"}, "删除烘焙未完成")
            return {"CANCELLED"}

        segments.forget_bullet(scene)
        _apply_bake_frame_range(scene.rbs_settings, context)
        on_solver_backend_updated(scene.rbs_settings, context)
        self.report({"INFO"}, _ui_text(context, "已删除共享缓存，关键帧不变", "Shared bake deleted. Keyframes unchanged."))
        return {"FINISHED"}


class AYARBS_OT_sync_scene_frame_range(bpy.types.Operator):
    bl_idname = "rbs.sync_scene_frame_range"
    bl_label = "同步场景帧范围"
    bl_description = "同步时间轴起止帧作为本段写入范围，预热只参与模拟，不写入关键帧"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.scene is not None and hasattr(context.scene, "rbs_settings")

    def execute(self, context):
        scene = context.scene
        settings = scene.rbs_settings
        preroll = int(getattr(settings, "bake_preroll_frames", 0))
        start = max(BAKE_FRAME_MIN, int(scene.frame_start))
        end = max(start, min(BAKE_FRAME_MAX, int(scene.frame_end)))
        settings.bake_frame_start = start
        settings.bake_frame_end = end
        _apply_bake_frame_range(settings, context)
        self.report({"INFO"}, f"已同步场景帧范围：{start}–{end}（另预热 {preroll} 帧，不写入）")
        return {"FINISHED"}
