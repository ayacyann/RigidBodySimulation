"""Rigid-body cache bake operators.

Both buttons are the same two operations as Blender's *Physics Properties >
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

import time
from datetime import datetime, timedelta

# Warn once a bake is long enough to block the interface for a while; the range
# itself is never restricted.
LONG_BAKE_WARN_FRAMES = 300
# The estimate slices over 5-10 frames, which is what the button promises.
PROBE_MIN_SAMPLES = 5
PROBE_MAX_SAMPLES = 10


def _free_rigidbody_cache(context, point_cache):
    override = {"point_cache": point_cache}
    if getattr(context, "scene", None) is not None:
        override["scene"] = context.scene
    with context.temp_override(**override):
        return bpy.ops.ptcache.free_bake()


def _bake_rigidbody_cache(context, point_cache):
    override = {"point_cache": point_cache}
    if getattr(context, "scene", None) is not None:
        override["scene"] = context.scene
    with context.temp_override(**override):
        return bpy.ops.ptcache.bake(bake=True)


def _timed_probe_bake(context, settings, point_cache, frame_start, probe_end):
    """Free the bake, then bake ``frame_start..probe_end``; return (seconds, frames).

    The cache is freed first on purpose.  Blender reuses an already baked cache
    instead of simulating again, so a second timing without freeing measured
    ~0 s/frame -- which is what made the prediction read "0.00s/帧 / 0.1 秒" --
    and it is also why a bake after Delete Bake looked instant.  Freeing also
    guarantees the probe leaves no cache behind for the real bake to reuse.
    """
    saved_end = int(settings.bake_frame_end)
    count = max(int(probe_end) - frame_start + 1, 1)
    elapsed = 0.0
    result = {"CANCELLED"}
    try:
        settings.bake_frame_end = probe_end
        _free_rigidbody_cache(context, point_cache)
        started = time.perf_counter()
        result = _bake_rigidbody_cache(context, point_cache)
        elapsed = time.perf_counter() - started
    except RuntimeError:
        pass
    finally:
        settings.bake_frame_end = saved_end
    if "CANCELLED" in result:
        return None, count
    return elapsed, count


def _probe_bake_cost(context, settings, point_cache, frame_start, frame_end, samples):
    """Predict ``(setup_seconds, seconds_per_frame)`` for the real bake.

    Blender exposes neither progress nor timing for a bake and the point cache
    cannot be stepped from Python, so the cost is measured by baking short slices
    from scratch and timing them.  ``t(n) = setup + n * per_frame`` is solved from
    a 1-frame slice and an ``samples``-frame slice; the difference is taken over
    enough frames to stay well above timer noise, and the per-frame value falls
    back to the measured average rather than ever reporting zero.
    """
    one_seconds, _one_count = _timed_probe_bake(
        context, settings, point_cache, frame_start, frame_start
    )
    long_end = min(frame_start + samples - 1, frame_end)
    long_seconds, long_count = _timed_probe_bake(
        context, settings, point_cache, frame_start, long_end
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


def _store_estimate(
    scene, settings, frame_start, frame_end, setup, per_frame, context=None
):
    """Write the prediction onto the scene so the sidebar can show it."""
    frames = max(int(frame_end) - int(frame_start) + 1, 1)
    total = setup + per_frame * frames
    finish = datetime.now() + timedelta(seconds=total)
    settings.bake_frame_seconds = per_frame
    settings.bake_estimate_frames = frames
    settings.bake_estimate_signature = _bake_estimate_signature(
        scene, frame_start, frame_end
    )
    settings.bake_estimate_text = (
        f"{_format_duration(total, context).replace(' ', '')} → "
        f"{finish.strftime('%H:%M:%S')}"
        if per_frame > 0.0
        else ""
    )
    return total, finish


def _measure_and_store_estimate(
    context, scene, settings, point_cache, frame_start, frame_end
):
    """Time 5-10 baked frames, store the prediction and return its report text."""
    frames = max(int(frame_end) - int(frame_start) + 1, 1)
    samples = _probe_samples(frames)
    measured = _probe_bake_cost(
        context, settings, point_cache, frame_start, frame_end, samples
    )
    if not measured:
        return ""
    setup, per_frame = measured
    total, finish = _store_estimate(
        scene, settings, frame_start, frame_end, setup, per_frame, context
    )
    fps = 1.0 / per_frame if per_frame > 0.0 else 0.0
    verbose = (
        f"预烘焙 {samples} 帧测速：约 {fps:.1f} 帧/秒"
        f"（{per_frame:.3f} 秒/帧，固定开销 {setup:.2f} 秒）"
        f"→ {frames} 帧预计总耗时 {_format_duration(total)}，"
        f"预计 {finish.strftime('%H:%M:%S')} 完成"
    )
    print("RBS bake estimate: " + verbose)
    return verbose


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
        return scene is not None and getattr(scene, "rigidbody_world", None) is not None

    def execute(self, context):
        scene = context.scene
        settings = getattr(scene, "rbs_settings", None)
        world = getattr(scene, "rigidbody_world", None)
        if settings is None or world is None or getattr(world, "point_cache", None) is None:
            self.report({"ERROR"}, "当前场景没有刚体世界，无法预估")
            return {"CANCELLED"}

        _apply_bake_frame_range(settings, context)
        _apply_bake_iteration_settings(settings, context)
        _normalize_rigid_body_animation()

        point_cache = world.point_cache
        frame_start = int(point_cache.frame_start)
        frame_end = int(point_cache.frame_end)
        if frame_end < frame_start:
            self.report({"ERROR"}, "刚体缓存帧范围无效，请先设置结束帧")
            return {"CANCELLED"}
        frames = frame_end - frame_start + 1

        samples = _probe_samples(frames)
        measured = _probe_bake_cost(
            context, settings, point_cache, frame_start, frame_end, samples
        )
        # Leave the rigid-body cache clear after timing the probe slices.
        try:
            _free_rigidbody_cache(context, point_cache)
        except RuntimeError:
            pass
        if not measured:
            settings.bake_estimate_text = ""
            settings.bake_estimate_frames = 0
            settings.bake_estimate_signature = ""
            self.report({"ERROR"}, "预烘焙测速失败")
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
        "按面板中的起始帧/结束帧烘焙刚体缓存，与 Blender 自带刚体烘焙使用同一个"
        "算子、同一个帧范围、同一套求解设置。在插件自己的主线程上同步执行，"
        "因此烘焙期间锚点、根跟随目标与 IK 辅助物会照常跟随（这正是烘焙结果与"
        "直接播放一致的原因）；代价是烘焙期间界面无响应，逐帧进度打印在系统控制台"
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
        world = _rigid_body_world_for_bake(scene, create=True)
        if world is None or getattr(world, "point_cache", None) is None:
            self.report({"ERROR"}, "无法创建刚体世界，烘焙已取消")
            return {"CANCELLED"}

        # The panel is the single source of truth: the cache frame range and the
        # two iteration values are written to the very settings Blender's own
        # Bake reads, so both bakes cover the same frames with the same solver.
        if settings is not None:
            _apply_bake_frame_range(settings, context)
            _apply_bake_iteration_settings(settings, context)

        # A body left on "Animated" is baked as a static input, so the cached
        # chain would come out frozen.  Normalize everything before the bake.
        released, reasserted = _normalize_rigid_body_animation()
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
                == _bake_estimate_signature(scene, frame_start, frame_end, world)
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
            if settings is not None and settings.bake_estimate_text:
                status = f"{status}｜{settings.bake_estimate_text}"
            try:
                set_status(status)
            except (RuntimeError, TypeError):
                set_status = None
        bake_started = time.perf_counter()
        try:
            result = _bake_rigidbody_cache(context, point_cache)
        finally:
            elapsed_total = time.perf_counter() - bake_started
            if callable(set_status):
                try:
                    # Blender 5.2 exposes status_text_set only; None clears it.
                    set_status(None)
                except (RuntimeError, TypeError):
                    pass

        if "CANCELLED" in result:
            self.report({"ERROR"}, "烘焙未开始")
            return {"CANCELLED"}
        if not bool(getattr(point_cache, "is_baked", False)):
            self.report(
                {"WARNING"},
                "烘焙已执行，但刚体缓存仍为空：该刚体世界可能没有任何刚体",
            )
            return {"FINISHED"}
        actual = f"实际耗时 {_format_duration(elapsed_total, context)}"
        print(f"RBS bake finished: {detail}, {actual}")
        self.report({"INFO"}, f"已烘焙{detail}，{actual}")
        return {"FINISHED"}


class AYARBS_OT_delete_bake(bpy.types.Operator):
    bl_idname = "rbs.delete_bake"
    bl_label = "删除烘焙"
    bl_description = (
        "删除当前场景的刚体缓存烘焙结果，让刚体重新按实时模拟求值，"
        "等价于 Blender 自带的删除烘焙；删除后插件的跟随回调立即恢复工作"
    )
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        scene = context.scene
        return scene is not None and getattr(scene, "rigidbody_world", None) is not None

    def execute(self, context):
        scene = context.scene
        if _rigid_body_cache_is_baking(scene):
            self.report({"WARNING"}, "刚体缓存正在烘焙中，完成后才能删除烘焙")
            return {"CANCELLED"}
        world = scene.rigidbody_world
        point_cache = getattr(world, "point_cache", None)
        if point_cache is None:
            self.report({"WARNING"}, "当前刚体世界没有点缓存")
            return {"CANCELLED"}
        was_baked = bool(getattr(point_cache, "is_baked", False))

        try:
            result = _free_rigidbody_cache(context, point_cache)
        except RuntimeError as exc:
            self.report({"ERROR"}, f"删除烘焙失败：{exc}")
            return {"CANCELLED"}

        if "FINISHED" not in result:
            self.report({"ERROR"}, "删除烘焙未完成")
            return {"CANCELLED"}

        if was_baked:
            self.report({"INFO"}, "已删除刚体缓存烘焙")
        else:
            self.report({"INFO"}, "刚体缓存当前没有烘焙结果")
        return {"FINISHED"}


class AYARBS_OT_sync_scene_frame_range(bpy.types.Operator):
    bl_idname = "rbs.sync_scene_frame_range"
    bl_label = "同步场景帧范围"
    bl_description = (
        "Copy scene start/end frames into the rigid-body cache range, "
        "subtracting preroll frames (supports negative start frames)"
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.scene is not None and hasattr(context.scene, "rbs_settings")

    def execute(self, context):
        scene = context.scene
        settings = scene.rbs_settings
        preroll = int(getattr(settings, "bake_preroll_frames", 0))
        start = max(BAKE_FRAME_MIN, int(scene.frame_start) - preroll)
        end = max(start, min(BAKE_FRAME_MAX, int(scene.frame_end)))
        settings.bake_frame_start = start
        settings.bake_frame_end = end
        _apply_bake_frame_range(settings, context)
        self.report({"INFO"}, f"已同步场景帧范围：{start}–{end}（含 {preroll} 帧预热）")
        return {"FINISHED"}
