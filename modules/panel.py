"""Sidebar layout for Rigid Body Simulation v1.3.1.

High-cohesion, low-coupling workflow architecture (1 root + 7 child panels):
  - Root (`AYARBS_PT_panel`): Live status summary, 1-click Bullet/GPU backend
    selector, compact viewport toolbar (proxies / colliders / subsurf), and
    GPU frame-timing readout.
  - 0. `AYARBS_PT_solver`        ("Solver & Preview")         — backend-adaptive
  - 1. `AYARBS_PT_chain`         ("Rigid-Body Bone Chain")    — presets/params/layers
  - 2. `AYARBS_PT_colliders`     ("Bone Colliders")           — passive bone shapes
  - 3. `AYARBS_PT_rig_tools`     ("Auxiliary Rig Constraints")— damped follow, IK, rot transfer
  - 4. `AYARBS_PT_bake`          ("Bake & Keyframes")         — one layout for both solvers
  - 5. `AYARBS_PT_unity_bridge`  ("Unity GPU Bridge")         — grouped export & validation
  - 6. `AYARBS_PT_remove_all`    ("Cleanup & Delete")         — isolated danger zone

Sub-panel headers use English keys translated via ``bpy.app.translations`` so
both Chinese and English Blender UIs stay consistent. Summary stats and bound
subsurf modifier lookups remain cached inside ``core`` / ``chain`` so 3D View
redraws never trigger per-frame full-scene scans.
"""

from . import bake as bake_ops, segments
from .bake import bake_cache_info, has_bake
from .chain import _bound_subsurf_modifiers, _has_bound_applicable_modifiers
from .core import *
from .selection_sync import (
    get_mixed_collision_bits,
    is_field_mixed,
    schedule_selection_sync_if_needed,
)

_PANEL_CATEGORY = "刚体模拟"


class _RbsChildPanel:
    """Shared sidebar registration attributes for all child sub-panels."""

    bl_parent_id = "AYARBS_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = _PANEL_CATEGORY


# ---------------------------------------------------------------------------
# Reusable low-coupling UI section helpers
# ---------------------------------------------------------------------------

def _draw_disclosure_box(parent, settings, prop_name, label, right_prop=None, right_text=None):
    """Draw a boxed collapsible section and return ``(box, is_open)``."""
    is_open = bool(getattr(settings, prop_name, False))
    box = parent.box()
    hdr = box.row(align=True)
    hdr.prop(
        settings,
        prop_name,
        text=label,
        icon="TRIA_DOWN" if is_open else "TRIA_RIGHT",
        emboss=False,
    )
    if right_text:
        sub = hdr.row(align=True)
        sub.alignment = "RIGHT"
        sub.label(text=right_text)
    if right_prop:
        if is_field_mixed(right_prop):
            sub = hdr.row(align=True)
            sub.alignment = "RIGHT"
            sub.scale_x = 0.65
            op = sub.operator("rbs.resolve_mixed_param", text="-")
            op.prop_name = right_prop
        else:
            hdr.prop(settings, right_prop, text="")
    return box, is_open


def _draw_sync_prop(layout, context, settings, prop_name, text="", is_bool=False, **kwargs):
    """Draw a property normally, or as a clickable ``-`` button while mixed."""
    if not is_field_mixed(prop_name):
        layout.prop(settings, prop_name, text=text, **kwargs)
        return
    if prop_name == "collider_shape":
        layout.prop(settings, "ui_collider_shape_mixed", text=text)
        return
    label = f"{text}: -" if text else "-"
    if is_bool:
        op = layout.operator("rbs.resolve_mixed_param", text=label, icon="REMOVE" if text else "NONE")
    else:
        op = layout.operator("rbs.resolve_mixed_param", text=label)
    op.prop_name = prop_name


def _draw_viewport_toolbar(parent, context, arm, settings, xpbd_active):
    """Compact viewport display & preview-optimization bar."""
    auto_hidden = xpbd_active and bool(getattr(settings, "gpu_auto_hide_proxies", True))
    proxies_shown = bool(settings.bodies_visible) and not auto_hidden
    subsurf_mods = _bound_subsurf_modifiers(arm)
    subsurf_optimized = bool(subsurf_mods) and all(
        not mod.use_limit_surface for _mesh, mod in subsurf_mods
    )
    has_applicable = _has_bound_applicable_modifiers(arm)

    col = parent.column(align=True)
    row1 = col.row(align=True)
    row1.operator(
        "rbs.toggle_body_proxies",
        text=_ui_text(context, "代理", "Proxies"),
        icon="HIDE_OFF" if proxies_shown else "HIDE_ON",
        depress=proxies_shown,
    )
    row1.operator(
        "rbs.toggle_colliders",
        text=_ui_text(context, "碰撞体", "Colliders"),
        icon="HIDE_OFF" if settings.colliders_visible else "HIDE_ON",
        depress=bool(settings.colliders_visible),
    )
    lines_on = bool(getattr(settings, "show_distance_limit_lines", True))
    row1.prop(
        settings,
        "show_distance_limit_lines",
        text=_ui_text(context, "连线", "Lines"),
        icon="HIDE_OFF" if lines_on else "HIDE_ON",
        toggle=True,
    )

    row2 = col.row(align=True)
    opt_sub = row2.row(align=True)
    opt_sub.enabled = bool(subsurf_mods)
    opt_sub.operator(
        "rbs.optimize_baked_preview",
        text=_ui_text(context, "优化细分", "Subsurf"),
        icon="MOD_SUBSURF",
        depress=subsurf_optimized,
    )
    app_sub = row2.row(align=True)
    app_sub.enabled = bool(has_applicable)
    app_sub.operator(
        "rbs.apply_mesh_modifiers",
        text=_ui_text(context, "应用修改器", "Apply Mods"),
        icon="MODIFIER_ON",
    )


def _cache_label(cache):
    return {"BULLET_CPU": "CPU", "XPBD_GPU": "GPU", "NUMPY_CPU": "XPBD (NumPy)"}[cache["backend"]]


def _draw_bullet_solver_section(layout, context, settings):
    """Bullet (CPU) solver parameters and reset action."""
    col = layout.column(align=True)
    col.label(text=_ui_text(context, "Bullet (CPU) 求解精度", "Bullet (CPU) Precision"), icon="PHYSICS")
    it_row = col.row(align=True)
    it_row.prop(settings, "bake_substeps_per_frame", text=_ui_text(context, "每帧步数", "Substeps"))
    it_row.prop(settings, "bake_solver_iterations", text=_ui_text(context, "求解迭代", "Iters"))

    col.separator(factor=0.5)
    world = getattr(context.scene, "rigidbody_world", None)
    is_baked = has_bake(context.scene)
    it_row.enabled = not is_baked
    drape = col.row(align=True)
    drape.enabled = not is_baked and not settings.frames_bake_running
    drape.prop(settings, "bullet_natural_drape", text=_ui_text(context, "CPU 自然垂落", "Natural drape (CPU)"))
    status_row = col.row(align=True)
    if is_baked:
        status_row.label(text=_ui_text(context, "共享缓存已烘焙", "Shared cache baked"), icon="CHECKMARK")
    elif world is None:
        status_row.label(text=_ui_text(context, "尚未创建刚体世界", "No rigid-body world"), icon="INFO")
    elif not world.enabled:
        status_row.prop(world, "enabled", text=_ui_text(context, "启用刚体世界", "Enable rigid-body world"),
                        icon="PLAY", toggle=True)
    else:
        status_row.label(text=_ui_text(context, "逐帧模拟（未烘焙）", "Live solve (every frame)"), icon="PLAY")
    reset = status_row.row(align=True)
    reset.enabled = not is_baked
    reset.operator(
        "rbs.reset_body_positions",
        text=_ui_text(context, "重置位置", "Reset"),
        icon="FILE_REFRESH",
    )


def _draw_gpu_solver_section(layout, context, settings):
    """XPBD (GPU) live preview controls and collapsible Unity calibration."""
    cached = has_bake(context.scene)
    col = layout.column(align=True)
    col.prop(settings, "gpu_quality_preset", text=_ui_text(context, "质量预设", "Preset"))
    if settings.gpu_quality_preset == "CUSTOM":
        sub_row = col.row(align=True)
        sub_row.prop(settings, "gpu_substeps", text=_ui_text(context, "子步", "Substeps"))
        sub_row.prop(settings, "gpu_constraint_iters", text=_ui_text(context, "迭代", "Iters"))
        col.prop(settings, "gpu_joint_damping", text=_ui_text(context, "关节速度阻尼", "Joint Damp"))

    col.prop(settings, "gpu_preview_mode", text=_ui_text(context, "预览模式", "Preview"))
    col.prop(settings, "gpu_pose_smoothing", text=_ui_text(context, "平滑滤波", "Smoothing"), slider=True)

    flags_row = col.row(align=True)
    flags_row.prop(settings, "gpu_live_drag", text=_ui_text(context, "拖拽甩动", "Live Drag"), toggle=True)
    flags_row.prop(settings, "gpu_auto_hide_proxies", text=_ui_text(context, "藏代理", "Auto-Hide"), toggle=True)
    flags_row2 = col.row(align=True)
    flags_row2.prop(settings, "gpu_single_pass_playback", text=_ui_text(context, "单遍加速", "1-Pass"), toggle=True)
    flags_row2.prop(settings, "gpu_body_collisions", text=_ui_text(context, "动态互撞", "Body Col"), toggle=True)

    col.separator(factor=0.5)
    act_row = col.row(align=True)
    windows = segments.written_ranges(context.scene, context.object)
    act_row.enabled = not cached and not settings.frames_bake_running
    toggle = act_row.row(align=True)
    toggle.enabled = settings.gpu_preview_active or not segments.overlap(windows, segments.requested(settings))
    toggle_label = (
        _ui_text(context, "停止 GPU 预览", "Stop GPU")
        if settings.gpu_preview_active
        else _ui_text(context, "启动 GPU 预览", "Start GPU")
    )
    toggle.operator(
        "rbs.gpu_toggle_preview",
        text=toggle_label,
        icon="PAUSE" if settings.gpu_preview_active else "PLAY",
        depress=bool(settings.gpu_preview_active),
    )
    reset = act_row.row(align=True)
    reset.enabled = not segments.overlap(windows, segments.requested(settings))
    reset.operator(
        "rbs.gpu_reset_state",
        text=_ui_text(context, "重置姿态", "Reset"),
        icon="LOOP_BACK",
    )

    # Collapsible shared Unity XPBD calibration parameters
    col.separator(factor=0.5)
    cal_box, cal_open = _draw_disclosure_box(
        col,
        settings,
        "show_xpbd_calibration",
        _ui_text(context, "Unity 同源 XPBD 校准", "Shared XPBD Calibration"),
    )
    if cal_open:
        r1 = cal_box.row(align=True)
        r1.prop(settings, "gpu_lin_stiff_scale", text=_ui_text(context, "线刚度", "Lin K"))
        r1.prop(settings, "gpu_ang_stiff_scale", text=_ui_text(context, "角刚度", "Ang K"))
        r2 = cal_box.row(align=True)
        r2.prop(settings, "gpu_damping_scale", text=_ui_text(context, "阻尼", "Damp"))
        r2.prop(settings, "gpu_inertia_inflation", text=_ui_text(context, "惯性下限", "Inertia"))

    if not cached and (settings.gpu_preview_active or settings.gpu_active_backend):
        info = layout.box()
        if settings.gpu_preview_active:
            rbw = getattr(context.scene, "rigidbody_world", None)
            bullet_tag = (
                _ui_text(context, "Bullet 已暂停", "Bullet paused")
                if (rbw is None or not rbw.enabled)
                else _ui_text(context, "Bullet 仍在运行", "Bullet active")
            )
            info.label(
                text=f"{settings.gpu_active_backend} · {bullet_tag}",
                icon="SHADERFX",
            )
        else:
            info.label(
                text=_ui_text(
                    context,
                    f"待机（上次：{settings.gpu_active_backend}）",
                    f"Idle (last: {settings.gpu_active_backend})",
                ),
                icon="INFO",
            )


def _draw_chain_presets_section(parent, context, settings):
    """Compact preset selector with default-collapsed management controls."""
    box = parent.box()
    box.prop(settings, "chain_preset", text=_ui_text(context, "预设", "Preset"))
    hdr = box.row(align=True)
    is_open = bool(settings.show_preset_management)
    hdr.prop(
        settings,
        "show_preset_management",
        text=_ui_text(context, "管理 / 导入导出预设", "Manage & JSON I/O"),
        icon="TRIA_DOWN" if is_open else "TRIA_RIGHT",
        emboss=False,
    )
    if is_open:
        save_row = box.row(align=True)
        save_row.prop(settings, "chain_preset_name", text=_ui_text(context, "名称", "Name"))
        save_row.operator("rbs.add_chain_preset", text=_ui_text(context, "保存", "Save"), icon="ADD")

        manage_row = box.row(align=True)
        del_sub = manage_row.row(align=True)
        del_sub.enabled = _selected_user_preset_index(settings) >= 0
        del_sub.operator("rbs.remove_chain_preset", text=_ui_text(context, "删除", "Delete"), icon="TRASH")
        manage_row.operator("rbs.reset_chain_defaults", text=_ui_text(context, "恢复默认", "Defaults"), icon="LOOP_BACK")

        io_row = box.row(align=True)
        io_row.operator("rbs.export_chain_presets", text=_ui_text(context, "导出 JSON", "Export"), icon="EXPORT")
        io_row.operator("rbs.import_chain_presets", text=_ui_text(context, "导入 JSON", "Import"), icon="IMPORT")


def _draw_chain_core_params(parent, context, settings):
    """Core geometry, mass, damping, and spring parameters."""
    geom = parent.column(align=True)
    geom.label(text=_ui_text(context, "几何与质量", "Geometry & Mass"))
    g_row = geom.row(align=True)
    _draw_sync_prop(g_row, context, settings, "chain_radius", text=_ui_text(context, "半径", "Radius"))
    _draw_sync_prop(g_row, context, settings, "body_length_scale", text=_ui_text(context, "长度比", "Len %"))
    _draw_sync_prop(geom, context, settings, "mass", text=_ui_text(context, "质量", "Mass"))

    parent.separator(factor=0.5)
    dyn = parent.column(align=True)
    dyn.label(text=_ui_text(context, "阻尼与弹簧", "Damping & Springs"))
    d_row = dyn.row(align=True)
    _draw_sync_prop(d_row, context, settings, "linear_damping", text=_ui_text(context, "线阻尼", "Lin Damp"))
    _draw_sync_prop(d_row, context, settings, "angular_damping", text=_ui_text(context, "角阻尼", "Ang Damp"))
    s_row = dyn.row(align=True)
    _draw_sync_prop(s_row, context, settings, "spring_stiffness", text=_ui_text(context, "刚度", "Stiff"))
    _draw_sync_prop(s_row, context, settings, "spring_damping", text=_ui_text(context, "弹阻", "Damp"))
    _draw_sync_prop(dyn, context, settings, "follow_strength", text=_ui_text(context, "根骨跟随强度", "Root Follow"))


def _draw_chain_advanced_boxes(parent, context, settings):
    """Collapsible angle limits, root-to-tip taper, and 20-layer collision grid."""
    angle_box, angle_open = _draw_disclosure_box(
        parent,
        settings,
        "show_angle_limit_settings",
        _ui_text(context, "最大旋转角度（防炸开）", "Angle Limits"),
        right_prop="use_angle_limit",
    )
    if angle_open:
        acol = angle_box.column(align=True)
        _draw_sync_prop(acol, context, settings, "angular_spring_scale", text=_ui_text(context, "角度弹簧倍率", "Ang Spring Scale"))
        lim = acol.column(align=True)
        lim.enabled = bool(settings.use_angle_limit) or is_field_mixed("use_angle_limit")
        _draw_sync_prop(lim, context, settings, "max_swing_angle", text=_ui_text(context, "最大摆动角 (X/Z)", "Max Swing (X/Z)"))
        _draw_sync_prop(lim, context, settings, "max_twist_angle", text=_ui_text(context, "最大扭转角 (Y ≤ 85°)", "Max Twist (Y)"))
        _draw_sync_prop(acol, context, settings, "use_pose_angle_clamp", text=_ui_text(context, "骨骼硬钳位兜底", "Hard Pose Clamp"), is_bool=True)

    taper_box, taper_open = _draw_disclosure_box(
        parent,
        settings,
        "show_taper_settings",
        _ui_text(context, "根到梢参数渐变", "Root-to-Tip Taper"),
    )
    if taper_open:
        tcol = taper_box.column(align=True)
        r1 = tcol.row(align=True)
        _draw_sync_prop(r1, context, settings, "taper_radius_tip", text=_ui_text(context, "半径", "Radius"))
        _draw_sync_prop(r1, context, settings, "taper_mass_tip", text=_ui_text(context, "质量", "Mass"))
        r2 = tcol.row(align=True)
        _draw_sync_prop(r2, context, settings, "taper_stiffness_tip", text=_ui_text(context, "刚度", "Stiff"))
        _draw_sync_prop(r2, context, settings, "taper_swing_tip", text=_ui_text(context, "摆角", "Swing"))

    layers_mixed = is_field_mixed("chain_collision_layers")
    mixed_bits = get_mixed_collision_bits()
    summary = "-" if layers_mixed else _collision_layer_summary()
    layer_box, layer_open = _draw_disclosure_box(
        parent,
        settings,
        "show_collision_layers",
        _ui_text(context, "碰撞层（代理间）", "Collision Layers"),
        right_text=summary,
    )
    if layer_open:
        grid = layer_box.grid_flow(
            row_major=True, columns=10, even_columns=True, even_rows=True, align=True
        )
        for index in range(MAX_COLLISION_BITS):
            cell = grid.row(align=True)
            cell.scale_x = 0.9
            cell.scale_y = 0.85
            btn_text = "-" if (layers_mixed and index in mixed_bits) else str(index + 1)
            cell.prop(settings, "chain_collision_layers", index=index, text=btn_text, toggle=True)
        lrow = layer_box.row(align=True)
        footer_text = (
            _ui_text(context, "已选: -（多链不同，点击层按钮统一）", "Selected: - (mixed)")
            if layers_mixed
            else _ui_text(context, f"已选: {summary}（碰撞体全包容）", f"Selected: {summary}")
        )
        lrow.label(text=footer_text)
        lrow.operator("rbs.apply_collision_layers", text=_ui_text(context, "应用层", "Apply"), icon="CHECKMARK")

    arm = getattr(context, "object", None)
    dist_limits = _armature_distance_limits_cached(arm)
    dist_badge = _ui_text(context, f"{len(dist_limits)} 对", f"{len(dist_limits)}") if dist_limits else None
    dist_box, dist_open = _draw_disclosure_box(
        parent,
        settings,
        "show_distance_limit_settings",
        _ui_text(context, "双骨骼距离限制（防裂开/穿插）", "Bone Distance Limits"),
        right_text=dist_badge,
    )
    if dist_open:
        dcol = dist_box.column(align=True)
        match_mode = str(getattr(settings, "distance_limit_match_mode", "CHAIN_NEAREST"))
        dcol.prop(settings, "distance_limit_match_mode", text=_ui_text(context, "匹配", "Match"))
        mrow = dcol.row(align=True)
        mrow.prop(settings, "distance_limit_min_multiplier", text=_ui_text(context, "最小倍率", "Min"))
        mrow.prop(settings, "distance_limit_multiplier", text=_ui_text(context, "最大倍率", "Max"))
        lines_on = bool(getattr(settings, "show_distance_limit_lines", True))
        if match_mode == "CHAIN_NEAREST":
            nrow = dcol.row(align=True)
            nrow.prop(settings, "distance_limit_neighbor_count", text=_ui_text(context, "近邻数", "K"))
            nrow.prop(settings, "distance_limit_layered_mesh", text=_ui_text(context, "多层穿透", "Layered"), toggle=True)
            trow = dcol.row(align=True)
            trow.prop(settings, "distance_limit_tail_guard", text=_ui_text(context, "同步骨梢", "Limit Tips"), toggle=True)
        elif match_mode in {"CHAIN_NUMBER", "CHAIN_ORDER"}:
            trow = dcol.row(align=True)
            trow.prop(settings, "distance_limit_close_loop", text=_ui_text(context, "闭环", "Loop"), toggle=True)
            trow.prop(settings, "distance_limit_tail_guard", text=_ui_text(context, "同步骨梢", "Limit Tips"), toggle=True)
        else:
            trow = dcol.row(align=True)
            trow.prop(settings, "distance_limit_tail_guard", text=_ui_text(context, "同步骨梢", "Limit Tips"), toggle=True)
        trow.prop(
            settings,
            "show_distance_limit_lines",
            text=_ui_text(context, "连线", "Lines"),
            icon="HIDE_OFF" if lines_on else "HIDE_ON",
            toggle=True,
        )
        arow = dcol.row(align=True)
        arow.operator("rbs.add_distance_limit", text=_ui_text(context, "添加 / 更新", "Add / Update"), icon="CON_DISTLIMIT")
        arow.operator("rbs.remove_distance_limit_selected", text=_ui_text(context, "删除选中", "Remove"), icon="TRASH")
        if dist_limits:
            dcol.separator(factor=0.35)
            hdr_row = dcol.row(align=True)
            hdr_row.label(text=_ui_text(context, f"已添加 {len(dist_limits)} 对", f"{len(dist_limits)} pairs"))
            hdr_row.prop(settings, "distance_limit_filter_selected", text=_ui_text(context, "仅看选中", "Selected"), toggle=True)
            hdr_row.operator("rbs.remove_all_distance_limits", text=_ui_text(context, "清空", "Clear"), icon="TRASH")
            if bool(getattr(settings, "distance_limit_filter_selected", False)):
                sel_names = set(_selected_bone_names_in_armature(arm))
                shown_limits = tuple(item for item in dist_limits if item[1] in sel_names or item[2] in sel_names)
            else:
                shown_limits = dist_limits
            for did, ba, bb, mult, _d0, dmax, min_mult, dmin in shown_limits[:16]:
                item_row = dcol.row(align=True)
                range_label = (
                    f"×{min_mult:.2f}~{mult:.2f} ({dmin:.2f}~{dmax:.2f}m)"
                    if min_mult > 1e-4
                    else f"×{mult:.2f} ({dmax:.3f}m)"
                )
                sel_op = item_row.operator(
                    "rbs.select_distance_limit_bones",
                    text=f"{ba} ↔ {bb} · {range_label}",
                    icon="RESTRICT_SELECT_OFF",
                    emboss=False,
                )
                sel_op.bone_a = ba
                sel_op.bone_b = bb
                rm_op = item_row.operator("rbs.remove_distance_limit", text="", icon="X")
                rm_op.dist_id = did
            if not shown_limits:
                dcol.label(text=_ui_text(context, "当前选中骨骼暂无距离限制", "No limits on selected bones"), icon="INFO")
            elif len(shown_limits) > 16:
                dcol.label(
                    text=_ui_text(
                        context,
                        f"… 其余 {len(shown_limits) - 16} 对（可勾选「仅看选中」筛选）",
                        f"… and {len(shown_limits) - 16} more pairs",
                    ),
                    icon="INFO",
                )


def _draw_shared_frame_range(parent, context, settings):
    """Shared frame range & preroll used by both Bullet and GPU baking."""
    box = parent.box()
    box.label(text=_ui_text(context, "烘焙帧范围（双后端共用）", "Shared Bake Range"), icon="PREVIEW_RANGE")
    frow = box.row(align=True)
    frow.prop(settings, "bake_frame_start", text=_ui_text(context, "起始", "Start"))
    frow.prop(settings, "bake_frame_end", text=_ui_text(context, "结束", "End"))
    prow = box.row(align=True)
    prow.prop(settings, "bake_preroll_frames", text=_ui_text(context, "预热帧", "Preroll"))
    prow.operator("rbs.sync_scene_frame_range", text=_ui_text(context, "同步时间轴", "Sync"), icon="PREVIEW_RANGE")


def _draw_segment_controls(layout, context, settings, windows, current, blocked):
    scene, arm = context.scene, context.object
    candidates = segments.navigation(scene, arm)
    if not windows and len(candidates) <= 1:
        if blocked:
            layout.label(text=blocked, icon="ERROR")
        else:
            layout.label(text=_ui_text(
                context, f"分段烘焙 · 共 1 段 · 第 {current[0]}–{current[1]} 帧",
                f"Segment Bake · 1 segment · Frames {current[0]}–{current[1]}",
            ), icon="NLA")
        return
    box = layout.column(align=True)
    title = _ui_text(context, f"分段烘焙 · 共 {len(candidates)} 段", f"Segment Bake · {len(candidates)} segments")
    if windows:
        title += _ui_text(context, f" · 已写入 {len(windows)} 段", f" · {len(windows)} written")
    if current in candidates:
        title += f"  ·  {candidates.index(current) + 1} / {len(candidates)}"
    box.label(text=title, icon="NLA")
    row = box.row(align=True)
    for direction, zh, en, icon in (
            ("PREVIOUS", "上一段", "Previous", "TRIA_LEFT"),
            ("CURRENT", "定位本段", "At Frame", "TIME"),
            ("NEXT", "下一段", "Next", "TRIA_RIGHT")):
        sub = row.row(align=True)
        sub.enabled = segments.navigate(scene, arm, direction) is not None
        sub.operator("rbs.bake_segment", text=_ui_text(context, zh, en), icon=icon).direction = direction
    if blocked:
        box.label(text=blocked, icon="ERROR")
    elif current in windows:
        label = _ui_text(context, f"已写入 {current[0]}–{current[1]} 帧", f"Written {current[0]}–{current[1]}")
        if segments.navigate(scene, arm, "NEXT") is not None:
            label += _ui_text(context, "，可切换到下一段", ". Select the next segment.")
        box.label(text=label, icon="CHECKMARK")
    elif settings.bake_preroll_frames:
        box.label(text=_ui_text(
            context, f"仅写入 {current[0]}–{current[1]} 帧，预热不写键",
            f"Write {current[0]}–{current[1]} only. Preroll excluded.",
        ), icon="INFO")


def _draw_cache_box(parent, context, settings, cache, has_keys, is_baking, replaceable=False):
    """Keep the original Bullet layout for both devices and show the actual source."""
    box = parent.box()
    backend = cache["backend"] if cache else settings.solver_backend
    source = {"BULLET_CPU": "Bullet", "XPBD_GPU": "XPBD", "NUMPY_CPU": "XPBD (NumPy)"}.get(backend, backend)
    if is_baking:
        status, icon = _ui_text(context, "正在烘焙…", "Baking…"), "TIME"
    elif cache:
        status, icon = _ui_text(context, "已烘焙", "Baked"), "CHECKMARK"
        if cache.get("empty"):
            status, icon = _ui_text(context, "缓存为空，请删除缓存后重烘", "Empty cache, delete and rebake"), "ERROR"
        elif not cache["on_target"]:
            status += f" ({getattr(cache['armature'], 'name', '?')})"
        elif replaceable:
            status = _ui_text(context, "上段已写入，可续烘", "Previous segment written")
        elif not cache["playing"] and not has_keys:
            status, icon = _ui_text(context, "回放已暂停", "Playback paused"), "PAUSE"
    elif backend == "BULLET_CPU" and context.scene.rigidbody_world is None:
        status, icon = _ui_text(context, "尚未创建刚体世界", "No world yet"), "INFO"
    else:
        status, icon = _ui_text(context, "未烘焙", "Not baked"), "INFO"
    box.label(text=_ui_text(context, f"{source} 缓存：{status}", f"{source} cache: {status}"), icon=icon)

    row = box.row(align=True)
    row.enabled = not is_baking and not settings.frames_bake_running
    bake = row.row(align=True)
    bake.enabled = (not cache or replaceable) and not has_keys
    bake.operator("rbs.bake_cache", text=_ui_text(context, "烘焙缓存", "Bake Cache"), icon="PHYSICS", depress=bool(cache))
    delete = row.row(align=True)
    delete.enabled = bool(cache)
    delete.operator("rbs.delete_bake", text=_ui_text(context, "删除缓存", "Delete Cache"), icon="TRASH")

    estimate = box.row(align=True)
    estimate.enabled = not (cache or is_baking or settings.frames_bake_running or has_keys)
    estimate.operator(
        "rbs.estimate_bake",
        text=_ui_text(context, "预估耗时（预烘 5-10 帧）", "Estimate (5-10 frames)"),
        icon="TIME",
    )
    if settings.bake_frame_seconds > 0.0 and settings.bake_estimate_signature == bake_ops.bake_estimate_signature(context):
        fps = 1.0 / settings.bake_frame_seconds
        speed = _ui_text(context, f"{fps:.1f}帧/秒", f"{fps:.1f} fps")
        detail = f"{speed} · {settings.bake_estimate_text}" if settings.bake_estimate_text else speed
        box.label(text=_ui_text(context, f"预估：{detail}", f"Est: {detail}"), icon="TIME")


def _draw_keyframe_bake_box(parent, context, settings, is_baking, cache, has_keys, matches, has_chains,
                            *, prior=False, blocked=False, replaceable=False):
    frames_running = bool(settings.frames_bake_running)
    box = parent.box()
    box.label(text=_ui_text(context, "骨骼关键帧烘焙", "Bone Keyframe Bake"), icon="KEYFRAME_HLT")
    can_write = bool(matches and cache["on_target"] and cache["playing"] and not has_keys)
    frow = box.row(align=True)
    frow.enabled = not is_baking and not frames_running
    write_row = frow.row(align=True)
    write_row.enabled = can_write and not blocked
    write_row.operator("rbs.bake_to_frames", text=_ui_text(context, "烘焙关键帧", "Bake Keys"), icon="KEYFRAME")
    delete_row = frow.row(align=True)
    delete_row.enabled = has_keys and not blocked
    delete_row.operator("rbs.delete_frames_bake", text=_ui_text(context, "删除本段键", "Delete Segment Keys"), icon="TRASH")
    # Old files can have dense position samples and muted drivers without a bake record.
    chain_delete = box.row(align=True)
    chain_delete.enabled = not (is_baking or frames_running or blocked) and (has_keys or (has_chains and not prior))
    chain_delete.operator(
        "rbs.delete_rigid_chain_frames",
        text=_ui_text(context, "清除链烘焙键并恢复物理", "Clear Baked Chain Keys and Resume Physics"),
        icon="KEY_DEHLT",
    )

    combined = box.row(align=True)
    combined.enabled = not (is_baking or frames_running or has_keys or blocked) and (not cache or can_write or replaceable)
    combined.operator(
        "rbs.bake_cache_and_frames",
        text=_ui_text(context, "一键：缓存并转关键帧", "Bake Cache & Keys"),
        icon="REC",
    )

    opt_hdr = box.row()
    opt_open = bool(settings.show_frames_bake_options)
    opt_hdr.prop(
        settings,
        "show_frames_bake_options",
        text=_ui_text(context, "关键帧烘焙选项", "Keyframe Options"),
        icon="TRIA_DOWN" if opt_open else "TRIA_RIGHT",
        emboss=False,
    )
    if opt_open:
        ocol = box.column(align=True)
        ocol.enabled = not frames_running
        ocol.prop(settings, "frames_bake_scope", text=_ui_text(context, "范围", "Scope"))
        ocol.prop(settings, "frames_bake_step", text=_ui_text(context, "采样步长", "Frame Step"))
        orow = ocol.row(align=True)
        orow.prop(settings, "frames_bake_rotation_only", text=_ui_text(context, "仅旋转", "Rot Only"), toggle=True)
        action = orow.row(align=True)
        action.enabled = not prior
        label = _ui_text(context, "沿用动作", "Same Action") if prior else _ui_text(context, "新动作", "New Action")
        action.prop(settings, "frames_bake_new_action", text=label, toggle=True)
        cleanup = ocol.row(align=True)
        cleanup.enabled = has_chains and not (is_baking or has_keys or prior)
        cleanup.operator(
            "rbs.cleanup_chain_location_keys",
            text=_ui_text(context, "仅清理残留位置键…", "Clean Position Keys Only…"),
            icon="BRUSH_DATA",
        )

    if frames_running:
        stop_row = box.row(align=True)
        stop_row.operator("rbs.stop_frames_bake", text=_ui_text(context, "停止关键帧烘焙", "Stop Bake"), icon="CANCEL")
    if frames_running or (settings.frames_bake_status and (has_keys or not prior)):
        prow = box.row()
        prow.progress(factor=settings.frames_bake_progress, type="BAR", text=settings.frames_bake_status)


# ---------------------------------------------------------------------------
# Registered Panels (Root + 7 ordered, cohesive child panels)
# ---------------------------------------------------------------------------

class AYARBS_PT_panel(bpy.types.Panel):
    bl_label = "Rigid Body Simulation"
    bl_idname = "AYARBS_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = _PANEL_CATEGORY

    @classmethod
    def poll(cls, context):
        obj = getattr(context, "object", None)
        return obj is not None and obj.type == "ARMATURE"

    def draw(self, context):
        schedule_selection_sync_if_needed(context)
        layout = self.layout
        arm = context.object
        settings = context.scene.rbs_settings
        chains, bodies, colliders, joints, physics_muted, has_baked_frames = (
            _armature_stats_cached(arm, context.scene)
        )
        dist_limits = _armature_distance_limits_cached(arm)
        dist_suffix_zh = f" · 距离限 {len(dist_limits)}" if dist_limits else ""
        dist_suffix_en = f" · Dist {len(dist_limits)}" if dist_limits else ""
        xpbd_active = bool(getattr(settings, "gpu_preview_active", False))
        cache = bake_cache_info(context)
        written = segments.written_ranges(context.scene, arm)
        playing = bool(cache and cache["on_target"] and cache["playing"]
                       and (cache["frame_start"], cache["frame_end"]) not in written)
        gpu_cache_visible = playing and cache["is_gpu"]
        active_backend = str(getattr(settings, "gpu_active_backend", "") or "")

        box = layout.box()
        box.label(
            text=_ui_text(
                context,
                f"链 {chains} · 代理 {bodies} · 关节 {joints} · 碰撞体 {colliders}{dist_suffix_zh}",
                f"Chains {chains} · Bodies {bodies} · Joints {joints} · Colliders {colliders}{dist_suffix_en}",
            ),
            icon="OUTLINER_OB_ARMATURE",
        )

        status_row = box.row(align=True)
        if playing:
            tag = _cache_label(cache)
            status_row.label(text=_ui_text(context, f"状态：{tag} 缓存回放", f"Mode: {tag} Cache Playback"), icon="PLAY")
        elif xpbd_active:
            tag = "XPBD (GPU)" if active_backend == "XPBD_GPU" else "XPBD (GPU 回退)"
            status_row.label(
                text=_ui_text(context, f"状态：{tag} 实时中", "Mode: XPBD (GPU) Live"),
                icon="SHADERFX",
            )
        elif has_baked_frames:
            status_row.label(
                text=_ui_text(context, "状态：关键帧驱动", "Mode: Keyframe Driven"),
                icon="KEYFRAME_HLT",
            )
        elif physics_muted:
            status_row.label(
                text=_ui_text(context, "状态：物理已静音", "Mode: Physics Muted"),
                icon="PAUSE",
            )
        elif bodies > 0:
            status_row.label(
                text=_ui_text(context, "状态：Bullet (CPU) 运行中", "Mode: Bullet (CPU) Active"),
                icon="PLAY",
            )
        else:
            status_row.label(
                text=_ui_text(context, "状态：尚未创建刚体链", "Mode: No Chains Yet"),
                icon="INFO",
            )

        mute_sub = status_row.row(align=True)
        mute_sub.enabled = bodies > 0 and not has_baked_frames and not xpbd_active and not gpu_cache_visible
        mute_sub.operator(
            "rbs.toggle_physics_mute",
            text=_ui_text(context, "恢复" if physics_muted else "静音", "Unmute" if physics_muted else "Mute"),
            icon="PLAY" if physics_muted else "PAUSE",
            depress=physics_muted,
        )

        # Single canonical backend toggle (adaptive child panels follow this state)
        solver_row = box.row(align=True)
        solver_row.enabled = not settings.frames_bake_running and not _rigid_body_cache_is_baking(context.scene)
        solver_row.prop(settings, "solver_backend", expand=True)

        if xpbd_active and not gpu_cache_visible:
            perf_text = str(getattr(settings, "gpu_perf_summary", "") or "")
            if perf_text:
                box.label(text=perf_text, icon="TIME")

        _draw_viewport_toolbar(layout, context, arm, settings, xpbd_active or gpu_cache_visible)


class AYARBS_PT_solver(_RbsChildPanel, bpy.types.Panel):
    bl_label = "Solver & Preview"
    bl_idname = "AYARBS_PT_solver"
    bl_order = 0

    def draw(self, context):
        settings = context.scene.rbs_settings
        if str(settings.solver_backend) == "XPBD_GPU":
            _draw_gpu_solver_section(self.layout, context, settings)
        else:
            _draw_bullet_solver_section(self.layout, context, settings)


class AYARBS_PT_chain(_RbsChildPanel, bpy.types.Panel):
    bl_label = "Rigid-Body Bone Chain"
    bl_idname = "AYARBS_PT_chain"
    bl_order = 1

    def draw(self, context):
        schedule_selection_sync_if_needed(context)
        settings = context.scene.rbs_settings
        col = self.layout.column(align=True)
        _draw_chain_presets_section(col, context, settings)
        col.separator(factor=0.5)
        _draw_chain_core_params(col, context, settings)
        col.separator(factor=0.6)
        _draw_chain_advanced_boxes(col, context, settings)

        col.separator(factor=0.7)
        tune_row = col.row(align=True)
        tune_row.operator("rbs.pick_chain_settings", text=_ui_text(context, "吸取参数", "Pick"), icon="EYEDROPPER")
        tune_row.operator("rbs.apply_chain_settings", text=_ui_text(context, "应用到链", "Apply"), icon="CHECKMARK")

        act_row = col.row(align=True)
        act_row.scale_y = 1.15
        act_row.operator("rbs.build_chain", text=_ui_text(context, "创建刚体链", "Create Chain"), icon="PHYSICS")
        act_row.operator("rbs.remove_chain_selected", text=_ui_text(context, "删除选中", "Remove"), icon="TRASH")


class AYARBS_PT_colliders(_RbsChildPanel, bpy.types.Panel):
    bl_label = "Bone Colliders"
    bl_idname = "AYARBS_PT_colliders"
    bl_order = 2
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        schedule_selection_sync_if_needed(context)
        settings = context.scene.rbs_settings
        col = self.layout.column(align=True)
        _draw_sync_prop(col, context, settings, "collider_shape", text=_ui_text(context, "碰撞形状", "Shape"))
        _draw_sync_prop(col, context, settings, "collider_radius", text=_ui_text(context, "碰撞半径", "Radius"))
        col.separator(factor=0.4)
        row = col.row(align=True)
        row.operator("rbs.add_colliders", text=_ui_text(context, "添加碰撞体", "Add"), icon="MESH_UVSPHERE")
        row.operator("rbs.remove_colliders_selected", text=_ui_text(context, "删除选中", "Remove"), icon="TRASH")


class AYARBS_PT_rig_tools(_RbsChildPanel, bpy.types.Panel):
    bl_label = "Auxiliary Rig Constraints"
    bl_idname = "AYARBS_PT_rig_tools"
    bl_order = 3
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        schedule_selection_sync_if_needed(context)
        settings = context.scene.rbs_settings
        layout = self.layout

        df_box = layout.box()
        df_box.label(text=_ui_text(context, "阻尼跟随", "Damped Follow"), icon="CONSTRAINT_BONE")
        df_col = df_box.column(align=True)
        _draw_sync_prop(df_col, context, settings, "damped_follow_strength", text=_ui_text(context, "跟随强度", "Strength"))
        df_col.operator(
            "rbs.create_damped_follow",
            text=_ui_text(context, "创建 / 覆盖阻尼跟随", "Create / Override"),
            icon="CONSTRAINT_BONE",
        )

        ik_box = layout.box()
        ik_box.label(text=_ui_text(context, "IK 骨骼链", "IK Bone Chain"), icon="CON_KINEMATIC")
        ik_col = ik_box.column(align=True)
        _draw_sync_prop(ik_col, context, settings, "ik_shape_size", text=_ui_text(context, "控制器缩放", "Shape Scale"))
        ik_row = ik_col.row(align=True)
        ik_row.operator("rbs.create_ik_chain", text=_ui_text(context, "创建 IK 链", "Create"), icon="CONSTRAINT_BONE")
        ik_row.operator("rbs.remove_ik_selected", text=_ui_text(context, "删除选中", "Remove"), icon="TRASH")

        rt_box = layout.box()
        rt_box.label(text=_ui_text(context, "旋转传递", "Rotation Transfer"), icon="CON_ROTLIKE")
        rt_row = rt_box.row(align=True)
        rt_row.operator("rbs.add_rotation_transfer", text=_ui_text(context, "添加", "Add"), icon="CONSTRAINT_BONE")
        rt_row.operator("rbs.remove_rotation_transfer", text=_ui_text(context, "删除", "Remove"), icon="TRASH")


class AYARBS_PT_bake(_RbsChildPanel, bpy.types.Panel):
    bl_label = "Bake & Keyframes"
    bl_idname = "AYARBS_PT_bake"
    bl_order = 4
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        settings = context.scene.rbs_settings
        layout = self.layout
        cache = bake_cache_info(context)
        is_baking = _rigid_body_cache_is_baking(context.scene)
        stats = _armature_stats_cached(context.object, context.scene)
        windows = segments.written_ranges(context.scene, context.object)
        current = segments.requested(settings)
        has_keys = current in windows
        blocked = segments.append_error(context.scene, context.object, current) if not has_keys else ""
        if windows and not segments.binding_matches(context.scene, context.object):
            blocked = _ui_text(context, "请切回首段的动作与槽位", "Restore the baked Action and slot")
        matches = cache and (cache["frame_start"], cache["frame_end"]) == current
        committed = bake_ops.cache_written(context.scene, context.object, cache)
        replaceable = committed and not matches
        range_box = layout.column()
        range_box.enabled = not (is_baking or settings.frames_bake_running or (matches and not committed))
        _draw_shared_frame_range(range_box, context, settings)
        _draw_segment_controls(range_box, context, settings, windows, current, blocked)

        # Old actions can contain hand-keyed chain transforms in an unwritten shot.
        remove = range_box.column(align=True)
        remove.enabled = bool(stats[1]) and not blocked
        scope = remove.row(align=True)
        scope.label(text=_ui_text(context, "删除范围", "Delete Scope"))
        scope.prop(settings, "frames_delete_scope", expand=True)
        remove.operator(
            "rbs.delete_segment_chain_frames",
            text=_ui_text(context, "删除本段刚体链关键帧…", "Delete Chain Keys in Segment…"),
            icon="KEY_DEHLT",
        )
        _draw_cache_box(layout, context, settings, cache, bool(has_keys or blocked), is_baking, replaceable)
        _draw_keyframe_bake_box(
            layout, context, settings, is_baking, cache, has_keys, matches, bool(stats[1]),
            prior=bool(windows), blocked=bool(blocked), replaceable=replaceable,
        )


class AYARBS_PT_unity_bridge(_RbsChildPanel, bpy.types.Panel):
    bl_label = "Unity GPU Bridge"
    bl_idname = "AYARBS_PT_unity_bridge"
    bl_order = 5
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        settings = context.scene.rbs_settings
        layout = self.layout

        out_box = layout.box()
        out_box.label(text=_ui_text(context, "输出目标", "Output Target"), icon="FILE_FOLDER")
        ocol = out_box.column(align=True)
        ocol.prop(settings, "unity_export_dir", text=_ui_text(context, "目录", "Dir"))
        ocol.prop(settings, "unity_base_name", text=_ui_text(context, "文件名", "Name"))

        fmt_box = layout.box()
        fmt_box.label(text=_ui_text(context, "模型与坐标", "Model & Space"), icon="ORIENTATION_GLOBAL")
        fcol = fmt_box.column(align=True)
        fcol.prop(settings, "unity_model_format", text=_ui_text(context, "模型格式", "Format"))
        fcol.prop(settings, "unity_convention", text=_ui_text(context, "坐标约定", "Convention"))
        fcol.prop(settings, "unity_pose_source", text=_ui_text(context, "姿态来源", "Pose"))
        fcol.prop(settings, "unity_material_mode", text=_ui_text(context, "材质策略", "Materials"))

        adv_box, adv_open = _draw_disclosure_box(
            layout,
            settings,
            "show_unity_advanced",
            _ui_text(context, "高级导出选项", "Advanced Options"),
        )
        if adv_open:
            acol = adv_box.column(align=True)
            acol.prop(settings, "unity_include_vanilla", text=_ui_text(context, "包含原生刚体", "Include Vanilla"))
            acol.prop(settings, "unity_export_animations", text=_ui_text(context, "导出动画", "Export Animations"))
            acol.prop(settings, "unity_binary_threshold", text=_ui_text(context, "二进制阈值", "Binary Threshold"))
            if settings.unity_material_mode != "KEEP_ORIGINAL":
                acol.separator()
                acol.prop(settings, "unity_texture_dir", text=_ui_text(context, "贴图目录", "Tex Dir"))
                if settings.unity_material_mode in {"TEXTURE_OR_BAKE", "FORCE_BAKE"}:
                    brow = acol.row(align=True)
                    brow.prop(settings, "unity_bake_resolution", text=_ui_text(context, "烘焙尺寸", "Bake Res"))
                    brow.prop(settings, "unity_bake_margin", text=_ui_text(context, "扩边", "Margin"))
                    acol.prop(settings, "unity_bake_type", text=_ui_text(context, "烘焙通道", "Bake Type"))
                if settings.unity_model_format == "FBX":
                    acol.prop(settings, "unity_embed_textures", text=_ui_text(context, "FBX内嵌贴图", "Embed Tex"))
                acol.operator(
                    "rbs.convert_unity_materials",
                    text=_ui_text(context, "在场景中转为贴图材质 (可撤销)", "Bake / Convert Materials Now"),
                    icon="TEXTURE",
                )

        act_col = layout.column(align=True)
        sub_row = act_col.row(align=True)
        sub_row.operator("rbs.validate_unity_bridge", text=_ui_text(context, "校验", "Validate"), icon="CHECKMARK")
        sub_row.operator("rbs.export_unity_physics_only", text=_ui_text(context, "仅导出 .rbsb", ".rbsb Only"), icon="PHYSICS")
        main_row = act_col.row(align=True)
        main_row.scale_y = 1.15
        main_row.operator("rbs.export_unity_bridge", text=_ui_text(context, "导出模型 + .rbsb", "Export Model + .rbsb"), icon="EXPORT")

        rep_box = layout.box()
        errs = int(settings.unity_last_report_errors)
        warns = int(settings.unity_last_report_warnings)
        if not settings.unity_last_report_summary:
            rep_icon = "INFO"
        elif errs > 0:
            rep_icon = "ERROR"
        elif warns > 0:
            rep_icon = "WARNING_LARGE" if bpy.app.version >= (4, 3, 0) else "ERROR"
        else:
            rep_icon = "CHECKMARK"
        rep_box.label(
            text=settings.unity_last_report_summary or _ui_text(context, "尚未校验", "Not validated"),
            icon=rep_icon,
        )
        if settings.unity_last_report_summary:
            rep_box.label(
                text=_ui_text(context, f"错误 {errs} · 警告 {warns}", f"Errors {errs} · Warnings {warns}")
            )
        if settings.unity_last_export_path:
            rep_box.label(text=settings.unity_last_export_path, icon="FILE")

        ll_active = bool(getattr(settings, "unity_ll_active", False))
        ll_clients = int(getattr(settings, "unity_ll_clients", 0))
        ll_title = (
            _ui_text(context, f"Live Link 实时双向调参 ({ll_clients} 连接)", f"Live Link WS ({ll_clients} connected)")
            if ll_active
            else _ui_text(context, "Live Link 实时双向调参 (Unity/团结)", "Live Link WS (Unity/Tuanjie)")
        )
        ll_box, ll_open = _draw_disclosure_box(
            layout,
            settings,
            "show_unity_livelink",
            ll_title,
        )
        if ll_open:
            lcol = ll_box.column(align=True)
            addr_row = lcol.row(align=True)
            addr_row.enabled = not ll_active
            addr_row.prop(settings, "unity_ll_host", text=_ui_text(context, "地址", "Host"))
            addr_row.prop(settings, "unity_ll_port", text=_ui_text(context, "端口", "Port"))
            tok_row = lcol.row(align=True)
            tok_row.enabled = not ll_active
            tok_row.prop(settings, "unity_ll_token", text=_ui_text(context, "令牌", "Token"))

            lcol.separator(factor=0.35)
            lcol.prop(settings, "unity_ll_strategy", text=_ui_text(context, "策略", "Strategy"))
            if str(settings.unity_ll_strategy) != "MANUAL_ONLY":
                lcol.prop(settings, "unity_ll_debounce_ms", text=_ui_text(context, "防抖 ms", "Debounce"))
            lcol.prop(settings, "unity_ll_live_apply_sliders", text=_ui_text(context, "滑杆实时同步到链", "Live Slider Apply"))
            pose_row = lcol.row(align=True)
            pose_row.prop(settings, "unity_ll_stream_pose", text=_ui_text(context, "同步 Pose", "Stream Pose"))
            if bool(settings.unity_ll_stream_pose):
                pose_row.prop(settings, "unity_ll_pose_hz", text="Hz")

            lcol.separator(factor=0.45)
            t_row = lcol.row(align=True)
            t_row.scale_y = 1.1
            t_row.operator(
                "rbs.unity_livelink_toggle",
                text=_ui_text(context, "停止服务" if ll_active else "启动 WebSocket 服务", "Stop Server" if ll_active else "Start WebSocket Server"),
                icon="PAUSE" if ll_active else "URL",
                depress=ll_active,
            )
            p_row = lcol.row(align=True)
            p_row.enabled = ll_active
            p_row.operator("rbs.unity_livelink_push_patch", text=_ui_text(context, "推增量", "Push Patch"), icon="FILE_REFRESH")
            p_row.operator("rbs.unity_livelink_push_full", text=_ui_text(context, "推全量", "Full Sync"), icon="EXPORT")

            ll_status = str(getattr(settings, "unity_ll_status", "") or "")
            if ll_status:
                lcol.label(text=ll_status, icon="LINKED" if ll_clients > 0 else "UNLINKED")


class AYARBS_PT_remove_all(_RbsChildPanel, bpy.types.Panel):
    bl_label = "Cleanup & Delete"
    bl_idname = "AYARBS_PT_remove_all"
    bl_order = 6
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        col = self.layout.column(align=True)
        col.label(
            text=_ui_text(context, "批量删除当前骨架的生成对象", "Bulk-delete generated items on armature"),
            icon="ERROR",
        )
        col.separator(factor=0.3)
        r1 = col.row(align=True)
        r1.alert = True
        r1.operator("rbs.remove_chain", text=_ui_text(context, "刚体链", "Chains"), icon="TRASH")
        r1.operator("rbs.remove_colliders", text=_ui_text(context, "碰撞体", "Colliders"), icon="TRASH")
        r2 = col.row(align=True)
        r2.alert = True
        r2.operator("rbs.remove_ik", text=_ui_text(context, "所有 IK", "All IK"), icon="TRASH")
        r2.operator("rbs.remove_all_rotation_transfer", text=_ui_text(context, "旋转传递", "Rot Transfer"), icon="TRASH")
        r3 = col.row(align=True)
        r3.alert = True
        r3.operator("rbs.remove_all_distance_limits", text=_ui_text(context, "距离限制", "Distance Limits"), icon="TRASH")
