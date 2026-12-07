"""Sidebar layout for Rigid Body Simulation v1.2.0.

Sub-panel headers use English keys translated via ``bpy.app.translations`` so
both Chinese and English Blender UIs stay consistent. Summary stats and bound
subsurf modifier lookups are cached inside ``core`` / ``chain`` so redrawing the
3D View never triggers per-frame full-scene object scans.
"""
from .core import *
from .chain import _bound_subsurf_modifiers

# Shared panel settings: all sections are children of AYARBS_PT_panel.
_PANEL_SPACE = {
    "bl_space_type": "VIEW_3D",
    "bl_region_type": "UI",
    "bl_category": "刚体模拟",
}


class AYARBS_PT_panel(bpy.types.Panel):
    bl_label = "Rigid Body Simulation"
    bl_idname = "AYARBS_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "刚体模拟"

    @classmethod
    def poll(cls, context):
        obj = getattr(context, "object", None)
        return obj is not None and obj.type == "ARMATURE"

    def draw(self, context):
        layout = self.layout
        arm = context.object
        chains, bodies, colliders, joints, physics_muted, has_baked_frames = (
            _armature_stats_cached(arm, context.scene)
        )
        box = layout.box()
        stats_text = _ui_text(
            context,
            f"链 {chains} · 代理 {bodies} · 关节 {joints} · 碰撞体 {colliders}",
            f"Chains {chains} · Bodies {bodies} · Joints {joints} · Colliders {colliders}",
        )
        box.label(text=stats_text, icon="OUTLINER_OB_ARMATURE")
        settings = context.scene.rbs_settings
        xpbd_active = bool(getattr(settings, "gpu_preview_active", False))
        active_backend = str(getattr(settings, "gpu_active_backend", "") or "")
        status_row = box.row(align=True)
        if xpbd_active:
            backend_tag = "XPBD (GPU)" if active_backend == "XPBD_GPU" else "XPBD (GPU 回退)"
            status_row.label(
                text=_ui_text(context, f"状态：{backend_tag} 实时中", "Mode: XPBD (GPU) Live"),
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
        mute_row = status_row.row(align=True)
        mute_row.enabled = bodies > 0 and not has_baked_frames and not xpbd_active
        mute_row.operator(
            "rbs.toggle_physics_mute",
            text=_ui_text(
                context,
                "恢复物理" if physics_muted else "静音物理",
                "Unmute" if physics_muted else "Mute",
            ),
            icon="PLAY" if physics_muted else "PAUSE",
            depress=physics_muted,
        )
        if bodies > 0 and not has_baked_frames:
            solver_row = box.row(align=True)
            solver_row.prop(settings, "solver_backend", expand=True)
        if xpbd_active:
            perf_text = str(getattr(settings, "gpu_perf_summary", "") or "")
            if perf_text:
                box.label(text=perf_text, icon="TIME")


class AYARBS_PT_bake(bpy.types.Panel):
    bl_label = "Rigid-Body Cache Bake"
    bl_idname = "AYARBS_PT_bake"
    bl_parent_id = "AYARBS_PT_panel"
    bl_order = 0
    bl_space_type = _PANEL_SPACE["bl_space_type"]
    bl_region_type = _PANEL_SPACE["bl_region_type"]
    bl_category = _PANEL_SPACE["bl_category"]

    def draw(self, context):
        layout = self.layout
        settings = context.scene.rbs_settings
        col = layout.column(align=True)
        bake_box = col.box()
        cache = _rigid_body_cache_point_cache(context.scene)
        world = getattr(context.scene, "rigidbody_world", None)
        is_baked = bool(getattr(cache, "is_baked", False))
        is_baking = bool(getattr(cache, "is_baking", False))
        if world is None:
            bake_box.label(
                text=_ui_text(context, "尚未创建刚体世界", "No rigid-body world yet"),
                icon="INFO",
            )
        elif is_baking:
            bake_box.label(
                text=_ui_text(context, "正在烘焙…", "Baking…"),
                icon="TIME",
            )
        elif is_baked:
            bake_box.label(
                text=_ui_text(context, "缓存已烘焙", "Cache is baked"),
                icon="CHECKMARK",
            )
        else:
            bake_box.label(
                text=_ui_text(context, "缓存未烘焙", "Cache is not baked"),
                icon="INFO",
            )

        bake_row = bake_box.row(align=True)
        bake_row.enabled = not is_baking
        bake_row.operator(
            "rbs.bake_cache",
            text=_ui_text(context, "烘焙", "Bake"),
            icon="PHYSICS",
            depress=is_baked,
        )
        bake_row.operator(
            "rbs.delete_bake",
            text=_ui_text(context, "删除烘焙", "Delete Bake"),
            icon="TRASH",
        )

        estimate_button_row = bake_box.row(align=True)
        estimate_button_row.enabled = not is_baking
        estimate_button_row.operator(
            "rbs.estimate_bake",
            text=_ui_text(
                context,
                "预估耗时（预烘 5-10 帧）",
                "Estimate (probe 5-10 frames)",
            ),
            icon="TIME",
        )

        frame_row = bake_box.row(align=True)
        frame_row.prop(
            settings, "bake_frame_start",
            text=_ui_text(context, "起始帧", "Start"),
        )
        frame_row.prop(
            settings, "bake_frame_end",
            text=_ui_text(context, "结束帧", "End"),
        )
        preroll_row = bake_box.row(align=True)
        preroll_row.prop(
            settings, "bake_preroll_frames",
            text=_ui_text(context, "预热帧", "Preroll"),
        )
        preroll_row.operator(
            "rbs.sync_scene_frame_range",
            text=_ui_text(context, "同步时间轴", "Sync Timeline"),
            icon="PREVIEW_RANGE",
        )

        iteration_row = bake_box.row(align=True)
        iteration_row.prop(
            settings, "bake_substeps_per_frame",
            text=_ui_text(context, "每帧步数", "Substeps"),
        )
        iteration_row.prop(
            settings, "bake_solver_iterations",
            text=_ui_text(context, "求解器迭代", "Solver Iters"),
        )

        if settings.bake_frame_seconds > 0.0:
            fps = 1.0 / settings.bake_frame_seconds
            fps_label = _ui_text(context, f"{fps:.1f}帧/秒", f"{fps:.1f} fps")
            detail_text = f"{fps_label} · {settings.bake_estimate_text}" if settings.bake_estimate_text else fps_label
            estimate_row = bake_box.row(align=True)
            estimate_row.label(
                text=_ui_text(context, f"预估：{detail_text}", f"Est: {detail_text}"),
                icon="TIME",
            )
            if cache is not None:
                current_sig = _bake_estimate_signature(
                    context.scene, cache.frame_start, cache.frame_end, world
                )
                if settings.bake_estimate_signature and settings.bake_estimate_signature != current_sig:
                    bake_box.label(
                        text=_ui_text(
                            context,
                            "参数或范围已改，请重新预估",
                            "Settings/range changed - re-estimate",
                        ),
                        icon="ERROR",
                    )

        bake_box.separator()
        frames_running = bool(settings.frames_bake_running)
        frames_row = bake_box.row(align=True)
        frames_row.enabled = not is_baking and not frames_running
        frames_row.operator(
            "rbs.bake_to_frames",
            text=_ui_text(context, "烘焙到关键帧", "Bake to Frames"),
            icon="KEYFRAME",
        )
        frames_row.operator(
            "rbs.delete_frames_bake",
            text=_ui_text(context, "删除关键帧", "Delete Keyframes"),
            icon="TRASH",
        )

        combo_row = bake_box.row(align=True)
        combo_row.enabled = not is_baking and not frames_running
        combo_row.operator(
            "rbs.bake_cache_and_frames",
            text=_ui_text(context, "一键：缓存并转关键帧", "Bake Cache & Keyframes"),
            icon="REC",
        )

        opt_toggle = bake_box.row()
        opt_toggle.prop(
            settings,
            "show_frames_bake_options",
            text=_ui_text(context, "关键帧烘焙选项", "Keyframe Bake Options"),
            icon="TRIA_DOWN" if settings.show_frames_bake_options else "TRIA_RIGHT",
            emboss=False,
        )
        if settings.show_frames_bake_options:
            opt_col = bake_box.column(align=True)
            opt_col.enabled = not frames_running
            opt_col.prop(settings, "frames_bake_scope", text=_ui_text(context, "范围", "Scope"))
            opt_col.prop(settings, "frames_bake_step", text=_ui_text(context, "采样步长", "Frame Step"))
            opt_row = opt_col.row(align=True)
            opt_row.prop(settings, "frames_bake_rotation_only", text=_ui_text(context, "仅旋转", "Rotation Only"), toggle=True)
            opt_row.prop(settings, "frames_bake_new_action", text=_ui_text(context, "新动作", "New Action"), toggle=True)

        stop_row = bake_box.row(align=True)
        stop_row.enabled = frames_running
        stop_row.operator(
            "rbs.stop_frames_bake",
            text=_ui_text(context, "停止关键帧烘焙", "Stop Bake to Frames"),
            icon="CANCEL",
        )
        if frames_running or settings.frames_bake_status:
            progress_row = bake_box.row()
            progress_row.progress(
                factor=settings.frames_bake_progress,
                type="BAR",
                text=settings.frames_bake_status,
            )

        visibility_row = col.row(align=True)
        visibility_row.operator(
            "rbs.toggle_body_proxies",
            text=_ui_text(context, "代理显隐", "Proxies"),
            icon="HIDE_OFF" if settings.bodies_visible else "HIDE_ON",
        )
        visibility_row.operator(
            "rbs.toggle_colliders",
            text=_ui_text(context, "碰撞体显隐", "Colliders"),
            icon="HIDE_OFF" if settings.colliders_visible else "HIDE_ON",
        )
        visibility_row.operator(
            "rbs.reset_body_positions",
            text=_ui_text(context, "重置位置", "Reset"),
            icon="FILE_REFRESH",
        )


class AYARBS_PT_chain(bpy.types.Panel):
    bl_label = "Rigid-Body Bone Chain"
    bl_idname = "AYARBS_PT_chain"
    bl_parent_id = "AYARBS_PT_panel"
    bl_order = 1
    bl_space_type = _PANEL_SPACE["bl_space_type"]
    bl_region_type = _PANEL_SPACE["bl_region_type"]
    bl_category = _PANEL_SPACE["bl_category"]

    def draw(self, context):
        layout = self.layout
        settings = context.scene.rbs_settings
        col = layout.column(align=True)

        preset_box = col.box()
        preset_box.label(text=_ui_text(context, "刚体链参数预设", "Rigid-Body Chain Presets"))
        preset_box.prop(settings, "chain_preset", text=_ui_text(context, "选择预设", "Preset"))
        preset_row = preset_box.row(align=True)
        preset_row.prop(settings, "chain_preset_name", text=_ui_text(context, "名称", "Name"))
        preset_row.operator("rbs.add_chain_preset", text=_ui_text(context, "保存", "Save"), icon="ADD")
        manage_row = preset_box.row(align=True)
        del_sub = manage_row.row(align=True)
        del_sub.enabled = _selected_user_preset_index(settings) >= 0
        del_sub.operator(
            "rbs.remove_chain_preset",
            text=_ui_text(context, "删除预设", "Delete"),
            icon="TRASH",
        )
        manage_row.operator(
            "rbs.reset_chain_defaults",
            text=_ui_text(context, "恢复默认", "Defaults"),
            icon="LOOP_BACK",
        )
        io_row = preset_box.row(align=True)
        io_row.operator(
            "rbs.export_chain_presets",
            text=_ui_text(context, "导出 JSON", "Export JSON"),
            icon="EXPORT",
        )
        io_row.operator(
            "rbs.import_chain_presets",
            text=_ui_text(context, "导入 JSON", "Import JSON"),
            icon="IMPORT",
        )

        col.prop(settings, "chain_radius", text=_ui_text(context, "刚体半径", "Body Radius"))
        col.prop(settings, "body_length_scale", text=_ui_text(context, "刚体长度比例", "Body Length Scale"))
        col.prop(settings, "mass", text=_ui_text(context, "质量", "Mass"))
        col.prop(settings, "linear_damping", text=_ui_text(context, "线性阻尼", "Linear Damping"))
        col.prop(settings, "angular_damping", text=_ui_text(context, "角阻尼", "Angular Damping"))
        col.prop(settings, "follow_strength", text=_ui_text(context, "根骨骼跟随强度", "Root Follow Strength"))
        col.prop(settings, "spring_stiffness", text=_ui_text(context, "链条弹簧刚度", "Chain Spring Stiffness"))
        col.prop(settings, "spring_damping", text=_ui_text(context, "链条弹簧阻尼", "Chain Spring Damping"))

        # Maximum Rotation Angle (Anti-Explosion) Box
        col.separator()
        angle_box = col.box()
        angle_hdr = angle_box.row(align=True)
        angle_hdr.prop(
            settings,
            "show_angle_limit_settings",
            text=_ui_text(context, "最大旋转角度（防炸开）", "Max Rotation Angle (Anti-Explode)"),
            icon="TRIA_DOWN" if settings.show_angle_limit_settings else "TRIA_RIGHT",
            emboss=False,
        )
        angle_hdr.prop(settings, "use_angle_limit", text="")
        if settings.show_angle_limit_settings:
            angle_col = angle_box.column(align=True)
            angle_col.prop(
                settings,
                "angular_spring_scale",
                text=_ui_text(context, "角度弹簧倍率", "Angular Spring Scale"),
            )
            lim_col = angle_col.column(align=True)
            lim_col.enabled = bool(settings.use_angle_limit)
            lim_col.prop(
                settings,
                "max_swing_angle",
                text=_ui_text(context, "最大摆动角 (X/Z)", "Max Swing (X/Z)"),
            )
            lim_col.prop(
                settings,
                "max_twist_angle",
                text=_ui_text(context, "最大扭转角 (Y ≤ 85°)", "Max Twist (Y ≤ 85°)"),
            )
            angle_col.prop(
                settings,
                "use_pose_angle_clamp",
                text=_ui_text(context, "骨骼硬钳位兜底（防爆飞/防脱节）", "Hard Pose Clamp Fallback"),
            )

        # Root-to-Tip Taper Box
        taper_box = col.box()
        taper_hdr = taper_box.row()
        taper_hdr.prop(
            settings,
            "show_taper_settings",
            text=_ui_text(context, "根到梢参数渐变（末端倍率）", "Root-to-Tip Taper"),
            icon="TRIA_DOWN" if settings.show_taper_settings else "TRIA_RIGHT",
            emboss=False,
        )
        if settings.show_taper_settings:
            taper_col = taper_box.column(align=True)
            taper_col.prop(settings, "taper_radius_tip", text=_ui_text(context, "末端半径倍率", "Tip Radius"))
            taper_col.prop(settings, "taper_mass_tip", text=_ui_text(context, "末端质量倍率", "Tip Mass"))
            taper_col.prop(settings, "taper_stiffness_tip", text=_ui_text(context, "末端刚度倍率", "Tip Stiffness"))
            taper_col.prop(settings, "taper_swing_tip", text=_ui_text(context, "末端摆动角倍率", "Tip Swing Angle"))

        col.separator()
        col.label(
            text=_ui_text(
                context,
                "碰撞层（只影响代理之间；碰撞体自动全包容）",
                "Collision Layers (proxies only; colliders cover all)",
            )
        )
        layer_grid = col.grid_flow(
            row_major=True, columns=10, even_columns=True, even_rows=True, align=True
        )
        for index in range(MAX_COLLISION_BITS):
            cell = layer_grid.row(align=True)
            cell.scale_x = 0.9
            cell.scale_y = 0.85
            cell.prop(
                settings,
                "chain_collision_layers",
                index=index,
                text=str(index + 1),
                toggle=True,
            )
        layer_row = col.row(align=True)
        layer_row.label(
            text=_ui_text(context, "已选", "Selected")
            + f": {_collision_layer_summary()}"
        )
        layer_row.operator(
            "rbs.apply_collision_layers",
            text=_ui_text(context, "应用碰撞层", "Apply Layers"),
            icon="CHECKMARK",
        )

        col.separator()
        tune_row = col.row(align=True)
        tune_row.operator(
            "rbs.pick_chain_settings",
            text=_ui_text(context, "吸取选中链参数", "Pick Chain"),
            icon="EYEDROPPER",
        )
        tune_row.operator(
            "rbs.apply_chain_settings",
            text=_ui_text(context, "应用参数到选中链", "Apply to Chain"),
            icon="CHECKMARK",
        )

        row = col.row(align=True)
        row.operator(
            "rbs.build_chain",
            text=_ui_text(context, "创建骨骼链刚体", "Create Rigid-Body Chain"),
            icon="PHYSICS",
        )
        row.operator(
            "rbs.reset_body_positions",
            text=_ui_text(context, "重置刚体位置", "Reset Positions"),
            icon="FILE_REFRESH",
        )
        del_sel_row = col.row(align=True)
        del_sel_row.operator(
            "rbs.remove_chain_selected",
            text=_ui_text(context, "删除选中骨骼刚体", "Delete Selected Bone Chain"),
            icon="TRASH",
        )

        preview_modifiers = _bound_subsurf_modifiers(context.object)
        preview_row = col.row()
        preview_row.enabled = bool(preview_modifiers)
        preview_row.operator(
            "rbs.optimize_baked_preview",
            text=_ui_text(context, "优化烘焙预览", "Optimize Baked Preview"),
            icon="MOD_SUBSURF",
            depress=bool(preview_modifiers)
            and all(not modifier.use_limit_surface for _mesh, modifier in preview_modifiers),
        )


class AYARBS_PT_damped_follow(bpy.types.Panel):
    bl_label = "Damped Follow"
    bl_idname = "AYARBS_PT_damped_follow"
    bl_parent_id = "AYARBS_PT_panel"
    bl_order = 2
    bl_options = {"DEFAULT_CLOSED"}
    bl_space_type = _PANEL_SPACE["bl_space_type"]
    bl_region_type = _PANEL_SPACE["bl_region_type"]
    bl_category = _PANEL_SPACE["bl_category"]

    def draw(self, context):
        layout = self.layout
        settings = context.scene.rbs_settings
        col = layout.column(align=True)
        col.prop(settings, "damped_follow_strength", text=_ui_text(context, "跟随强度", "Follow Strength"))
        col.operator(
            "rbs.create_damped_follow",
            text=_ui_text(context, "创建/覆盖阻尼跟随", "Create/Override Damped Follow"),
            icon="CONSTRAINT_BONE",
        )


class AYARBS_PT_ik(bpy.types.Panel):
    bl_label = "IK Bone Chain"
    bl_idname = "AYARBS_PT_ik"
    bl_parent_id = "AYARBS_PT_panel"
    bl_order = 3
    bl_options = {"DEFAULT_CLOSED"}
    bl_space_type = _PANEL_SPACE["bl_space_type"]
    bl_region_type = _PANEL_SPACE["bl_region_type"]
    bl_category = _PANEL_SPACE["bl_category"]

    def draw(self, context):
        layout = self.layout
        settings = context.scene.rbs_settings
        col = layout.column(align=True)
        col.prop(
            settings,
            "ik_shape_size",
            text=_ui_text(context, "IK自定义物体缩放", "IK Custom Object Scale"),
        )
        col.operator(
            "rbs.create_ik_chain",
            text=_ui_text(context, "创建IK骨骼链", "Create IK Bone Chain"),
            icon="CONSTRAINT_BONE",
        )
        col.operator(
            "rbs.remove_ik_selected",
            text=_ui_text(context, "删除当前骨骼IK", "Delete Selected Bone IK"),
            icon="TRASH",
        )


class AYARBS_PT_colliders(bpy.types.Panel):
    bl_label = "Bone Colliders"
    bl_idname = "AYARBS_PT_colliders"
    bl_parent_id = "AYARBS_PT_panel"
    bl_order = 4
    bl_options = {"DEFAULT_CLOSED"}
    bl_space_type = _PANEL_SPACE["bl_space_type"]
    bl_region_type = _PANEL_SPACE["bl_region_type"]
    bl_category = _PANEL_SPACE["bl_category"]

    def draw(self, context):
        layout = self.layout
        settings = context.scene.rbs_settings
        col = layout.column(align=True)
        col.prop(settings, "collider_radius", text=_ui_text(context, "碰撞体半径", "Collider Radius"))
        col.prop(settings, "collider_shape", text=_ui_text(context, "碰撞形状", "Collider Shape"))
        col.operator(
            "rbs.add_colliders",
            text=_ui_text(context, "添加碰撞体", "Add Colliders"),
            icon="MESH_UVSPHERE",
        )
        col.operator(
            "rbs.remove_colliders_selected",
            text=_ui_text(context, "删除当前骨骼碰撞体", "Delete Selected Bone Colliders"),
            icon="TRASH",
        )


class AYARBS_PT_rotation_transfer(bpy.types.Panel):
    bl_label = "Rotation Transfer"
    bl_idname = "AYARBS_PT_rotation_transfer"
    bl_parent_id = "AYARBS_PT_panel"
    bl_order = 5
    bl_options = {"DEFAULT_CLOSED"}
    bl_space_type = _PANEL_SPACE["bl_space_type"]
    bl_region_type = _PANEL_SPACE["bl_region_type"]
    bl_category = _PANEL_SPACE["bl_category"]

    def draw(self, context):
        layout = self.layout
        row = layout.row(align=True)
        row.operator("rbs.add_rotation_transfer", text=_ui_text(context, "添加", "Add"), icon="CONSTRAINT_BONE")
        row.operator("rbs.remove_rotation_transfer", text=_ui_text(context, "删除", "Delete"), icon="TRASH")


class AYARBS_PT_gpu_solver(bpy.types.Panel):
    bl_label = "GPU XPBD Solver"
    bl_idname = "AYARBS_PT_gpu_solver"
    bl_parent_id = "AYARBS_PT_panel"
    bl_order = 6
    bl_options = {"DEFAULT_CLOSED"}
    bl_space_type = _PANEL_SPACE["bl_space_type"]
    bl_region_type = _PANEL_SPACE["bl_region_type"]
    bl_category = _PANEL_SPACE["bl_category"]

    def draw(self, context):
        s = context.scene.rbs_settings
        layout = self.layout
        layout.prop(s, "solver_backend", text=_ui_text(context, "解算后端", "Backend"))
        layout.prop(s, "gpu_quality_preset", text=_ui_text(context, "质量预设", "Preset"))
        layout.prop(s, "gpu_preview_mode", text=_ui_text(context, "预览模式", "Preview Mode"))
        layout.prop(s, "gpu_pose_smoothing", text=_ui_text(context, "平滑滤波", "Smoothing"), slider=True)
        layout.prop(s, "gpu_live_drag", text=_ui_text(context, "拖拽实时甩动", "Live Drag"))
        if s.gpu_quality_preset == "CUSTOM":
            row = layout.row(align=True)
            row.prop(s, "gpu_substeps", text=_ui_text(context, "子步", "Substeps"))
            row.prop(s, "gpu_constraint_iters", text=_ui_text(context, "迭代", "Iters"))
            layout.prop(s, "gpu_joint_damping", text=_ui_text(context, "关节速度阻尼", "Joint Damp"))
        box = layout.box()
        box.label(text=_ui_text(context, "Unity 同源 XPBD 参数", "Shared XPBD Calibration"))
        row = box.row(align=True)
        row.prop(s, "gpu_lin_stiff_scale", text=_ui_text(context, "线刚度", "Lin K"))
        row.prop(s, "gpu_ang_stiff_scale", text=_ui_text(context, "角刚度", "Ang K"))
        row = box.row(align=True)
        row.prop(s, "gpu_damping_scale", text=_ui_text(context, "阻尼", "Damp"))
        row.prop(s, "gpu_inertia_inflation", text=_ui_text(context, "惯性下限", "Inertia"))

        row = layout.row(align=True)
        toggle_label = (
            _ui_text(context, "停止 GPU 预览 (切回 Bullet)", "Stop GPU Preview")
            if s.gpu_preview_active
            else _ui_text(context, "启动 GPU 实时预览", "Start GPU Preview")
        )
        row.operator(
            "rbs.gpu_toggle_preview",
            text=toggle_label,
            icon="PAUSE" if s.gpu_preview_active else "PLAY",
            depress=bool(s.gpu_preview_active),
        )
        row.operator("rbs.gpu_reset_state", text=_ui_text(context, "重置", "Reset"), icon="LOOP_BACK")
        layout.operator("rbs.gpu_bake_to_frames", text=_ui_text(context, "GPU 极速烘焙关键帧", "GPU Batch Bake Keys"), icon="KEYTYPE_KEYFRAME_VEC")
        if s.gpu_preview_active or s.gpu_active_backend:
            info_box = layout.box()
            if s.gpu_preview_active:
                rbw = getattr(context.scene, "rigidbody_world", None)
                bullet_state = (
                    _ui_text(context, "Bullet 已自动暂停", "Bullet paused")
                    if (rbw is None or not rbw.enabled)
                    else _ui_text(context, "警告：Bullet 仍在运行", "Warn: Bullet active")
                )
                info_box.label(
                    text=f"{_ui_text(context, '运行中', 'Live')}: {s.gpu_active_backend} · {bullet_state}",
                    icon="SHADERFX",
                )
            else:
                info_box.label(
                    text=f"{_ui_text(context, '未运行（上次后端', 'Idle (last')}: {s.gpu_active_backend}{_ui_text(context, '）', ')')}",
                    icon="INFO",
                )
            if s.gpu_perf_summary:
                info_box.label(text=s.gpu_perf_summary, icon="TIME")


class AYARBS_PT_unity_bridge(bpy.types.Panel):
    bl_label = "Unity GPU Bridge"
    bl_idname = "AYARBS_PT_unity_bridge"
    bl_parent_id = "AYARBS_PT_panel"
    bl_order = 7
    bl_options = {"DEFAULT_CLOSED"}
    bl_space_type = _PANEL_SPACE["bl_space_type"]
    bl_region_type = _PANEL_SPACE["bl_region_type"]
    bl_category = _PANEL_SPACE["bl_category"]

    def draw(self, context):
        settings = context.scene.rbs_settings
        layout = self.layout
        for prop, zh, en in (("unity_export_dir", "导出目录", "Output Directory"), ("unity_base_name", "文件名", "Base Name"), ("unity_model_format", "模型格式", "Model Format"), ("unity_convention", "坐标约定", "Convention"), ("unity_pose_source", "姿态来源", "Pose Source"), ("unity_include_vanilla", "包含原生刚体", "Include Vanilla"), ("unity_export_animations", "导出动画", "Export Animations"), ("unity_binary_threshold", "二进制阈值", "Binary Threshold")):
            layout.prop(settings, prop, text=_ui_text(context, zh, en))
        layout.operator("rbs.validate_unity_bridge", text=_ui_text(context, "验证", "Validate"), icon="CHECKMARK")
        layout.operator("rbs.export_unity_bridge", text=_ui_text(context, "导出模型 + .rbsb", "Export Model + .rbsb"), icon="EXPORT")
        layout.operator("rbs.export_unity_physics_only", text=_ui_text(context, "仅导出 .rbsb", "Export .rbsb Only"), icon="PHYSICS")
        box = layout.box()
        box.label(text=settings.unity_last_report_summary or _ui_text(context, "尚未验证", "Not validated"))
        box.label(text=f"Errors {settings.unity_last_report_errors} · Warnings {settings.unity_last_report_warnings}")
        if settings.unity_last_export_path:
            box.label(text=settings.unity_last_export_path, icon="FILE")


class AYARBS_PT_remove_all(bpy.types.Panel):
    bl_label = "Delete All"
    bl_idname = "AYARBS_PT_remove_all"
    bl_parent_id = "AYARBS_PT_panel"
    bl_order = 8
    bl_options = {"DEFAULT_CLOSED"}
    bl_space_type = _PANEL_SPACE["bl_space_type"]
    bl_region_type = _PANEL_SPACE["bl_region_type"]
    bl_category = _PANEL_SPACE["bl_category"]

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        row = col.row(align=True)
        row.operator("rbs.remove_chain", text=_ui_text(context, "删除刚体链", "Delete Rigid-Body Chains"), icon="TRASH")
        row.operator("rbs.remove_colliders", text=_ui_text(context, "删除碰撞体", "Delete Bone Colliders"), icon="TRASH")
        row = col.row(align=True)
        row.operator("rbs.remove_ik", text=_ui_text(context, "删除所有IK骨骼", "Delete All IK Bones"), icon="TRASH")
        row.operator(
            "rbs.remove_all_rotation_transfer",
            text=_ui_text(context, "删除所有旋转传递", "Delete All Rotation Transfer"),
            icon="TRASH",
        )
