"""Sidebar layout for Rigid Body Simulation.

The sidebar is split into collapsible sub-panels, the same interaction MMD Tools
uses: the parent panel is the "Rigid Body Simulation" tab and every feature is a
child section whose header can be clicked to collapse or expand it.  The bake
section is open by default because it is the one a user reaches for most, and the
proxy/collider visibility toggles live there so the chain and the obstacles can be
shown or hidden without hunting through the other sections.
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
        # The sidebar is useful for inspecting settings and managing generated
        # data in Object/Edit/Pose mode. Individual creation operators keep
        # their own Pose-mode polls, so showing the panel does not make an
        # invalid operation executable in another mode.
        obj = getattr(context, "object", None)
        return obj is not None and obj.type == "ARMATURE"

    def draw(self, context):
        # All content lives in the sub-panels below.
        self.layout.label(text=_ui_text(context, "展开下面的分区使用", "Open a section below"))


class AYARBS_PT_bake(bpy.types.Panel):
    bl_label = "刚体缓存烘焙"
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
        iteration_row = bake_box.row(align=True)
        iteration_row.prop(
            settings, "bake_substeps_per_frame",
            text=_ui_text(context, "每帧步数", "Substeps"),
        )
        iteration_row.prop(
            settings, "bake_solver_iterations",
            text=_ui_text(context, "求解器迭代", "Solver Iters"),
        )
        # The prediction is measured by a short probe bake, so it is shown before
        # the bake starts (the interface is frozen while a main-thread bake runs).
        if settings.bake_frame_seconds > 0.0:
            estimate_row = bake_box.row(align=True)
            estimate_row.label(
                text=_ui_text(context, "预估", "Est."),
                icon="TIME",
            )
            estimate_row.label(text=f"{1.0 / settings.bake_frame_seconds:.1f}帧/秒")
            if settings.bake_estimate_text:
                estimate_row.label(text=settings.bake_estimate_text)
            if cache is not None:
                current_frames = int(cache.frame_end) - int(cache.frame_start) + 1
                if settings.bake_estimate_frames != current_frames:
                    bake_box.label(
                        text=_ui_text(
                            context,
                            "帧范围已改，请重新预估",
                            "Range changed - re-estimate",
                        ),
                        icon="ERROR",
                    )
        # Bake the simulation onto keyframes so the result can be exported as
        # animation.  This one runs frame by frame from a timer, so the sidebar
        # keeps updating and the whole thing can be stopped mid-way.
        frames_running = bool(settings.frames_bake_running)
        # Start/Delete share one row and are disabled while a job runs, but Stop
        # must live in its own row: disabling a row also disables every button
        # inside it, which made Stop unclickable exactly when it was needed.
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
        stop_row = bake_box.row(align=True)
        # Only meaningful while a job is running; the operator's poll enforces the
        # same rule, and stating it here keeps the button visibly greyed when idle.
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
        # Quick visibility toggles: keeping them beside the bake controls means
        # the chain and the obstacles can be shown or hidden in one click.
        visibility_row = col.row(align=True)
        visibility_row.operator(
            "rbs.toggle_body_proxies",
            text=_ui_text(context, "代理显示/隐藏", "Show/Hide Proxies"),
            icon="HIDE_OFF" if settings.bodies_visible else "HIDE_ON",
        )
        visibility_row.operator(
            "rbs.toggle_colliders",
            text=_ui_text(context, "碰撞体显示/隐藏", "Show/Hide Colliders"),
            icon="HIDE_OFF" if settings.colliders_visible else "HIDE_ON",
        )


class AYARBS_PT_chain(bpy.types.Panel):
    bl_label = "骨骼链刚体"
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
        preset_row.operator("rbs.add_chain_preset", text=_ui_text(context, "添加", "Add"), icon="ADD")
        delete_row = preset_box.row(align=True)
        delete_row.operator(
            "rbs.remove_chain_preset",
            text=_ui_text(context, "删除预设", "Delete Preset"),
            icon="TRASH",
        )
        delete_row.enabled = _selected_user_preset_index(settings) >= 0
        col.prop(settings, "chain_radius", text=_ui_text(context, "刚体半径", "Body Radius"))
        col.prop(settings, "body_length_scale", text=_ui_text(context, "刚体长度比例", "Body Length Scale"))
        col.prop(settings, "mass", text=_ui_text(context, "质量", "Mass"))
        col.prop(settings, "linear_damping", text=_ui_text(context, "线性阻尼", "Linear Damping"))
        col.prop(settings, "angular_damping", text=_ui_text(context, "角阻尼", "Angular Damping"))
        col.prop(settings, "follow_strength", text=_ui_text(context, "根骨骼跟随强度", "Root Follow Strength"))
        col.prop(settings, "spring_stiffness", text=_ui_text(context, "链条弹簧刚度", "Chain Spring Stiffness"))
        col.prop(settings, "spring_damping", text=_ui_text(context, "链条弹簧阻尼", "Chain Spring Damping"))
        col.separator()
        col.label(
            text=_ui_text(
                context,
                "碰撞层（只影响代理之间；碰撞体自动全包容）",
                "Collision Layers (proxies only; colliders cover all)",
            )
        )
        # Blender's own rigid-body collision selector is a compact grid of small
        # toggles; the same shape keeps twenty layers readable in a narrow sidebar
        # instead of one full-width row of twenty buttons.  Each element of the
        # array property is drawn on its own with ``index`` and numbered so the
        # active layers can be read at a glance.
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
            text=_ui_text(context, "应用到选中骨骼", "Apply to Selected"),
            icon="CHECKMARK",
        )
        row = col.row(align=True)
        row.operator("rbs.build_chain", text=_ui_text(context, "创建骨骼链刚体", "Create Rigid-Body Chain"), icon="PHYSICS")
        row.operator(
            "rbs.reset_body_positions",
            text=_ui_text(context, "重置刚体位置", "Reset Body Positions"),
            icon="FILE_REFRESH",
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
    bl_label = "阻尼跟随"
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
    bl_label = "IK骨骼链"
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
    bl_label = "骨骼碰撞体"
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
    bl_label = "旋转传递"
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


class AYARBS_PT_remove_all(bpy.types.Panel):
    bl_label = "删除所有"
    bl_idname = "AYARBS_PT_remove_all"
    bl_parent_id = "AYARBS_PT_panel"
    bl_order = 6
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
