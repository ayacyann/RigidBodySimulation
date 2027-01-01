"""v1.2.0 feature module; class bodies are kept behavior-compatible."""
from bpy.props import (
    BoolProperty,
    BoolVectorProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from .core import *

def _cb_bullet_drape(self, context):
    _sync_bullet_drape(self.id_data)


def _cb_solver_backend(self, context):
    from .gpu_solver import on_solver_backend_updated
    on_solver_backend_updated(self, context)


def _cb_gpu_live_drag(self, context):
    from .gpu_solver import on_gpu_live_drag_updated
    on_gpu_live_drag_updated(self, context)


def _cb_gpu_preview_mode(self, context):
    from .gpu_solver import on_gpu_preview_mode_updated
    on_gpu_preview_mode_updated(self, context)


def _cb_gpu_xpbd_params(self, context):
    from .gpu_solver import on_gpu_xpbd_params_updated
    from .unity_livelink import notify_livelink_dirty
    on_gpu_xpbd_params_updated(self, context)
    notify_livelink_dirty("PARAM")


def _cb_distance_limit_params_updated(self, context):
    from .selection_sync import is_syncing_selection_ui
    if is_syncing_selection_ui():
        return
    from .gpu_solver import _tag_all_view3d_redraw, refresh_active_gpu_session
    from .unity_livelink import notify_livelink_dirty
    refresh_active_gpu_session(context)
    notify_livelink_dirty("TOPOLOGY")
    _tag_all_view3d_redraw()


def _cb_distance_limit_lines_updated(self, context):
    from .distance_limit import ensure_distance_overlay_handler
    from .gpu_solver import _tag_all_view3d_redraw
    if bool(getattr(self, "show_distance_limit_lines", False)):
        ensure_distance_overlay_handler()
    _tag_all_view3d_redraw()


def _cb_gpu_auto_hide_proxies(self, context):
    from .gpu_solver import on_gpu_auto_hide_proxies_updated
    on_gpu_auto_hide_proxies_updated(self, context)


def _make_sync_prop_cb(prop_name, livelink=False):
    def _cb(self, context):
        from .selection_sync import clear_mixed_field, is_syncing_selection_ui
        if is_syncing_selection_ui():
            return
        clear_mixed_field(prop_name)
        if livelink:
            from .unity_livelink import on_livelink_slider_updated
            on_livelink_slider_updated(self, context)
    return _cb


_UI_COLLIDER_SHAPE_MIXED_ITEMS_REF = []


def _ui_collider_shape_mixed_items(self, context):
    """Mixed-state dropdown proxy for collider shape (keeps real Enum clean)."""
    global _UI_COLLIDER_SHAPE_MIXED_ITEMS_REF
    _UI_COLLIDER_SHAPE_MIXED_ITEMS_REF = [
        ("MIXED", "-", _ui_text(context, "多个碰撞体形状不同，保持不变或选择具体形状统一修改", "Mixed collider shapes")),
        ("BOX", _ui_text(context, "盒体", "Box"), ""),
        ("CAPSULE", _ui_text(context, "胶囊", "Capsule"), ""),
        ("SPHERE", _ui_text(context, "球体", "Sphere"), ""),
    ]
    return _UI_COLLIDER_SHAPE_MIXED_ITEMS_REF


def _cb_collider_shape_mixed(self, context):
    from .selection_sync import clear_mixed_field, is_syncing_selection_ui
    if is_syncing_selection_ui():
        return
    val = str(getattr(self, "ui_collider_shape_mixed", "MIXED"))
    if val in {"BOX", "CAPSULE", "SPHERE"}:
        clear_mixed_field("collider_shape")
        self.collider_shape = val


def _cb_livelink_world_param(self, context):
    from .unity_livelink import notify_livelink_dirty
    notify_livelink_dirty("PARAM")


class AYARBS_ChainPreset(bpy.types.PropertyGroup):
    """A user preset stored in the .blend scene (all 25 chain-panel fields)."""

    preset_name: StringProperty(name="预设名称", default="", description="Custom Preset Name")
    chain_radius: FloatProperty(default=0.01, min=0.001, unit="LENGTH", description="Body Radius")
    body_length_scale: FloatProperty(default=0.85, min=0.1, max=1.0, description="Body Length Scale")
    mass: FloatProperty(default=0.5, min=0.001, description="Mass")
    linear_damping: FloatProperty(default=0.85, min=0.0, max=1.0, description="Linear Damping")
    angular_damping: FloatProperty(default=0.45, min=0.0, max=1.0, description="Angular Damping")
    follow_strength: FloatProperty(default=0.5, min=0.0, max=1.0, description="Root Follow Strength")
    spring_stiffness: FloatProperty(default=10.0, min=1.0, max=100.0, description="Chain Spring Stiffness")
    spring_damping: FloatProperty(default=7.5, min=1.0, max=100.0, description="Chain Spring Damping")
    angular_spring_scale: FloatProperty(default=1.0, min=0.0, max=5.0, soft_min=0.0, soft_max=2.0, step=1, precision=3, description="Multiplier separating angular spring stiffness/damping from linear anti-stretch springs (0.000 = off for pure-gravity drape)")
    use_angle_limit: BoolProperty(default=True, description="Enable angular rotation limits on chain joints to prevent physics explosions")
    max_swing_angle: FloatProperty(default=math.radians(45.0), min=0.0, max=MAX_SWING_ANGLE_RAD, subtype="ANGLE", unit="ROTATION", description="Maximum bend (swing) angle around local X/Z axes per joint")
    max_twist_angle: FloatProperty(default=math.radians(15.0), min=0.0, max=MAX_TWIST_ANGLE_RAD, subtype="ANGLE", unit="ROTATION", description="Maximum twist angle around bone local Y axis (capped at 85° to avoid Bullet gimbal lock)")
    use_pose_angle_clamp: BoolProperty(default=False, description="Add a local LIMIT_ROTATION constraint on simulated pose bones as a hard fallback if Bullet spikes")
    taper_radius_tip: FloatProperty(default=1.0, min=0.1, max=3.0, description="Tip multiplier for body radius from chain root (1.0) to tip")
    taper_mass_tip: FloatProperty(default=1.0, min=0.05, max=3.0, description="Tip multiplier for body mass from chain root (1.0) to tip")
    taper_stiffness_tip: FloatProperty(default=1.0, min=0.05, max=3.0, description="Tip multiplier for spring stiffness from chain root (1.0) to tip")
    taper_swing_tip: FloatProperty(default=1.0, min=0.2, max=3.0, description="Tip multiplier for max swing angle from chain root (1.0) to tip")
    chain_collision_layers: BoolVectorProperty(
        name="碰撞层",
        size=MAX_COLLISION_BITS,
        default=[index == RBS_COLLISION_BIT for index in range(MAX_COLLISION_BITS)],
        description="Collision Layers",
    )
    distance_limit_match_mode: EnumProperty(
        name="距离匹配方式",
        items=(
            ("CHAIN_NEAREST", "空间最近邻（同编号）", ""),
            ("CHAIN_NUMBER", "按编号匹配（自动近邻）", ""),
            ("CHAIN_ORDER", "按顺序匹配（自动近邻）", ""),
            ("SELECTED_PAIR", "仅选中两骨", ""),
        ),
        default="CHAIN_NEAREST",
    )
    distance_limit_multiplier: FloatProperty(default=1.2, min=0.1, max=10.0)
    distance_limit_min_multiplier: FloatProperty(default=0.5, min=0.0, max=1.0)
    distance_limit_neighbor_count: IntProperty(default=2, min=1, max=6)
    distance_limit_close_loop: BoolProperty(default=False)
    distance_limit_tail_guard: BoolProperty(default=True)
    distance_limit_layered_mesh: BoolProperty(default=False)

class AYARBS_Settings(bpy.types.PropertyGroup):
    chain_radius: FloatProperty(name="刚体半径", default=0.01, min=0.001, unit="LENGTH", description="Body Radius", update=_make_sync_prop_cb("chain_radius"))
    body_length_scale: FloatProperty(name="刚体长度比例", default=0.85, min=0.1, max=1.0, description="Body Length Scale", update=_make_sync_prop_cb("body_length_scale"))
    # The first menu item is the built-in Default preset; matching the property
    # defaults keeps the initial panel selection and visible values consistent.
    mass: FloatProperty(name="质量", default=0.5, min=0.001, description="Mass", update=_make_sync_prop_cb("mass", livelink=True))
    linear_damping: FloatProperty(name="线性阻尼", default=0.85, min=0.0, max=1.0, description="Linear Damping", update=_make_sync_prop_cb("linear_damping", livelink=True))
    angular_damping: FloatProperty(name="角阻尼", default=0.45, min=0.0, max=1.0, description="Angular Damping", update=_make_sync_prop_cb("angular_damping", livelink=True))
    follow_strength: FloatProperty(name="根骨骼跟随强度", default=0.5, min=0.0, max=1.0, description="Root Follow Strength", update=_make_sync_prop_cb("follow_strength", livelink=True))
    chain_collision_layers: BoolVectorProperty(
        name="碰撞层",
        size=MAX_COLLISION_BITS,
        default=[index == RBS_COLLISION_BIT for index in range(MAX_COLLISION_BITS)],
        description=(
            "Blender collision layers used for newly created chains and their "
            "colliders; several layers may be selected. Defaults to the last "
            "layer, which is what earlier versions used for every generated body"
        ),
        update=_make_sync_prop_cb("chain_collision_layers", livelink=True),
    )
    damped_follow_strength: FloatProperty(name="阻尼跟随强度", default=0.5, min=0.0, max=1.0, description="Damped Follow Strength", update=_make_sync_prop_cb("damped_follow_strength"))
    spring_stiffness: FloatProperty(name="链条弹簧刚度", default=10.0, min=1.0, max=100.0, description="Chain Spring Stiffness", update=_make_sync_prop_cb("spring_stiffness", livelink=True))
    spring_damping: FloatProperty(name="链条弹簧阻尼", default=7.5, min=1.0, max=100.0, description="Chain Spring Damping", update=_make_sync_prop_cb("spring_damping", livelink=True))
    angular_spring_scale: FloatProperty(name="角度弹簧倍率", default=1.0, min=0.0, max=5.0, soft_min=0.0, soft_max=2.0, step=1, precision=3, description="Multiplier separating angular spring stiffness/damping from linear anti-stretch springs (0.000 = off for pure-gravity drape)", update=_make_sync_prop_cb("angular_spring_scale", livelink=True))
    use_angle_limit: BoolProperty(name="启用最大旋转角度", default=True, description="Enable angular rotation limits on chain joints to prevent physics explosions", update=_make_sync_prop_cb("use_angle_limit", livelink=True))
    max_swing_angle: FloatProperty(name="最大摆动角度", default=math.radians(45.0), min=0.0, max=MAX_SWING_ANGLE_RAD, subtype="ANGLE", unit="ROTATION", description="Maximum bend (swing) angle around local X/Z axes per joint", update=_make_sync_prop_cb("max_swing_angle", livelink=True))
    max_twist_angle: FloatProperty(name="最大扭转角度", default=math.radians(15.0), min=0.0, max=MAX_TWIST_ANGLE_RAD, subtype="ANGLE", unit="ROTATION", description="Maximum twist angle around bone local Y axis (capped at 85° to avoid Bullet gimbal lock)", update=_make_sync_prop_cb("max_twist_angle", livelink=True))
    use_pose_angle_clamp: BoolProperty(name="骨骼角度硬钳位兜底", default=False, description="Add a local LIMIT_ROTATION constraint on simulated pose bones as a hard fallback if Bullet spikes", update=_make_sync_prop_cb("use_pose_angle_clamp"))
    taper_radius_tip: FloatProperty(name="末端半径倍率", default=1.0, min=0.1, max=3.0, description="Tip multiplier for body radius from chain root (1.0) to tip", update=_make_sync_prop_cb("taper_radius_tip"))
    taper_mass_tip: FloatProperty(name="末端质量倍率", default=1.0, min=0.05, max=3.0, description="Tip multiplier for body mass from chain root (1.0) to tip", update=_make_sync_prop_cb("taper_mass_tip"))
    taper_stiffness_tip: FloatProperty(name="末端刚度倍率", default=1.0, min=0.05, max=3.0, description="Tip multiplier for spring stiffness from chain root (1.0) to tip", update=_make_sync_prop_cb("taper_stiffness_tip"))
    taper_swing_tip: FloatProperty(name="末端摆动角倍率", default=1.0, min=0.2, max=3.0, description="Tip multiplier for max swing angle from chain root (1.0) to tip", update=_make_sync_prop_cb("taper_swing_tip"))
    collider_radius: FloatProperty(name="碰撞体半径", default=0.12, min=0.001, unit="LENGTH", description="Collider Radius", update=_make_sync_prop_cb("collider_radius"))
    collider_shape: EnumProperty(
        name="碰撞形状",
        items=_collider_shape_items,
        description="Collider Shape",
        # EnumProperty callbacks use an integer item index for the default.
        # Keep CAPSULE as the second entry to preserve the previous default.
        default=1,
        update=_make_sync_prop_cb("collider_shape"),
    )
    ui_collider_shape_mixed: EnumProperty(
        name="碰撞形状",
        items=_ui_collider_shape_mixed_items,
        description="Collider Shape (Mixed)",
        default=0,
        options={"SKIP_SAVE"},
        update=_cb_collider_shape_mixed,
    )
    ik_shape_size: FloatProperty(
        name="IK自定义物体缩放",
        default=0.75,
        min=0.05,
        max=2.0,
        description="IK custom shape scale; the same value is applied to X, Y, and Z.",
        update=_make_sync_prop_cb("ik_shape_size"),
    )
    colliders_visible: BoolProperty(name="显示碰撞体", default=True, description="Show Colliders")
    bodies_visible: BoolProperty(name="显示刚体代理", default=True, description="Show Body Proxies")
    show_angle_limit_settings: BoolProperty(name="展开角度限位设置", default=False)
    show_taper_settings: BoolProperty(name="展开根到梢渐变", default=False)
    show_preset_management: BoolProperty(name="展开预设管理", default=False)
    show_collision_layers: BoolProperty(name="展开碰撞层设置", default=False)
    show_distance_limit_settings: BoolProperty(name="展开双骨骼距离限制", default=True)
    distance_limit_multiplier: FloatProperty(
        name="距离限制倍率",
        default=1.2,
        min=0.1,
        max=10.0,
        soft_min=1.0,
        soft_max=3.0,
        step=5,
        precision=2,
        description="Maximum allowed distance between the two bones as a multiple of their initial distance",
    )
    distance_limit_min_multiplier: FloatProperty(
        name="最小距离倍率",
        default=0.5,
        min=0.0,
        max=1.0,
        soft_min=0.0,
        soft_max=1.0,
        step=5,
        precision=2,
        description="Minimum allowed distance between the two bones as a multiple of their initial distance (0.00 = disabled; default 0.50 prevents overlap/interpenetration)",
    )
    distance_limit_match_mode: EnumProperty(
        name="距离匹配方式",
        items=(
            ("CHAIN_NEAREST", "空间最近邻（同编号）", "Select 2+ chain roots or bones; auto-connect each chain to its nearest 3D neighbors (left/right or front/back)"),
            ("CHAIN_NUMBER", "按编号匹配（自动近邻）", "Select 2+ chain roots or bones; sort by root number and pair child bones sharing the same number"),
            ("CHAIN_ORDER", "按顺序匹配（自动近邻）", "Select 2+ chain roots or bones; sort by root number and pair child bones by ordinal index"),
            ("SELECTED_PAIR", "仅选中两骨", "Only constrain the two currently selected bones (supports single-pair manual tweaks or unsimulated bones)"),
        ),
        default="CHAIN_NEAREST",
        description="How selected bones or bone chains are paired when creating/removing distance limits",
    )
    distance_limit_neighbor_count: IntProperty(
        name="每链最近邻数",
        default=2,
        min=1,
        max=6,
        description="Number of nearest 3D neighbor chains to link per chain in Nearest Chains mode (2 = left & right / front & back ring, 3-4 = 2D layered grid)",
    )
    distance_limit_close_loop: BoolProperty(
        name="多链首尾闭环",
        default=False,
        description="When 3 or more chains are selected, also link the last chain back to the first to form a closed ring (e.g. skirt hem)",
    )
    distance_limit_filter_selected: BoolProperty(
        name="仅显示选中相关",
        default=False,
        description="Filter the distance limit list to only show pairs involving currently selected bones or chains",
    )
    distance_limit_tail_guard: BoolProperty(
        name="同步限制骨梢",
        default=True,
        description="Also constrain bone tip (tail) separation in XPBD and anchor Bullet distance links at bone tails to prevent V-shaped splay",
        update=_cb_distance_limit_params_updated,
    )
    distance_limit_layered_mesh: BoolProperty(
        name="多层穿透连线",
        default=False,
        description="Relax Gabriel occlusion filtering in Nearest Chains mode so staggered multi-layer skirts or hair link both cross-layer and same-layer neighbors when K >= 3",
    )
    show_distance_limit_lines: BoolProperty(
        name="显示距离连线",
        default=True,
        description="Draw bone distance-limit lines in the 3D Viewport (amber = within limit, coral-red = stretched past max, cyan-blue = compressed below min)",
        update=_cb_distance_limit_lines_updated,
    )
    show_xpbd_calibration: BoolProperty(name="展开XPBD校准参数", default=False)
    show_unity_advanced: BoolProperty(name="展开Unity高级导出选项", default=False)
    show_unity_livelink: BoolProperty(name="展开WebSocket Live Link", default=False)
    show_frames_bake_options: BoolProperty(name="展开关键帧烘焙选项", default=False)
    # The two bake iteration parameters mirror the scene rigid-body world. Both
    # are pushed to the world by an update callback, so the panel and Blender's
    # own Physics properties always describe the same bake.
    bake_substeps_per_frame: IntProperty(
        name="每帧步数",
        default=20,
        min=1,
        max=200,
        description=(
            "Rigid Body World substeps per frame: higher values stabilise fast "
            "motion and small colliders, and lengthen the bake"
        ),
        update=_apply_bake_iteration_settings,
    )
    bake_frame_start: IntProperty(
        name="起始帧",
        default=1,
        min=BAKE_FRAME_MIN,
        max=BAKE_FRAME_MAX,
        description=(
            "First keyframe of this segment. Preroll is simulated separately"
        ),
        update=_apply_bake_frame_range,
    )
    bake_frame_end: IntProperty(
        name="结束帧",
        default=250,
        min=BAKE_FRAME_MIN,
        max=BAKE_FRAME_MAX,
        description=(
            "Rigid-body cache end frame: the same range Blender's own Bake uses"
        ),
        update=_apply_bake_frame_range,
    )
    bake_preroll_frames: IntProperty(
        name="预热帧数",
        default=0,
        min=0,
        max=500,
        description="Settle each segment at its initial pose without writing preroll keys",
    )
    bake_estimate_signature: StringProperty(name="预估签名", default="", options={"SKIP_SAVE"})
    bake_frame_seconds: FloatProperty(
        name="每帧烘焙耗时",
        default=0.0,
        min=0.0,
        precision=3,
        description=(
            "Seconds per baked frame measured by the short probe bake; used to "
            "predict the total bake time and the finishing clock time"
        ),
    )
    bake_estimate_frames: IntProperty(
        name="预估帧数",
        default=0,
        min=0,
        description=(
            "Frame count the current prediction was measured for; the Bake button "
            "re-measures when this no longer matches the cache range"
        ),
    )
    frames_bake_running: BoolProperty(
        name="关键帧烘焙进行中",
        default=False,
        options={"SKIP_SAVE"},
        description="True while Bake to Frames is still sampling or writing keys",
    )
    frames_bake_progress: FloatProperty(
        name="关键帧烘焙进度",
        default=0.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        options={"SKIP_SAVE"},
        description="0-1 progress of Bake to Frames, shown as a bar in the sidebar",
    )
    frames_bake_status: StringProperty(
        name="关键帧烘焙状态",
        default="",
        options={"SKIP_SAVE"},
        description="Current Bake to Frames step, e.g. which frame is being sampled",
    )
    frames_bake_scope: EnumProperty(
        name="烘焙范围",
        items=_bake_frames_scope_items,
        default=0,
        description="Which armatures or chains to bake into bone keyframes",
    )
    frames_delete_scope: EnumProperty(
        name="本段删除范围",
        items=_delete_frames_scope_items,
        default=0,
        options=set(),
        description="只影响当前骨架的刚体链。删除范围独立于下方的烘焙范围",
    )
    frames_bake_rotation_only: BoolProperty(
        name="仅旋转通道",
        default=False,
        description="Only write rotation channels and omit location curves to reduce keyframe data size",
    )
    frames_bake_step: IntProperty(
        name="采样步长",
        default=1,
        min=1,
        max=10,
        description="Sample and write one keyframe every N frames",
    )
    frames_bake_new_action: BoolProperty(
        name="烘焙到新动作",
        default=False,
        description="Copy the active action to a new action before baking so original keyframes stay untouched",
    )
    bake_estimate_text: StringProperty(
        name="烘焙预估",
        default="",
        description="Last bake prediction: seconds per frame, total time, finish time",
    )
    bake_solver_iterations: IntProperty(
        name="求解器迭代次数",
        default=20,
        min=1,
        max=1000,
        description=(
            "Rigid Body World solver iterations: higher values improve contact "
            "accuracy, and lengthen the bake"
        ),
        update=_apply_bake_iteration_settings,
    )
    chain_preset: EnumProperty(
        name="刚体链预设",
        items=_chain_preset_items,
        description="Rigid-Body Chain Preset",
        # Blender requires an integer default when ``items`` is a callback.
        # The callback returns DEFAULT as its first item, so it remains the
        # initial selection without using an invalid string default.
        update=_apply_chain_preset,
    )
    chain_preset_name: StringProperty(name="自定义预设名称", default="", description="Custom Preset Name")
    chain_presets: CollectionProperty(type=AYARBS_ChainPreset)
    unity_export_dir: StringProperty(name="Unity导出目录", default="", subtype="DIR_PATH")
    unity_base_name: StringProperty(name="Unity文件名", default="rig")
    unity_model_format: EnumProperty(name="模型格式", items=(("GLB", "GLB", ""), ("FBX", "FBX", ""), ("NONE", "None", "")), default="GLB")
    unity_convention: EnumProperty(name="坐标约定", items=(("GLTF_FRONT_MINUS_Y", "glTF", ""), ("SWAP_YZ", "Swap YZ", "")), default="GLTF_FRONT_MINUS_Y")
    unity_pose_source: EnumProperty(name="姿态来源", items=(("INITIAL", "Initial", ""), ("CURRENT", "Current", ""), ("START_FRAME", "Start Frame", "")), default="INITIAL")
    unity_include_vanilla: BoolProperty(
        name="包含原生刚体", default=False,
        description="额外导出原生刚体和约束。原生刚体不参与 RBS 骨骼链碰撞",
    )
    unity_export_animations: BoolProperty(name="导出动画", default=True)
    unity_binary_threshold: IntProperty(name="二进制阈值", default=2000, min=0)
    unity_material_mode: EnumProperty(
        name="材质贴图模式",
        description="导出时优先将 Blender 着色器无损转为 Unity 兼容的 Image Texture -> Principled BSDF（导完自动还原原 .blend 材质）",
        items=(
            ("TEXTURE_OR_BAKE", "贴图优先 + 自动烘焙", "优先复用已有贴图（目录/节点/网格同名图集）；缺失贴图的程序化着色器自动用 Cycles 烘焙后贴上"),
            ("FORCE_BAKE", "导出时全部烘焙", "直接用 Cycles 将每个网格的 Blender 着色器重新烘焙为 PNG 并贴到 Principled BSDF 上"),
            ("TEXTURE_PRIORITY", "仅贴图优先 (不烘焙)", "仅自动匹配并绑定已有贴图，不执行 Cycles 烘焙（速度最快）"),
            ("KEEP_ORIGINAL", "保持原材质", "不做材质转换，按 Blender 原生 FBX/glTF 规则导出"),
        ),
        default="TEXTURE_OR_BAKE",
    )
    unity_texture_dir: StringProperty(
        name="贴图目录(可选)",
        description="可选：优先搜索此目录中的同名贴图；留空时自动搜索导出目录 Textures/ 及 .blend 同级 Texture(s)/",
        default="",
        subtype="DIR_PATH",
    )
    unity_bake_resolution: EnumProperty(
        name="烘焙分辨率",
        description="自动烘焙贴图输出尺寸（像素）",
        items=(
            ("1024", "1024 × 1024", "快速预览与小物件"),
            ("2048", "2048 × 2048", "推荐默认值，兼顾清晰度与导出速度"),
            ("4096", "4096 × 4096", "高清特写（头发/大面积服装）"),
        ),
        default="2048",
    )
    unity_bake_margin: IntProperty(
        name="烘焙扩边 (px)",
        description="UV 岛外扩像素数，防止 Unity Mipmap 缩小时接缝出现黑线（推荐 8~16）",
        default=8,
        min=0,
        max=64,
    )
    unity_bake_type: EnumProperty(
        name="烘焙通道",
        description="Cycles 自动烘焙通道类型（AUTO 会对 Emission/颜色节点用 EMIT，对 BSDF 用纯色 DIFFUSE，混用时自动统一为无光照 EMIT）",
        items=(
            ("AUTO", "自动 (无光照纯色)", "自动识别 Emission / Principled / Toon 及混合材质，输出不受场景灯光影响的干净底色贴图"),
            ("EMIT", "仅自发光 (Emit)", "适合 BAKE OUTPUT / NPR / Emission 程序化节点"),
            ("DIFFUSE", "仅漫射底色 (Diffuse)", "仅烘焙 Principled/Diffuse 的 Color 通道（不含阴影）"),
            ("COMBINED", "完整光照 (Combined)", "将场景灯光与阴影一并烘焙进贴图"),
        ),
        default="AUTO",
    )
    unity_embed_textures: BoolProperty(
        name="FBX内嵌贴图",
        description="关闭（推荐）：使用相对路径 Textures/*.png 避免 FBX 体积翻倍；开启：将贴图一并打入 FBX 文件",
        default=False,
    )
    unity_last_report_summary: StringProperty(name="Unity状态", default="", options={"SKIP_SAVE"})
    unity_last_report_errors: IntProperty(name="Unity错误", default=0, min=0, options={"SKIP_SAVE"})
    unity_last_report_warnings: IntProperty(name="Unity警告", default=0, min=0, options={"SKIP_SAVE"})
    unity_last_export_path: StringProperty(name="Unity最后导出", default="", options={"SKIP_SAVE"})
    unity_ll_host: StringProperty(
        name="Live Link 地址",
        default="127.0.0.1",
        description="WebSocket bind address (keep 127.0.0.1 for local Unity / Tuanjie IPC)",
    )
    unity_ll_port: IntProperty(
        name="Live Link 端口",
        default=28741,
        min=1024,
        max=65535,
        description="Zero-dependency RFC 6455 WebSocket server port",
    )
    unity_ll_token: StringProperty(
        name="访问令牌",
        default="",
        subtype="PASSWORD",
        description="Optional shared auth token required in client HELLO handshake",
    )
    unity_ll_strategy: EnumProperty(
        name="更新策略",
        items=(
            ("DEBOUNCED_DIFF", "防抖增量 (推荐)", "Coalesce slider drags over debounce window and push minimal diff"),
            ("CONTINUOUS_STREAM", "连续极速流", "Low-latency ~25ms throttled streaming during live drags"),
            ("ON_RELEASE_COMMIT", "松手稳定提交", "Wait >=180ms pause before pushing; best for 2000+ bodies"),
            ("MANUAL_ONLY", "仅手动推送", "Disable auto-push; push via explicit button clicks"),
        ),
        default="DEBOUNCED_DIFF",
    )
    unity_ll_debounce_ms: IntProperty(
        name="防抖间隔 (ms)",
        default=50,
        min=10,
        max=1000,
        description="Coalescing debounce interval in milliseconds for parameter diffs",
    )
    unity_ll_live_apply_sliders: BoolProperty(
        name="滑杆实时同步到链",
        default=True,
        description="While Live Link is running, dragging chain sliders immediately updates selected chain proxies and pushes diffs",
    )
    unity_ll_stream_pose: BoolProperty(
        name="推送骨骼 Pose 流",
        default=False,
        description="Stream delta-filtered armature pose frames (SYNC_POSE) to Unity / Tuanjie for live swing preview",
    )
    unity_ll_pose_hz: IntProperty(
        name="Pose 频率 (Hz)",
        default=30,
        min=5,
        max=60,
        description="Maximum SYNC_POSE update rate in Hz",
    )
    unity_ll_active: BoolProperty(name="Live Link 运行中", default=False, options={"SKIP_SAVE"})
    unity_ll_clients: IntProperty(name="Live Link 客户端数", default=0, min=0, options={"SKIP_SAVE"})
    unity_ll_rev: IntProperty(name="Live Link 修订号", default=0, min=0, options={"SKIP_SAVE"})
    unity_ll_status: StringProperty(name="Live Link 状态", default="", options={"SKIP_SAVE"})
    solver_backend: EnumProperty(
        name="解算后端",
        items=(
            ("BULLET_CPU", "Bullet (CPU)", "Blender built-in Bullet CPU rigid-body world"),
            ("XPBD_GPU", "XPBD (GPU)", "Native gpu.compute XPBD matching Unity GPU solver 1:1 (auto-pauses Bullet)"),
        ),
        default="BULLET_CPU",
        update=_cb_solver_backend,
    )
    bullet_natural_drape: BoolProperty(
        name="CPU 自然垂落", default=True, options=set(),
        description="Soften generated Bullet angular springs for gravity-driven drape. Keep linear springs and XPBD unchanged",
        update=_cb_bullet_drape,
    )
    gpu_quality_preset: EnumProperty(
        name="质量预设",
        items=(
            ("PERFORMANCE", "性能优先 (6步)", "Fast preview: 6 substeps, 1 iteration"),
            ("BALANCED", "速度与精度平衡 (10步)", "Recommended: 10 substeps, joint damping, box manifold, gyro"),
            ("ACCURACY", "高精度 (16步×2)", "High fidelity: 16 substeps, 2 constraint iterations"),
            ("CUSTOM", "自定义", "Manual substep and iteration controls"),
        ),
        default="BALANCED",
    )
    gpu_preview_mode: EnumProperty(
        name="预览模式",
        items=(
            ("LIVE_ARMATURE", "实时骨架驱动", "Drive pose bones directly with topological parent-first FK"),
            ("GPU_OVERLAY_ONLY", "仅GPU视口代理", "Zero-readback GPU line overlay without touching PoseBones"),
        ),
        default="LIVE_ARMATURE",
        update=_cb_gpu_preview_mode,
    )
    gpu_live_drag: BoolProperty(
        name="静止帧拖拽实时甩动",
        default=False,
        update=_cb_gpu_live_drag,
    )
    gpu_substeps: IntProperty(name="GPU子步数", default=10, min=1, max=64, update=_cb_livelink_world_param)
    gpu_constraint_iters: IntProperty(name="约束迭代次数", default=1, min=1, max=4, update=_cb_livelink_world_param)
    gpu_joint_damping: BoolProperty(name="关节相对速度阻尼", default=True, update=_cb_livelink_world_param)
    gpu_lin_stiff_scale: FloatProperty(name="线刚度校准倍率", default=1.0, min=0.0001, max=100.0, update=_cb_gpu_xpbd_params)
    gpu_ang_stiff_scale: FloatProperty(name="角刚度校准倍率", default=0.005, min=0.00001, max=10.0, precision=4, update=_cb_gpu_xpbd_params)
    gpu_damping_scale: FloatProperty(name="阻尼校准倍率", default=1.0, min=0.0, max=5.0, update=_cb_gpu_xpbd_params)
    gpu_inertia_inflation: FloatProperty(name="细长惯性稳定下限", default=0.25, min=0.0, max=0.8, update=_cb_gpu_xpbd_params)
    gpu_pose_smoothing: FloatProperty(
        name="实时姿态平滑",
        default=0.15,
        min=0.0,
        max=0.85,
        subtype="FACTOR",
        description="Temporal quaternion smoothing for live GPU preview (0 = raw physics, higher = smoother)",
    )
    gpu_auto_hide_proxies: BoolProperty(
        name="自动隐藏Bullet静态代理",
        default=True,
        description="Automatically hide frozen Bullet body proxy meshes while XPBD (GPU) preview is active, and restore when switching back",
        update=_cb_gpu_auto_hide_proxies,
    )
    gpu_single_pass_playback: BoolProperty(
        name="播放单遍蒙皮加速",
        default=True,
        description="Pipeline GPU readback into frame_change_pre during playback to eliminate double CPU armature skinning and overlap GPU compute with viewport draw",
    )
    gpu_body_collisions: BoolProperty(
        name="动态刚体互撞",
        default=True,
        description="仅在不同骨骼链的刚体代理有共同碰撞层时互撞。关闭后仍保留同层骨骼碰撞体代理",
    )
    gpu_preview_active: BoolProperty(name="GPU预览运行中", default=False, options={"SKIP_SAVE"})
    gpu_active_backend: StringProperty(name="当前活跃后端", default="", options={"SKIP_SAVE"})
    gpu_perf_summary: StringProperty(name="XPBD耗时统计", default="", options={"SKIP_SAVE"})
