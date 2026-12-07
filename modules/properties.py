"""v1.2.0 feature module; class bodies are kept behavior-compatible."""
from .core import *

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


def _cb_gpu_auto_hide_proxies(self, context):
    from .gpu_solver import on_gpu_auto_hide_proxies_updated
    on_gpu_auto_hide_proxies_updated(self, context)


def _cb_livelink_slider(self, context):
    from .unity_livelink import on_livelink_slider_updated
    on_livelink_slider_updated(self, context)


def _cb_livelink_world_param(self, context):
    from .unity_livelink import notify_livelink_dirty
    notify_livelink_dirty("PARAM")


class AYARBS_ChainPreset(bpy.types.PropertyGroup):
    """A user preset stored in the .blend scene."""

    preset_name: StringProperty(name="预设名称", default="", description="Custom Preset Name")
    chain_radius: FloatProperty(default=0.01, min=0.001, unit="LENGTH", description="Body Radius")
    body_length_scale: FloatProperty(default=0.85, min=0.1, max=1.0, description="Body Length Scale")
    mass: FloatProperty(default=0.5, min=0.001, description="Mass")
    linear_damping: FloatProperty(default=0.85, min=0.0, max=1.0, description="Linear Damping")
    angular_damping: FloatProperty(default=0.45, min=0.0, max=1.0, description="Angular Damping")
    follow_strength: FloatProperty(default=0.5, min=0.0, max=1.0, description="Root Follow Strength")
    spring_stiffness: FloatProperty(default=10.0, min=1.0, max=100.0, description="Chain Spring Stiffness")
    spring_damping: FloatProperty(default=7.5, min=1.0, max=100.0, description="Chain Spring Damping")
    angular_spring_scale: FloatProperty(default=1.0, min=0.05, max=5.0, description="Multiplier separating angular spring stiffness/damping from linear anti-stretch springs")
    use_angle_limit: BoolProperty(default=True, description="Enable angular rotation limits on chain joints to prevent physics explosions")
    max_swing_angle: FloatProperty(default=math.radians(45.0), min=0.0, max=MAX_SWING_ANGLE_RAD, subtype="ANGLE", unit="ROTATION", description="Maximum bend (swing) angle around local X/Z axes per joint")
    max_twist_angle: FloatProperty(default=math.radians(15.0), min=0.0, max=MAX_TWIST_ANGLE_RAD, subtype="ANGLE", unit="ROTATION", description="Maximum twist angle around bone local Y axis (capped at 85° to avoid Bullet gimbal lock)")
    use_pose_angle_clamp: BoolProperty(default=False, description="Add a local LIMIT_ROTATION constraint on simulated pose bones as a hard fallback if Bullet spikes")
    taper_radius_tip: FloatProperty(default=1.0, min=0.1, max=3.0, description="Tip multiplier for body radius from chain root (1.0) to tip")
    taper_mass_tip: FloatProperty(default=1.0, min=0.05, max=3.0, description="Tip multiplier for body mass from chain root (1.0) to tip")
    taper_stiffness_tip: FloatProperty(default=1.0, min=0.05, max=3.0, description="Tip multiplier for spring stiffness from chain root (1.0) to tip")
    taper_swing_tip: FloatProperty(default=1.0, min=0.2, max=3.0, description="Tip multiplier for max swing angle from chain root (1.0) to tip")

class AYARBS_Settings(bpy.types.PropertyGroup):
    chain_radius: FloatProperty(name="刚体半径", default=0.01, min=0.001, unit="LENGTH", description="Body Radius")
    body_length_scale: FloatProperty(name="刚体长度比例", default=0.85, min=0.1, max=1.0, description="Body Length Scale")
    # The first menu item is the built-in Default preset; matching the property
    # defaults keeps the initial panel selection and visible values consistent.
    mass: FloatProperty(name="质量", default=0.5, min=0.001, description="Mass", update=_cb_livelink_slider)
    linear_damping: FloatProperty(name="线性阻尼", default=0.85, min=0.0, max=1.0, description="Linear Damping", update=_cb_livelink_slider)
    angular_damping: FloatProperty(name="角阻尼", default=0.45, min=0.0, max=1.0, description="Angular Damping", update=_cb_livelink_slider)
    follow_strength: FloatProperty(name="根骨骼跟随强度", default=0.5, min=0.0, max=1.0, description="Root Follow Strength", update=_cb_livelink_slider)
    chain_collision_layers: BoolVectorProperty(
        name="碰撞层",
        size=MAX_COLLISION_BITS,
        default=[index == RBS_COLLISION_BIT for index in range(MAX_COLLISION_BITS)],
        description=(
            "Blender collision layers used for newly created chains and their "
            "colliders; several layers may be selected. Defaults to the last "
            "layer, which is what earlier versions used for every generated body"
        ),
        update=_cb_livelink_slider,
    )
    damped_follow_strength: FloatProperty(name="阻尼跟随强度", default=0.5, min=0.0, max=1.0, description="Damped Follow Strength")
    spring_stiffness: FloatProperty(name="链条弹簧刚度", default=10.0, min=1.0, max=100.0, description="Chain Spring Stiffness", update=_cb_livelink_slider)
    spring_damping: FloatProperty(name="链条弹簧阻尼", default=7.5, min=1.0, max=100.0, description="Chain Spring Damping", update=_cb_livelink_slider)
    angular_spring_scale: FloatProperty(name="角度弹簧倍率", default=1.0, min=0.05, max=5.0, description="Multiplier separating angular spring stiffness/damping from linear anti-stretch springs", update=_cb_livelink_slider)
    use_angle_limit: BoolProperty(name="启用最大旋转角度", default=True, description="Enable angular rotation limits on chain joints to prevent physics explosions", update=_cb_livelink_slider)
    max_swing_angle: FloatProperty(name="最大摆动角度", default=math.radians(45.0), min=0.0, max=MAX_SWING_ANGLE_RAD, subtype="ANGLE", unit="ROTATION", description="Maximum bend (swing) angle around local X/Z axes per joint", update=_cb_livelink_slider)
    max_twist_angle: FloatProperty(name="最大扭转角度", default=math.radians(15.0), min=0.0, max=MAX_TWIST_ANGLE_RAD, subtype="ANGLE", unit="ROTATION", description="Maximum twist angle around bone local Y axis (capped at 85° to avoid Bullet gimbal lock)", update=_cb_livelink_slider)
    use_pose_angle_clamp: BoolProperty(name="骨骼角度硬钳位兜底", default=False, description="Add a local LIMIT_ROTATION constraint on simulated pose bones as a hard fallback if Bullet spikes")
    taper_radius_tip: FloatProperty(name="末端半径倍率", default=1.0, min=0.1, max=3.0, description="Tip multiplier for body radius from chain root (1.0) to tip")
    taper_mass_tip: FloatProperty(name="末端质量倍率", default=1.0, min=0.05, max=3.0, description="Tip multiplier for body mass from chain root (1.0) to tip")
    taper_stiffness_tip: FloatProperty(name="末端刚度倍率", default=1.0, min=0.05, max=3.0, description="Tip multiplier for spring stiffness from chain root (1.0) to tip")
    taper_swing_tip: FloatProperty(name="末端摆动角倍率", default=1.0, min=0.2, max=3.0, description="Tip multiplier for max swing angle from chain root (1.0) to tip")
    collider_radius: FloatProperty(name="碰撞体半径", default=0.12, min=0.001, unit="LENGTH", description="Collider Radius")
    collider_shape: EnumProperty(
        name="碰撞形状",
        items=_collider_shape_items,
        description="Collider Shape",
        # EnumProperty callbacks use an integer item index for the default.
        # Keep CAPSULE as the second entry to preserve the previous default.
        default=1,
    )
    ik_shape_size: FloatProperty(
        name="IK自定义物体缩放",
        default=0.75,
        min=0.05,
        max=2.0,
        description="IK custom shape scale; the same value is applied to X, Y, and Z.",
    )
    colliders_visible: BoolProperty(name="显示碰撞体", default=True, description="Show Colliders")
    bodies_visible: BoolProperty(name="显示刚体代理", default=True, description="Show Body Proxies")
    show_angle_limit_settings: BoolProperty(name="展开角度限位设置", default=False)
    show_taper_settings: BoolProperty(name="展开根到梢渐变", default=False)
    show_preset_management: BoolProperty(name="展开预设管理", default=False)
    show_collision_layers: BoolProperty(name="展开碰撞层设置", default=False)
    show_xpbd_calibration: BoolProperty(name="展开XPBD校准参数", default=False)
    show_unity_advanced: BoolProperty(name="展开Unity高级导出选项", default=False)
    show_unity_livelink: BoolProperty(name="展开WebSocket Live Link", default=False)
    show_bullet_cache_in_gpu: BoolProperty(name="展开Bullet缓存烘焙", default=False)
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
            "Rigid-body cache start frame: the same range Blender's own Bake uses"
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
        description="Number of preroll settle frames inserted before the scene start frame",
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
    unity_include_vanilla: BoolProperty(name="包含原生刚体", default=True)
    unity_export_animations: BoolProperty(name="导出动画", default=True)
    unity_binary_threshold: IntProperty(name="二进制阈值", default=2000, min=0)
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
    gpu_preview_active: BoolProperty(name="GPU预览运行中", default=False, options={"SKIP_SAVE"})
    gpu_active_backend: StringProperty(name="当前活跃后端", default="", options={"SKIP_SAVE"})
    gpu_perf_summary: StringProperty(name="XPBD耗时统计", default="", options={"SKIP_SAVE"})
