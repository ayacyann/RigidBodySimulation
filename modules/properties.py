"""v1.2.0 feature module; class bodies are kept behavior-compatible."""
from .core import *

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
    mass: FloatProperty(name="质量", default=0.5, min=0.001, description="Mass")
    linear_damping: FloatProperty(name="线性阻尼", default=0.85, min=0.0, max=1.0, description="Linear Damping")
    angular_damping: FloatProperty(name="角阻尼", default=0.45, min=0.0, max=1.0, description="Angular Damping")
    follow_strength: FloatProperty(name="根骨骼跟随强度", default=0.5, min=0.0, max=1.0, description="Root Follow Strength")
    chain_collision_layers: BoolVectorProperty(
        name="碰撞层",
        size=MAX_COLLISION_BITS,
        default=[index == RBS_COLLISION_BIT for index in range(MAX_COLLISION_BITS)],
        description=(
            "Blender collision layers used for newly created chains and their "
            "colliders; several layers may be selected. Defaults to the last "
            "layer, which is what earlier versions used for every generated body"
        ),
    )
    damped_follow_strength: FloatProperty(name="阻尼跟随强度", default=0.5, min=0.0, max=1.0, description="Damped Follow Strength")
    spring_stiffness: FloatProperty(name="链条弹簧刚度", default=10.0, min=1.0, max=100.0, description="Chain Spring Stiffness")
    spring_damping: FloatProperty(name="链条弹簧阻尼", default=7.5, min=1.0, max=100.0, description="Chain Spring Damping")
    angular_spring_scale: FloatProperty(name="角度弹簧倍率", default=1.0, min=0.05, max=5.0, description="Multiplier separating angular spring stiffness/damping from linear anti-stretch springs")
    use_angle_limit: BoolProperty(name="启用最大旋转角度", default=True, description="Enable angular rotation limits on chain joints to prevent physics explosions")
    max_swing_angle: FloatProperty(name="最大摆动角度", default=math.radians(45.0), min=0.0, max=MAX_SWING_ANGLE_RAD, subtype="ANGLE", unit="ROTATION", description="Maximum bend (swing) angle around local X/Z axes per joint")
    max_twist_angle: FloatProperty(name="最大扭转角度", default=math.radians(15.0), min=0.0, max=MAX_TWIST_ANGLE_RAD, subtype="ANGLE", unit="ROTATION", description="Maximum twist angle around bone local Y axis (capped at 85° to avoid Bullet gimbal lock)")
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
    show_angle_limit_settings: BoolProperty(name="展开角度限位设置", default=True)
    show_taper_settings: BoolProperty(name="展开根到梢渐变", default=False)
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
