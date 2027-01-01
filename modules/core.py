"""Rigid Body Simulation for selected armature bone chains.

The add-on creates ordinary Blender rigid-body objects and constraints, so the
result remains editable with Blender's native rigid-body tools.  The active
pose bone is treated as the animated root and is deliberately never converted
to a dynamic rigid body.
"""

import bpy
from bpy.app.handlers import persistent
from contextlib import contextmanager
from mathutils import Matrix, Quaternion, Vector
import math
from math import pi, sin, cos
import threading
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


ROOT_COLLECTION = "RBS_Physics"
BODIES_COLLECTION = "RBS_Bodies"
COLLIDERS_COLLECTION = "RBS_Colliders"
IK_COLLECTION = "RBS_IK_Controls"
SHARED_CONSTRAINT_MESH_NAME = "RBS_SHARED_CONSTRAINT_MESH"
MAX_SWING_ANGLE_DEG = 170.0
MAX_SWING_ANGLE_RAD = math.radians(MAX_SWING_ANGLE_DEG)
MAX_TWIST_ANGLE_DEG = 85.0
MAX_TWIST_ANGLE_RAD = math.radians(MAX_TWIST_ANGLE_DEG)
BAKE_FRAME_MIN = -100000
BAKE_FRAME_MAX = 1000000
# IK shape metadata uses a fixed base size; the visible custom-shape scale is
# controlled by AYARBS_Settings.ik_shape_size in the sidebar panel.
IK_SHAPE_SIZE = 0.45
PREFIX = "RBS_"
CONSTRAINT_PREFIX = "RBS_CONSTRAINT_"
ROTATION_TRANSFER_PREFIX = "RBS_ROTATION_TRANSFER_"
DAMPED_FOLLOW_PREFIX = "RBS_DAMPED_FOLLOW_"
BODY_LIMIT_DISTANCE_PREFIX = "RBS_LIMIT_DISTANCE_"
LIMIT_TARGET_PREFIX = "RBS_LIMIT_TARGET_"
DISTANCE_LINK_PREFIX = "RBS_DIST_LINK_"
DISTANCE_CONSTRAINT_PREFIX = "RBS_DIST_CON_"
DISTANCE_ANCHOR_PREFIX = "RBS_DIST_ANCHOR_"
DISTANCE_OBJECT_KINDS = frozenset({"DISTANCE_LINK", "DISTANCE_CONSTRAINT", "DISTANCE_ANCHOR"})
SIMULATION_LIMIT_ROTATION_NAME = f"{PREFIX}SIMULATION_LIMIT_ROTATION"
# Module-level UI stats cache to avoid scanning bpy.data.objects on every redraw.
_UI_CACHE_GENERATION = 0
_ARMATURE_STATS_CACHE = {}
_SUBSURF_MODIFIERS_CACHE = {}
_DISTANCE_LIMITS_CACHE = {}
# Kept for migration of files made by the earlier object-level
# LIMIT_DISTANCE implementation. New chains use native rigid-body joints.
REFERENCE_ARMATURE_PREFIX = "RBS_REFERENCE_"
# Kept as metadata for older files. New chains do not expose a target
# head/tail because the MMD-style joint has no armature target.
BODY_LIMIT_DISTANCE_HEAD_TAIL = 0.5
BODY_LIMIT_DISTANCE_DEFAULT = 0.0001
SPRING_PARAMETER_SCALE = 10000.0
MAX_COLLISION_BITS = 20
# PMX/MMD rigid-body groups occupy Blender collections 0-15. Reserve the
# final Blender collection for this add-on so native MMDTools bodies do not
# collide with generated RBS bodies or colliders.
RBS_COLLISION_BIT = MAX_COLLISION_BITS - 1
RBS_COLLISION_BITS = tuple(index == RBS_COLLISION_BIT for index in range(MAX_COLLISION_BITS))
ALL_BITS = tuple(True for _ in range(MAX_COLLISION_BITS))
NO_BITS = tuple(False for _ in range(MAX_COLLISION_BITS))
BODY_PROXY_KINDS = frozenset({"BODY"})
# Only body proxies are allowed to stay dynamic.  Every other generated object
# (anchor, colliders, limit targets, constraint pivots, IK shapes) is driven by a
# bone or by the add-on, so its "Animated" flag (``rigid_body.kinematic``) must be
# on.  A body proxy left Animated is baked as a static input, which makes the
# baked cache look frozen; a helper left dynamic would enter the collision world
# and fight the chain it belongs to.
# Set while this add-on performs a rigid-body cache bake itself.  Blender's own
# bake button is covered by ``point_cache.is_baking``; this flag additionally
# covers the window before and after the bake operator runs.
_BAKE_SUSPENDED = False
_UPDATING_STATIC_IK = False
_UPDATING_INITIAL_FOLLOW = False
_UPDATING_DYNAMIC_ROOT_ANCHORS = False
_UPDATING_ROOT_FOLLOW_TARGETS = False
_DYNAMIC_ROOT_ANCHOR_NAMES = set()
_ROOT_FOLLOW_TARGET_NAMES = set()
_STATIC_IK_HELPER_NAMES = set()
_FOLLOW_RELEASE_NAMES = set()
_RESET_RANGES = {}  # Transient per-scene, per-armature manual resets. No RNA references.
_SUSPEND_FOLLOW_DEPTH = 0


@contextmanager
def _suspend_follow_handlers():
    """Temporarily pause depsgraph follow callbacks while assembling a chain."""
    global _SUSPEND_FOLLOW_DEPTH
    _SUSPEND_FOLLOW_DEPTH += 1
    try:
        yield
    finally:
        _SUSPEND_FOLLOW_DEPTH = max(0, _SUSPEND_FOLLOW_DEPTH - 1)


def _is_follow_suspended():
    """Return True while depsgraph follow callbacks are temporarily paused."""
    return bool(_SUSPEND_FOLLOW_DEPTH > 0)


def _is_chinese_ui(context=None):
    """Return True for Blender's Simplified or Traditional Chinese UI."""
    ctx = context or getattr(bpy, "context", None)
    preferences = getattr(ctx, "preferences", None)
    view = getattr(preferences, "view", None)
    language = str(getattr(view, "language", "en_US"))
    return language in {"zh_HANS", "zh_HANT", "zh_CN", "zh_TW"} or language.startswith("zh_")


def _ui_text(context, chinese, english):
    """Use the add-on's Simplified Chinese text for both Chinese UI modes."""
    return chinese if _is_chinese_ui(context) else english


def _migrate_spring_parameter_scale():
    """Convert pre-scale spring values to the 1-100 panel scale once."""
    for scene in getattr(bpy.data, "scenes", ()):
        settings = getattr(scene, "rbs_settings", None)
        if settings is None:
            continue
        targets = [settings]
        targets.extend(getattr(settings, "chain_presets", ()) or ())
        for item in targets:
            for name in ("spring_stiffness", "spring_damping"):
                try:
                    value = float(getattr(item, name))
                except (AttributeError, TypeError, ValueError):
                    continue
                if value > 100.0:
                    value /= SPRING_PARAMETER_SCALE
                value = min(max(value, 1.0), 100.0)
                try:
                    setattr(item, name, value)
                except (AttributeError, TypeError, ValueError):
                    pass


# Property descriptions are written in English so Blender's default locale
# has useful tooltips without requiring a translation table.  The add-on
# registers the Chinese entries below at runtime; both Chinese locales use
# the same simplified wording to match the panel labels.
_PROPERTY_TOOLTIPS = {
    "Body Radius": "刚体半径：每个刚体代理围绕对应骨骼的半径。",
    "Body Length Scale": "刚体长度比例：刚体代理长度相对于骨骼长度的比例。",
    "Mass": "质量：动态刚体的质量，数值越大越不容易被推动。",
    "Linear Damping": "线性阻尼：抑制刚体平移速度的阻尼强度。",
    "Angular Damping": "角阻尼：抑制刚体旋转速度的阻尼强度。",
    "Root Follow Strength": "根骨骼跟随强度：根骨骼跟随动画父物体移动的强度。",
    "Damped Follow Strength": "阻尼跟随强度：选中骨骼跟随第一根子骨骼刚体代理的约束影响。",
    "Chain Spring Stiffness": "链条弹簧刚度：面板值按 1–100 显示，创建刚体时内部乘以 10000。",
    "Soften generated Bullet angular springs for gravity-driven drape. Keep linear springs and XPBD unchanged": "降低插件生成的 Bullet 角弹簧刚度和阻尼，让发梢、裙摆更容易自然下垂。关闭可恢复原值，线性弹簧和 XPBD 参数保持不变。",
    "Chain Spring Damping": "链条弹簧阻尼：面板值按 1–100 显示，创建刚体时内部乘以 10000。",
    "Collider Radius": "碰撞体半径：骨骼碰撞体的半径或半厚度。",
    "Collider Shape": "碰撞形状：骨骼碰撞体使用的形状。",
    "Collider Shape (Mixed)": "碰撞形状（混合）：当前选中多个碰撞体形状不同；保持 '-' 则保留各自原形状，选择具体形状可统一设置。",
    "Rigid-Body Chain Preset": "刚体链预设：选择一组预设的刚体链参数。",
    "Custom Preset Name": "自定义预设名称：保存用户刚体链参数时使用的名称。",
    "Show Colliders": "显示碰撞体：显示或隐藏碰撞体代理，隐藏只影响视图，物理仍然生效。",
    "Show Body Proxies": "显示刚体代理：显示或隐藏刚体代理，隐藏只影响视图，物理仍然生效。",
    "Toggle Bone Colliders": "显示或隐藏骨骼碰撞体代理。隐藏只影响视图，物理模拟仍然生效。",
    "Toggle Body Proxies": "显示或隐藏当前骨架的刚体代理。隐藏只影响视图，物理模拟仍然生效。",
    "Rigid Body World substeps per frame: higher values stabilise fast motion and small colliders, and lengthen the bake": "每帧步数：刚体世界每帧的模拟步数。数值越高，快速运动和细小碰撞体越稳定，但烘焙更慢。",
    "Rigid Body World solver iterations: higher values improve contact accuracy, and lengthen the bake": "求解器迭代次数：刚体世界的接触求解迭代次数。数值越高接触越精确，但烘焙更慢。",
    "Enable angular rotation limits on chain joints to prevent physics explosions": "启用最大旋转角度：限制每个刚体关节的摆动与扭转角度，防止高速甩动时链条炸开或翻转。",
    "Maximum bend (swing) angle around local X/Z axes per joint": "最大摆动角度：单节关节绕骨骼局部 X/Z 轴允许的最大弯曲角度（0°–170°）。",
    "Maximum twist angle around bone local Y axis (capped at 85° to avoid Bullet gimbal lock)": "最大扭转角度：单节关节绕骨骼局部 Y 轴允许的最大扭转角度（上限 85° 以避开 Bullet 万向节死锁）。",
    "Add a local LIMIT_ROTATION constraint on simulated pose bones as a hard fallback if Bullet spikes": "骨骼角度硬钳位兜底：在骨骼约束栈末尾追加局部 LIMIT_ROTATION 硬限位，并对相连子骨启用防脱节吸附。",
    "Multiplier separating angular spring stiffness/damping from linear anti-stretch springs (0.000 = off for pure-gravity drape)": "角度弹簧倍率：将角度弹簧刚度/阻尼与线性防拉伸弹簧分开缩放；设为 0.000 可关闭角度恢复弹簧，实现纯重力自然下垂（仍保留防拉伸线弹簧）。",
    "Tip multiplier for body radius from chain root (1.0) to tip": "末端半径倍率：从链根（1.0）到末端线性渐变刚体半径。",
    "Tip multiplier for body mass from chain root (1.0) to tip": "末端质量倍率：从链根（1.0）到末端线性渐变刚体质量（发梢更轻可减少末端抽搐）。",
    "Tip multiplier for spring stiffness from chain root (1.0) to tip": "末端刚度倍率：从链根（1.0）到末端线性渐变弹簧刚度。",
    "Tip multiplier for max swing angle from chain root (1.0) to tip": "末端摆动角倍率：从链根（1.0）到末端线性渐变最大摆动角度（如 1.5 表示发根紧、发梢松）。",
    "Which armatures or chains to bake into bone keyframes": "烘焙范围：选择当前骨架、当前骨架全部刚体链，或仅选中链。",
    "Only write rotation channels and omit location curves to reduce keyframe data size": "仅旋转通道：跳过位置曲线以减少约 43% 的关键帧数据体积。",
    "Sample and write one keyframe every N frames": "采样步长：每隔 N 帧采样并写入一次关键帧。",
    "Copy the active action to a new action before baking so original keyframes stay untouched": "烘焙到新动作：先复制当前 Action 再写入烘焙关键帧，保留原始动画不被修改。",
    "First keyframe of this segment. Preroll is simulated separately": "本段写入的第一帧，预热由求解器单独处理。",
    "Settle each segment at its initial pose without writing preroll keys": "每段从本段首帧姿态独立预热，预热不写入关键帧，不会覆盖上一段。",
    "Temporal quaternion smoothing for live GPU preview (0 = raw physics, higher = smoother)": "实时姿态平滑：对 GPU 预览骨骼旋转做帧率无关球面插值滤波（0 = 原始物理，越大越顺滑）。",
    "Automatically hide frozen Bullet body proxy meshes while XPBD (GPU) preview is active, and restore when switching back": "GPU 预览时自动隐藏静止的白色 Bullet 刚体代理网格，切回 Bullet (CPU) 时按原设置自动恢复。",
    "Pipeline GPU readback into frame_change_pre during playback to eliminate double CPU armature skinning and overlap GPU compute with viewport draw": "播放单遍加速：动画播放时将 GPU 求解与视口渲染异步重叠，并在下一帧求值前写骨，避免每帧重复计算两遍 CPU 蒙皮（暂停拖帧时自动保持严格同帧）。",
    "Enable dynamic-body to dynamic-body collisions (e.g. Hair vs Skirt on shared collision layers) in GPU XPBD preview and bake": "动态刚体互撞：在 GPU XPBD 实时预览与烘焙中开启同层动态刚体之间的碰撞（如头发 ↔ 裙摆），自动跳过同链及距离限制相邻链以防自炸。",
    "Maximum allowed distance between the two bones as a multiple of their initial distance": "距离限制倍率：两根骨骼在模拟中允许相隔的最大距离为初始距离的该倍率（1.0 = 不超过初始距离，推荐 1.1–1.5 防裙摆/头发裂开）。",
    "How selected bones or bone chains are paired when creating/removing distance limits": "距离匹配方式：「空间最近邻链」（选多根链根骨，按 3D 距离自动连接左右/前后最近链）、「按链编号匹配」、「按链节顺序匹配」或「仅选中两骨」。",
    "Number of nearest 3D neighbor chains to link per chain in Nearest Chains mode (2 = left & right / front & back ring, 3-4 = 2D layered grid)": "每链最近邻数：空间最近邻模式下每条链最多连接的相邻链数（2 = 左右/前后闭环或排成一排；3–4 = 多层网格）。",
    "When 3 or more chains are selected, also link the last chain back to the first to form a closed ring (e.g. skirt hem)": "多链首尾闭环：选中 3 条及以上刚体链时，按根骨编号排序并在相邻链间配对后，自动把最后一条链与第一条链首尾相连（适合裙摆一圈）。",
    "Filter the distance limit list to only show pairs involving currently selected bones or chains": "仅显示选中相关：只列出包含当前选中骨骼的距离限制，方便快速定位与清除错误配对。",
    "Also constrain bone tip (tail) separation in XPBD and anchor Bullet distance links at bone tails to prevent V-shaped splay": "同步限制骨梢：在 XPBD 中同时约束骨骼中点与末端（Tail）间距，并在 Bullet 中将距离连杆锚定到骨骼末端，防止 V 字形张裂。",
    "Relax Gabriel occlusion filtering in Nearest Chains mode so staggered multi-layer skirts or hair link both cross-layer and same-layer neighbors when K >= 3": "多层穿透连线：放宽空间最近邻的 Gabriel 遮挡过滤，使交错双层裙摆或发束在 K ≥ 3 时同时连接跨层与同层左右邻链。",
    "Draw bone distance-limit lines in the 3D Viewport (amber = within limit, coral-red = stretched past limit)": "显示距离连线：在 3D 视口中直接绘制距离限制连线（琥珀色 = 正常，珊瑚红 = 已超出限制倍率）。",
    # Collapsible sub-panel headers (English -> Chinese)
    "Solver & Preview": "解算与预览",
    "Rigid-Body Cache Bake": "刚体缓存烘焙",
    "Bake & Keyframes": "烘焙输出",
    "Rigid-Body Bone Chain": "骨骼链刚体",
    "Damped Follow": "阻尼跟随",
    "IK Bone Chain": "IK骨骼链",
    "Bone Colliders": "骨骼碰撞体",
    "Rotation Transfer": "旋转传递",
    "Auxiliary Rig Constraints": "辅助骨骼约束",
    "GPU XPBD Solver": "GPU XPBD 解算器",
    "Unity GPU Bridge": "Unity 桥接",
    "Cleanup & Delete": "批量清理",
    "Delete All": "删除所有",
}

_PROPERTY_TOOLTIP_TRANSLATIONS = {
    "zh_HANS": {("*", english): chinese for english, chinese in _PROPERTY_TOOLTIPS.items()},
    "zh_HANT": {("*", english): chinese for english, chinese in _PROPERTY_TOOLTIPS.items()},
    "zh_CN": {("*", english): chinese for english, chinese in _PROPERTY_TOOLTIPS.items()},
    "zh_TW": {("*", english): chinese for english, chinese in _PROPERTY_TOOLTIPS.items()},
}


def _invalidate_ui_cache():
    """Bump the lightweight sidebar cache generation after structural changes."""
    global _UI_CACHE_GENERATION
    _UI_CACHE_GENERATION += 1
    _ARMATURE_STATS_CACHE.clear()
    _SUBSURF_MODIFIERS_CACHE.clear()
    _DISTANCE_LIMITS_CACHE.clear()


def _clamp_swing_twist_rad(swing_rad, twist_rad):
    """Clamp swing/twist joint angle limits to Bullet-safe ranges (radians)."""
    swing = max(0.0, min(float(swing_rad), MAX_SWING_ANGLE_RAD))
    twist = max(0.0, min(float(twist_rad), MAX_TWIST_ANGLE_RAD))
    return swing, twist


def _safe_root_damping_factor(follow_strength):
    """Bounded root-joint damping scale that prevents Bullet blowups at low follow."""
    follow = max(min(float(follow_strength), 1.0), 0.05)
    return max(0.5, min(2.0, 1.0 / math.sqrt(follow)))


def _lerp_taper(base_value, tip_scale, factor, min_value=None, max_value=None):
    """Linearly interpolate a parameter from root (factor=0) to tip (factor=1)."""
    t = max(0.0, min(float(factor), 1.0))
    scale = 1.0 + (float(tip_scale) - 1.0) * t
    value = float(base_value) * scale
    if min_value is not None:
        value = max(value, min_value)
    if max_value is not None:
        value = min(value, max_value)
    return value


def _read_scene_json_list(scene, key):
    """Read a JSON-encoded list from a scene IDProperty (with legacy list fallback)."""
    if scene is None:
        return []
    raw = scene.get(key)
    if not raw:
        return []
    if isinstance(raw, str):
        import json as _json
        try:
            parsed = _json.loads(raw)
        except (ValueError, TypeError):
            return []
        return parsed if isinstance(parsed, list) else []
    try:
        return [list(item) if hasattr(item, "__iter__") and not isinstance(item, (str, bytes, dict)) else item for item in raw]
    except TypeError:
        return []


def _write_scene_json_list(scene, key, items):
    """Persist a heterogeneous list safely as JSON string on a scene IDProperty."""
    if scene is None:
        return
    if not items:
        if key in scene.keys():
            del scene[key]
        return
    import json as _json
    scene[key] = _json.dumps(items, ensure_ascii=False, separators=(",", ":"))


def _armature_stats_cached(armature, scene=None):
    """Return cached counts and physics status for one armature without per-redraw scans."""
    if armature is None or armature.type != "ARMATURE":
        return (0, 0, 0, 0, False, False)
    obj_count = len(bpy.data.objects)
    muted_flag = bool(armature.get("rbs_physics_muted", False))
    scene_obj = scene or _current_scene()
    from .segments import written_ranges
    # Reuse the range index instead of decoding every bone from every segment on redraw.
    windows = written_ranges(scene_obj, armature)
    cache_key = (armature.name, _UI_CACHE_GENERATION, obj_count, muted_flag, windows)
    cached = _ARMATURE_STATS_CACHE.get(armature.name)
    if cached is not None and cached[0] == cache_key:
        return cached[1]
    chains = set()
    bodies = 0
    colliders = 0
    joints = 0
    arm_name = armature.name
    for obj in bpy.data.objects:
        if not obj.get("rbs_generated") or obj.get("rbs_armature") != arm_name:
            continue
        kind = obj.get("rbs_kind")
        if kind == "BODY":
            bodies += 1
            cid = obj.get("rbs_chain_id")
            if cid:
                chains.add(str(cid))
        elif kind == "COLLIDER":
            colliders += 1
        elif kind == "CONSTRAINT":
            joints += 1
    has_baked_frames = bool(windows)
    stats = (len(chains), bodies, colliders, joints, muted_flag, has_baked_frames)
    _ARMATURE_STATS_CACHE[arm_name] = (cache_key, stats)
    return stats


def _armature_distance_limits_cached(armature):
    """Return cached tuple of ``(dist_id, bone_a, bone_b, multiplier, init_dist, max_dist, min_mult, min_dist)``."""
    if armature is None or armature.type != "ARMATURE":
        return ()
    arm_name = armature.name
    cache_key = (arm_name, _UI_CACHE_GENERATION, len(bpy.data.objects))
    cached = _DISTANCE_LIMITS_CACHE.get(arm_name)
    if cached is not None and cached[0] == cache_key:
        return cached[1]
    entries = []
    for obj in bpy.data.objects:
        if not obj.get("rbs_generated") or obj.get("rbs_armature") != arm_name:
            continue
        if obj.get("rbs_kind") != "DISTANCE_CONSTRAINT" or obj.get("rbs_dist_role") != "SLIDER_LIMIT":
            continue
        dist_id = str(obj.get("rbs_dist_id", "") or "")
        bone_a = str(obj.get("rbs_bone_a", "") or "")
        bone_b = str(obj.get("rbs_bone_b", "") or "")
        mult = float(obj.get("rbs_dist_multiplier", 1.2))
        init_dist = float(obj.get("rbs_initial_distance", 0.0))
        max_dist = float(obj.get("rbs_max_distance", 0.0))
        min_mult = float(obj.get("rbs_dist_min_multiplier", 0.0))
        min_dist = float(obj.get("rbs_min_distance", 0.0))
        entries.append((dist_id, bone_a, bone_b, mult, init_dist, max_dist, min_mult, min_dist))
    entries.sort(key=lambda item: (item[1], item[2], item[0]))
    result = tuple(entries)
    _DISTANCE_LIMITS_CACHE[arm_name] = (cache_key, result)
    return result


def _bake_estimate_signature(scene, frame_start, frame_end, world=None):
    """Build a lightweight signature so stale bake speed estimates are invalidated."""
    rbw = world if world is not None else getattr(scene, "rigidbody_world", None)
    substeps = int(getattr(rbw, "substeps_per_frame", 0) or 0) if rbw is not None else 0
    iters = int(getattr(rbw, "solver_iterations", 0) or 0) if rbw is not None else 0
    body_count = sum(
        1 for obj in bpy.data.objects
        if obj.get("rbs_generated") and obj.get("rbs_kind") in {"BODY", "COLLIDER"}
    )
    return f"{int(frame_start)}:{int(frame_end)}:{substeps}:{iters}:{body_count}"


@contextmanager
def _preserve_object_mode(context, armature):
    """Switch ``armature`` to OBJECT mode if needed and restore mode/active on exit."""
    old_mode = getattr(armature, "mode", "OBJECT") if armature is not None else "OBJECT"
    arm_name = armature.name if armature is not None else None
    switched = False
    if armature is not None and old_mode != "OBJECT":
        bpy.context.view_layer.objects.active = armature
        bpy.ops.object.mode_set(mode="OBJECT")
        switched = True
    try:
        yield old_mode
    finally:
        if switched and arm_name:
            restored = bpy.data.objects.get(arm_name)
            if restored is not None and restored.name in bpy.context.view_layer.objects:
                try:
                    bpy.context.view_layer.objects.active = restored
                    restored.select_set(True)
                    if restored.mode != old_mode:
                        bpy.ops.object.mode_set(mode=old_mode)
                except (RuntimeError, TypeError):
                    pass


def _is_rbs_owned_datablock(data):
    """Return True only for meshes/armatures created by this add-on."""
    if data is None:
        return False
    if data.get("rbs_generated"):
        return True
    name = str(getattr(data, "name", "") or "")
    return name.startswith(PREFIX)


def _remove_object_and_orphan_data(obj, keep_shared_mesh=True):
    """Unlink/remove ``obj`` and purge its owned datablock when it becomes unused."""
    if obj is None:
        return
    data = getattr(obj, "data", None)
    obj_type = getattr(obj, "type", "")
    bpy.data.objects.remove(obj, do_unlink=True)
    if data is None or getattr(data, "users", 1) > 0:
        return
    if keep_shared_mesh and data.get("rbs_shared_mesh"):
        return
    if not _is_rbs_owned_datablock(data):
        return
    try:
        if obj_type == "MESH":
            bpy.data.meshes.remove(data)
        elif obj_type == "ARMATURE":
            bpy.data.armatures.remove(data)
    except (RuntimeError, ReferenceError):
        pass


def _cleanup_unused_shared_constraint_mesh():
    """Remove the shared constraint mesh once no generated joints reference it."""
    mesh = bpy.data.meshes.get(SHARED_CONSTRAINT_MESH_NAME)
    if mesh is not None and mesh.get("rbs_shared_mesh") and mesh.users == 0:
        try:
            bpy.data.meshes.remove(mesh)
        except (RuntimeError, ReferenceError):
            pass


def _shared_constraint_mesh():
    """Return a single reusable low-poly mesh shared by all constraint helpers."""
    mesh = bpy.data.meshes.get(SHARED_CONSTRAINT_MESH_NAME)
    if mesh is not None and len(mesh.vertices) == 8:
        return mesh
    mesh = _make_box_mesh(SHARED_CONSTRAINT_MESH_NAME, 0.025, 0.05)
    mesh.name = SHARED_CONSTRAINT_MESH_NAME
    mesh["rbs_generated"] = True
    mesh["rbs_shared_mesh"] = True
    return mesh


def _is_root_joint_object(joint):
    """Identify a chain's root joint even when Blender appends .001 suffixes."""
    if joint is None:
        return False
    if joint.get("rbs_is_root_joint"):
        return True
    con = getattr(joint, "rigid_body_constraint", None)
    obj1 = getattr(con, "object1", None) if con is not None else None
    if obj1 is not None and obj1.get("rbs_kind") == "ANCHOR":
        return True
    name = str(getattr(joint, "name", "") or "")
    base = name.rsplit(".", 1)[0] if "." in name and name.rsplit(".", 1)[1].isdigit() else name
    return base.endswith("_ROOT")


def _bake_frames_scope_items(self, context):
    """Return localized items for the bake-to-frames target scope enum."""
    return [
        ("ACTIVE_ARMATURE", _ui_text(context, "当前骨架", "Active Armature"), ""),
        ("ALL_CHAINS", _ui_text(context, "全部链", "All Chains"), ""),
        ("SELECTED_CHAINS", _ui_text(context, "仅选中链", "Selected Chains"), ""),
    ]


def _delete_frames_scope_items(self, context):
    """Deletion never offers a whole-armature fallback."""
    return [
        ("SELECTED_CHAINS", _ui_text(context, "仅选中链", "Selected Chains"),
         _ui_text(context, "选中任意一根链骨骼即可指定整条链", "Select any member to include its entire chain")),
        ("ALL_CHAINS", _ui_text(context, "全部链", "All Chains"),
         _ui_text(context, "仅当前骨架的全部刚体链", "All rigid body chains on the active armature")),
    ]


def _current_scene():
    """Return the active scene even while Blender registers an add-on."""
    scene = getattr(bpy.context, "scene", None)
    if scene is not None:
        return scene
    return bpy.data.scenes[0] if bpy.data.scenes else None


def _is_reference_armature(armature):
    return bool(
        armature is not None
        and armature.type == "ARMATURE"
        and armature.get("rbs_reference_for")
    )


def _strip_simulation_constraints(armature):
    """Keep only user-authored pose constraints on a reference armature."""
    for pose_bone in armature.pose.bones:
        for constraint in list(pose_bone.constraints):
            if constraint.name.startswith(
                (f"{PREFIX}SIMULATION", DAMPED_FOLLOW_PREFIX)
            ):
                pose_bone.constraints.remove(constraint)


def _ensure_reference_armature(armature):
    """Return an animation-only armature used by BODY limit constraints.

    The visible armature is driven from BODY proxies.  Pointing a BODY's
    Limit Distance constraint back at that same armature creates a depsgraph
    cycle.  This copy shares the source action and user pose setup, but never
    receives generated simulation constraints.
    """
    if armature is None or armature.type != "ARMATURE":
        return armature
    if _is_reference_armature(armature):
        return armature
    name = f"{REFERENCE_ARMATURE_PREFIX}{armature.name}"
    reference = bpy.data.objects.get(name)
    if reference is None or reference.type != "ARMATURE":
        reference = armature.copy()
        reference.data = armature.data.copy()
        reference.name = name
        reference.data.name = f"{name}_DATA"
        for collection in list(reference.users_collection):
            collection.objects.unlink(reference)
        scene = _current_scene()
        if scene is not None:
            scene.collection.objects.link(reference)
    # Object.copy() normally carries animation data, but assigning the action
    # explicitly also repairs references made by early Blender versions.
    if armature.animation_data is not None and armature.animation_data.action is not None:
        reference.animation_data_create()
        reference.animation_data.action = armature.animation_data.action
        # Share only this armature's slot when the Action has several owners.
        src_slot = armature.animation_data.action_slot
        if src_slot is not None:
            reference.animation_data.action_slot = src_slot
    reference.matrix_world = armature.matrix_world.copy()
    reference.hide_viewport = True
    reference.hide_render = True
    try:
        reference.hide_set(True)
    except RuntimeError:
        pass
    reference["rbs_reference_for"] = armature.name
    reference["rbs_generated"] = True
    reference["rbs_kind"] = "REFERENCE_ARMATURE"
    _strip_simulation_constraints(reference)
    return reference

# These are deliberately kept as data rather than hidden operator branches so
# the same values are used by the menu, the add-preset operator, and tests.
_CHAIN_PRESET_FIELDS = (
    "chain_radius",
    "body_length_scale",
    "mass",
    "linear_damping",
    "angular_damping",
    "follow_strength",
    "spring_stiffness",
    "spring_damping",
    "angular_spring_scale",
    "use_angle_limit",
    "max_swing_angle",
    "max_twist_angle",
    "use_pose_angle_clamp",
    "taper_radius_tip",
    "taper_mass_tip",
    "taper_stiffness_tip",
    "taper_swing_tip",
    "chain_collision_layers",
    "distance_limit_match_mode",
    "distance_limit_multiplier",
    "distance_limit_min_multiplier",
    "distance_limit_neighbor_count",
    "distance_limit_close_loop",
    "distance_limit_tail_guard",
    "distance_limit_layered_mesh",
)
_VALID_DISTANCE_MATCH_MODES = frozenset(
    {"CHAIN_NEAREST", "CHAIN_NUMBER", "CHAIN_ORDER", "SELECTED_PAIR"}
)


def _make_preset_entry(
    label,
    *,
    chain_radius,
    body_length_scale,
    mass,
    linear_damping,
    angular_damping,
    follow_strength,
    spring_stiffness,
    spring_damping,
    angular_spring_scale,
    use_angle_limit,
    max_swing_deg,
    max_twist_deg,
    use_pose_angle_clamp,
    taper_radius_tip,
    taper_mass_tip,
    taper_stiffness_tip,
    taper_swing_tip,
    dl_mode="CHAIN_NEAREST",
    dl_mult=1.20,
    dl_min_mult=0.50,
    dl_k=2,
    dl_loop=False,
    dl_tail=True,
    dl_layered=False,
    layers=None,
):
    layer_tuple = tuple(RBS_COLLISION_BITS) if layers is None else tuple(bool(v) for v in layers[:MAX_COLLISION_BITS])
    if len(layer_tuple) < MAX_COLLISION_BITS:
        layer_tuple = layer_tuple + (False,) * (MAX_COLLISION_BITS - len(layer_tuple))
    return {
        "label": label,
        "chain_radius": float(chain_radius),
        "body_length_scale": float(body_length_scale),
        "mass": float(mass),
        "linear_damping": float(linear_damping),
        "angular_damping": float(angular_damping),
        "follow_strength": float(follow_strength),
        "spring_stiffness": float(spring_stiffness),
        "spring_damping": float(spring_damping),
        "angular_spring_scale": float(angular_spring_scale),
        "use_angle_limit": bool(use_angle_limit),
        "max_swing_angle": math.radians(max_swing_deg),
        "max_twist_angle": math.radians(max_twist_deg),
        "use_pose_angle_clamp": bool(use_pose_angle_clamp),
        "taper_radius_tip": float(taper_radius_tip),
        "taper_mass_tip": float(taper_mass_tip),
        "taper_stiffness_tip": float(taper_stiffness_tip),
        "taper_swing_tip": float(taper_swing_tip),
        "chain_collision_layers": layer_tuple,
        "distance_limit_match_mode": str(dl_mode),
        "distance_limit_multiplier": float(dl_mult),
        "distance_limit_min_multiplier": float(dl_min_mult),
        "distance_limit_neighbor_count": int(dl_k),
        "distance_limit_close_loop": bool(dl_loop),
        "distance_limit_tail_guard": bool(dl_tail),
        "distance_limit_layered_mesh": bool(dl_layered),
    }


def _coerce_preset_layers(raw, fallback=None):
    """Normalize collision-layer values from bool vectors, JSON bool lists, or 1-based layer ints."""
    default_bits = list(RBS_COLLISION_BITS if fallback is None else fallback)
    if raw is None:
        return default_bits
    try:
        items = list(raw)
    except TypeError:
        return default_bits
    if not items:
        return default_bits
    if all(isinstance(v, bool) for v in items):
        bits = [bool(v) for v in items[:MAX_COLLISION_BITS]]
        if len(bits) < MAX_COLLISION_BITS:
            bits.extend([False] * (MAX_COLLISION_BITS - len(bits)))
        return bits if any(bits) else default_bits
    if all(isinstance(v, int) and not isinstance(v, bool) for v in items) and len(items) < MAX_COLLISION_BITS:
        bits = [False] * MAX_COLLISION_BITS
        for num in items:
            if 1 <= num <= MAX_COLLISION_BITS:
                bits[num - 1] = True
        return bits if any(bits) else default_bits
    bits = [bool(v) for v in items[:MAX_COLLISION_BITS]]
    if len(bits) < MAX_COLLISION_BITS:
        bits.extend([False] * (MAX_COLLISION_BITS - len(bits)))
    return bits if any(bits) else default_bits


def _copy_preset_field(dst, src, field, default_val):
    """Copy one preset field from a dict or PropertyGroup into *dst* with type safety."""
    if isinstance(src, dict):
        raw = src.get(field, default_val)
    else:
        raw = getattr(src, field, default_val)
    if raw is None:
        raw = default_val
    if field == "chain_collision_layers":
        coerced = _coerce_preset_layers(raw, default_val)
        setattr(dst, field, coerced)
        return
    if field == "distance_limit_match_mode":
        mode = str(raw)
        coerced = mode if mode in _VALID_DISTANCE_MATCH_MODES else str(default_val)
    elif isinstance(default_val, bool):
        coerced = bool(raw)
    elif isinstance(default_val, int):
        try:
            coerced = int(raw)
        except (TypeError, ValueError):
            coerced = int(default_val)
    else:
        try:
            coerced = float(raw)
        except (TypeError, ValueError):
            coerced = float(default_val)
    try:
        if getattr(dst, field) == coerced:
            return
    except (AttributeError, TypeError, ValueError):
        pass
    setattr(dst, field, coerced)


_BUILTIN_CHAIN_PRESETS = {
    "DEFAULT": _make_preset_entry(
        "默认",
        chain_radius=0.01, body_length_scale=0.85, mass=0.50,
        linear_damping=0.85, angular_damping=0.45, follow_strength=0.50,
        spring_stiffness=10.0, spring_damping=7.5, angular_spring_scale=1.0,
        use_angle_limit=True, max_swing_deg=45.0, max_twist_deg=15.0, use_pose_angle_clamp=False,
        taper_radius_tip=1.00, taper_mass_tip=1.00, taper_stiffness_tip=1.00, taper_swing_tip=1.00,
        dl_mode="CHAIN_NEAREST", dl_mult=1.20, dl_min_mult=0.50, dl_k=2, dl_loop=False, dl_tail=True, dl_layered=False,
    ),
    "HAIR": _make_preset_entry(
        "长发（自然垂落）",
        chain_radius=0.028, body_length_scale=0.82, mass=0.90,
        linear_damping=0.40, angular_damping=0.45, follow_strength=0.55,
        spring_stiffness=12.0, spring_damping=8.0, angular_spring_scale=0.005,
        use_angle_limit=True, max_swing_deg=85.0, max_twist_deg=20.0, use_pose_angle_clamp=False,
        taper_radius_tip=0.90, taper_mass_tip=0.65, taper_stiffness_tip=0.80, taper_swing_tip=1.25,
        dl_mode="CHAIN_NEAREST", dl_mult=1.15, dl_min_mult=0.50, dl_k=2, dl_loop=False, dl_tail=True, dl_layered=False,
    ),
    "HAIR_SHORT": _make_preset_entry(
        "刘海 / 短发",
        chain_radius=0.016, body_length_scale=0.80, mass=0.60,
        linear_damping=0.55, angular_damping=0.55, follow_strength=0.60,
        spring_stiffness=14.0, spring_damping=9.0, angular_spring_scale=0.060,
        use_angle_limit=True, max_swing_deg=40.0, max_twist_deg=12.0, use_pose_angle_clamp=False,
        taper_radius_tip=0.85, taper_mass_tip=0.75, taper_stiffness_tip=0.85, taper_swing_tip=1.20,
        dl_mode="CHAIN_NEAREST", dl_mult=1.15, dl_min_mult=0.50, dl_k=2, dl_loop=False, dl_tail=True, dl_layered=False,
    ),
    "SKIRT": _make_preset_entry(
        "裙摆（单层/百褶）",
        chain_radius=0.024, body_length_scale=0.85, mass=1.00,
        linear_damping=0.45, angular_damping=0.50, follow_strength=0.50,
        spring_stiffness=10.0, spring_damping=7.5, angular_spring_scale=0.025,
        use_angle_limit=True, max_swing_deg=65.0, max_twist_deg=12.0, use_pose_angle_clamp=False,
        taper_radius_tip=1.50, taper_mass_tip=0.85, taper_stiffness_tip=0.85, taper_swing_tip=1.25,
        dl_mode="CHAIN_NEAREST", dl_mult=1.20, dl_min_mult=0.55, dl_k=2, dl_loop=True, dl_tail=True, dl_layered=False,
    ),
    "SKIRT_LAYERED": _make_preset_entry(
        "多层蓬蓬裙",
        chain_radius=0.025, body_length_scale=0.85, mass=1.10,
        linear_damping=0.48, angular_damping=0.52, follow_strength=0.50,
        spring_stiffness=11.0, spring_damping=8.0, angular_spring_scale=0.020,
        use_angle_limit=True, max_swing_deg=70.0, max_twist_deg=12.0, use_pose_angle_clamp=False,
        taper_radius_tip=1.75, taper_mass_tip=0.90, taper_stiffness_tip=0.85, taper_swing_tip=1.25,
        dl_mode="CHAIN_NEAREST", dl_mult=1.20, dl_min_mult=0.55, dl_k=3, dl_loop=True, dl_tail=True, dl_layered=True,
    ),
    "RIBBON": _make_preset_entry(
        "飘带 / 丝带",
        chain_radius=0.008, body_length_scale=0.85, mass=0.25,
        linear_damping=0.30, angular_damping=0.40, follow_strength=0.45,
        spring_stiffness=8.0, spring_damping=5.5, angular_spring_scale=0.000,
        use_angle_limit=True, max_swing_deg=100.0, max_twist_deg=35.0, use_pose_angle_clamp=False,
        taper_radius_tip=0.85, taper_mass_tip=0.60, taper_stiffness_tip=0.80, taper_swing_tip=1.35,
        dl_mode="CHAIN_NEAREST", dl_mult=1.30, dl_min_mult=0.40, dl_k=2, dl_loop=False, dl_tail=True, dl_layered=False,
    ),
    "CAPE_SLEEVE": _make_preset_entry(
        "披风 / 广袖",
        chain_radius=0.028, body_length_scale=0.85, mass=1.00,
        linear_damping=0.42, angular_damping=0.48, follow_strength=0.50,
        spring_stiffness=10.0, spring_damping=7.5, angular_spring_scale=0.012,
        use_angle_limit=True, max_swing_deg=80.0, max_twist_deg=18.0, use_pose_angle_clamp=False,
        taper_radius_tip=1.40, taper_mass_tip=0.80, taper_stiffness_tip=0.80, taper_swing_tip=1.25,
        dl_mode="CHAIN_NEAREST", dl_mult=1.25, dl_min_mult=0.50, dl_k=2, dl_loop=False, dl_tail=True, dl_layered=False,
    ),
    "TAIL_EAR": _make_preset_entry(
        "尾巴 / 兽耳",
        chain_radius=0.025, body_length_scale=0.85, mass=0.80,
        linear_damping=0.35, angular_damping=0.40, follow_strength=0.65,
        spring_stiffness=16.0, spring_damping=8.5, angular_spring_scale=0.100,
        use_angle_limit=True, max_swing_deg=55.0, max_twist_deg=25.0, use_pose_angle_clamp=False,
        taper_radius_tip=0.70, taper_mass_tip=0.50, taper_stiffness_tip=0.65, taper_swing_tip=1.35,
        dl_mode="CHAIN_NEAREST", dl_mult=1.25, dl_min_mult=0.50, dl_k=2, dl_loop=False, dl_tail=True, dl_layered=False,
    ),
    "ACCESSORY": _make_preset_entry(
        "挂件 / 金属饰品",
        chain_radius=0.012, body_length_scale=0.85, mass=1.80,
        linear_damping=0.18, angular_damping=0.28, follow_strength=0.45,
        spring_stiffness=25.0, spring_damping=12.0, angular_spring_scale=0.000,
        use_angle_limit=True, max_swing_deg=75.0, max_twist_deg=15.0, use_pose_angle_clamp=False,
        taper_radius_tip=1.00, taper_mass_tip=1.15, taper_stiffness_tip=1.00, taper_swing_tip=1.00,
        dl_mode="SELECTED_PAIR", dl_mult=1.15, dl_min_mult=0.50, dl_k=2, dl_loop=False, dl_tail=True, dl_layered=False,
    ),
    "SOFT_ELASTIC": _make_preset_entry(
        "弹性软体",
        chain_radius=0.035, body_length_scale=0.80, mass=0.60,
        linear_damping=0.38, angular_damping=0.48, follow_strength=0.75,
        spring_stiffness=16.0, spring_damping=8.0, angular_spring_scale=0.180,
        use_angle_limit=True, max_swing_deg=25.0, max_twist_deg=10.0, use_pose_angle_clamp=False,
        taper_radius_tip=1.00, taper_mass_tip=0.85, taper_stiffness_tip=1.00, taper_swing_tip=1.00,
        dl_mode="SELECTED_PAIR", dl_mult=1.10, dl_min_mult=0.60, dl_k=2, dl_loop=False, dl_tail=True, dl_layered=False,
    ),
}

# Scene presets can be used to tune the built-in entries without editing the
# add-on source. Names are matched after lower-casing and removing separators.
_BUILTIN_PRESET_ALIASES = {
    "DEFAULT": {"default", "默认", "moren"},
    "HAIR": {"hair", "toufa", "头发", "頭髮", "长发", "長髮", "长发（自然垂落）"},
    "HAIR_SHORT": {"hairshort", "bangs", "shorthair", "刘海", "短发", "刘海/短发", "刘海短发"},
    "SKIRT": {"skirt", "qunbai", "裙摆", "裙擺", "裙摆（单层/百褶）"},
    "SKIRT_LAYERED": {"skirtlayered", "layereddress", "多层蓬蓬裙", "蓬蓬裙", "多层裙"},
    "RIBBON": {"ribbon", "piaodai", "飘带", "飄帶", "丝带", "飘带/丝带", "飘带丝带"},
    "CAPE_SLEEVE": {"capesleeve", "cape", "sleeve", "披风", "广袖", "披风/广袖", "披风广袖"},
    "TAIL_EAR": {"tailear", "tail", "ear", "尾巴", "兽耳", "尾巴/兽耳", "尾巴兽耳"},
    "ACCESSORY": {"accessory", "charm", "pendant", "挂件", "金属饰品", "挂件/金属饰品", "挂件金属饰品"},
    "SOFT_ELASTIC": {"softelastic", "jiggle", "elastic", "弹性软体", "软体"},
}


def _normalize_preset_name(name):
    """Normalize user-entered preset names for stable alias matching."""
    return "".join(str(name or "").strip().lower().split()).replace("_", "").replace("-", "")


def _builtin_override(settings, key):
    """Return a scene preset that overrides a built-in entry, if present."""
    aliases = {_normalize_preset_name(value) for value in _BUILTIN_PRESET_ALIASES.get(key, ())}
    for index, preset in enumerate(getattr(settings, "chain_presets", ())):
        if _normalize_preset_name(getattr(preset, "preset_name", "")) in aliases:
            return index, preset
    return -1, None


def _collection(name, parent=None):
    """Get or create a collection and make sure it is linked to *parent*."""
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
    scene = _current_scene()
    owner = parent if parent is not None else scene.collection
    if owner.children.get(coll.name) is None:
        owner.children.link(coll)
    return coll


def physics_collections():
    root = _collection(ROOT_COLLECTION)
    bodies = _collection(BODIES_COLLECTION, root)
    colliders = _collection(COLLIDERS_COLLECTION, root)
    scene = _current_scene()
    world = scene.rigidbody_world if scene is not None else None
    if world is not None:
        # A single parent collection makes Blender evaluate both bodies and
        # passive colliders in the same rigid-body world.
        try:
            world.collection = root
        except (AttributeError, TypeError):
            pass
    return root, bodies, colliders


def _link_to_physics_root(obj):
    """Link a generated physics object directly to the world collection.

    Blender versions differ in whether a rigid-body world evaluates nested
    child collections consistently.  Keeping the object in its descriptive
    subcollection and linking it directly to ``RBS_Physics`` makes the world
    membership explicit without changing the outliner organization.
    """
    root = bpy.data.collections.get(ROOT_COLLECTION) or _collection(ROOT_COLLECTION)
    if root.objects.get(obj.name) is None:
        root.objects.link(obj)


def _migrate_generated_physics_objects(armature_name=None):
    """Bring proxies from older files into the active rigid-body world.

    Versions before the shared ``RBS_Physics`` collection could leave an
    existing body or collider only in a nested descriptive collection.  The
    object remains visible in the Outliner, but Blender versions differ in
    whether Bullet evaluates that nested collection when it is assigned as
    the rigid-body world's root.  Migrate all generated physics objects when
    an operator touches the scene so opening an old file does not require
    rebuilding every chain and collider.
    """
    root = bpy.data.collections.get(ROOT_COLLECTION) or _collection(ROOT_COLLECTION)
    kinds = BODY_PROXY_KINDS | {
        "COLLIDER", "ANCHOR", "DRIVER", "CONSTRAINT", "LIMIT_TARGET",
        "DISTANCE_LINK", "DISTANCE_CONSTRAINT", "DISTANCE_ANCHOR",
    }
    for obj in bpy.data.objects:
        kind = obj.get("rbs_kind")
        if not obj.get("rbs_generated"):
            # Very early builds did not write the custom metadata, but their
            # generated object names still used the stable RBS_* prefixes.
            if obj.name.startswith(f"{PREFIX}BODY_") and obj.rigid_body is not None:
                kind = "BODY"
            elif obj.name.startswith(f"{PREFIX}COLLIDER_") and obj.rigid_body is not None:
                kind = "COLLIDER"
            elif obj.name.startswith(f"{PREFIX}ANCHOR_") and obj.rigid_body is not None:
                kind = "ANCHOR"
            elif obj.name.startswith(f"{PREFIX}DRIVER_"):
                kind = "DRIVER"
            elif obj.name.startswith(CONSTRAINT_PREFIX) and obj.rigid_body_constraint is not None:
                kind = "CONSTRAINT"
            elif obj.name.startswith(DISTANCE_LINK_PREFIX) and obj.rigid_body is not None:
                kind = "DISTANCE_LINK"
            elif obj.name.startswith(DISTANCE_ANCHOR_PREFIX) and obj.rigid_body is not None:
                kind = "DISTANCE_ANCHOR"
            elif obj.name.startswith(DISTANCE_CONSTRAINT_PREFIX) and obj.rigid_body_constraint is not None:
                kind = "DISTANCE_CONSTRAINT"
            else:
                kind = None
        if kind not in kinds:
            continue
        if armature_name is not None and obj.get("rbs_armature") != armature_name:
            continue
        if not obj.get("rbs_generated"):
            obj["rbs_generated"] = True
            obj["rbs_kind"] = kind
        if root.objects.get(obj.name) is None:
            root.objects.link(obj)


def _remove_constraint_rigid_bodies():
    """Non-physics helpers must not also be active collision bodies."""
    removed = 0
    for obj in list(bpy.data.objects):
        if obj.get("rbs_kind") not in {"CONSTRAINT", "DISTANCE_CONSTRAINT", "IK_SHAPE"} or obj.rigid_body is None:
            continue
        _activate(obj)
        try:
            bpy.ops.rigidbody.object_remove()
            removed += 1
        except RuntimeError:
            # The caller may be outside Object mode; the next physics repair
            # pass will retry once Blender has switched modes.
            pass
    return removed


def _remove_nonphysics_rigid_bodies():
    """Remove accidental rigid bodies from plugin display/helper objects.

    MMDTools baking can operate on the active collection and may attach a
    rigid-body component to a mesh that happens to be inside
    ``RBS_IK_Controls``. IK custom-shape meshes and constraint helpers are
    display-only; removing their rigid-body component is safe and leaves the
    mesh datablock intact. Generated bodies/colliders/anchors remain untouched.
    """
    restore_mode = None
    active_object = bpy.context.view_layer.objects.active
    # Find the candidates first: reading rigid-body components and collections
    # works in any mode, so an empty pass must not pay for two mode switches.
    ik_collection = bpy.data.collections.get(IK_COLLECTION)
    ik_objects = set(ik_collection.all_objects) if ik_collection is not None else set()
    candidates = []
    for obj in list(bpy.data.objects):
        if obj.rigid_body is None:
            continue
        kind = obj.get("rbs_kind")
        generated_helper = kind in {"CONSTRAINT", "DISTANCE_CONSTRAINT", "DRIVER", "IK_SHAPE"}
        in_ik_controls = obj in ik_objects
        if generated_helper or in_ik_controls:
            candidates.append(obj)
    if not candidates:
        return 0
    if getattr(bpy.context, "mode", "OBJECT") != "OBJECT":
        try:
            if active_object is not None and active_object.type == "ARMATURE":
                restore_mode = active_object.mode
                bpy.ops.object.mode_set(mode="OBJECT")
            else:
                return 0
        except (RuntimeError, TypeError):
            return 0
    active = bpy.context.view_layer.objects.active
    selected_names = [obj.name for obj in bpy.context.selected_objects]
    removed = 0
    try:
        for obj in candidates:
            if bpy.data.objects.get(obj.name) is None or obj.rigid_body is None:
                continue
            _activate(obj)
            try:
                bpy.ops.rigidbody.object_remove()
                removed += 1
            except RuntimeError:
                pass
    finally:
        for obj in bpy.context.selected_objects:
            obj.select_set(False)
        for name in selected_names:
            selected = bpy.data.objects.get(name)
            if selected is not None:
                selected.select_set(True)
        if active is not None and bpy.data.objects.get(active.name) is not None:
            bpy.context.view_layer.objects.active = active
        if (
            restore_mode is not None
            and active is not None
            and bpy.data.objects.get(active.name) is not None
        ):
            try:
                bpy.ops.object.mode_set(mode=restore_mode)
            except (RuntimeError, TypeError):
                pass
    return removed


def _activate(obj):
    for other in bpy.context.selected_objects:
        other.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def _add_rigidbody(obj, rb_type="ACTIVE"):
    """Add a rigid body using the operator, which is the supported API."""
    _activate(obj)
    if obj.rigid_body is None:
        bpy.ops.rigidbody.object_add()
    rb = obj.rigid_body
    rb.type = rb_type
    return rb


def _set_mask(rb, mask):
    for i, value in enumerate(mask):
        rb.collision_collections[i] = bool(value)


# The 10,000x linear spring conversion used to prevent stretching also
# multiplies the angular torque. Keep Bullet's angular response separate.
_BULLET_DRAPE_FACTOR = 0.005
_BULLET_ORIGINAL_ANGLES = "_rbs_bullet_original_angles"
_ANGLE_FIELDS = tuple(f"spring_{kind}_ang_{axis}" for kind in ("stiffness", "damping") for axis in "xyz")


def _original_joint_angles(joint):
    """Undo only our calibration, keeping edits made in native Blender panels."""
    con = joint.rigid_body_constraint
    current = [getattr(con, attr) for attr in _ANGLE_FIELDS]
    saved = joint.get(_BULLET_ORIGINAL_ANGLES)
    if saved is None or len(saved) != len(current):
        return current
    return [base if math.isclose(value, base * _BULLET_DRAPE_FACTOR, rel_tol=1e-5) else value
            for base, value in zip(saved, current)]


def _set_bullet_drape(joint, enabled):
    """Apply once to unmodified add-on chain joints. Never rescale distance links."""
    if (not joint.get("rbs_generated") or joint.get("rbs_kind") != "CONSTRAINT"
            or not joint.is_editable or joint.animation_data is not None):
        return
    con = joint.rigid_body_constraint
    if not con or con.type != "GENERIC_SPRING" or enabled == (_BULLET_ORIGINAL_ANGLES in joint):
        return
    values = _original_joint_angles(joint)
    if enabled:
        child = con.object2
        if (not child or not child.get("rbs_generated") or child.get("rbs_kind") != "BODY"
                or "rbs_angular_spring_scale" not in child or not any(values)):
            return
        scale = float(child["rbs_angular_spring_scale"])
        # Native per-axis edits take precedence over the generated preset.
        if not all(math.isclose(value, getattr(con, attr.replace("_ang_", "_")) * scale,
                                rel_tol=1e-5, abs_tol=1e-7)
                   for attr, value in zip(_ANGLE_FIELDS, values)):
            return
        joint[_BULLET_ORIGINAL_ANGLES] = values
        values = [v * _BULLET_DRAPE_FACTOR for v in values]
    else:
        del joint[_BULLET_ORIGINAL_ANGLES]
    for attr, value in zip(_ANGLE_FIELDS, values):
        setattr(con, attr, value)


def _sync_bullet_drape(scene):
    from .gpu_cache import has_bake
    world = getattr(scene, "rigidbody_world", None)
    settings = getattr(scene, "rbs_settings", None)
    if (not settings or not world or not world.collection or _rigid_body_cache_is_baked(scene)
            or _rigid_body_cache_is_baking(scene) or has_bake(scene) or settings.frames_bake_running):
        return
    active = settings.solver_backend == "BULLET_CPU" and settings.bullet_natural_drape
    for obj in world.collection.all_objects:
        _set_bullet_drape(obj, active)


def _set_rigid_body_animated(obj, animated):
    """Write the *Animated* checkbox, and report whether it actually changed."""
    rigid_body = getattr(obj, "rigid_body", None)
    if rigid_body is None:
        return False
    if bool(rigid_body.kinematic) == bool(animated):
        return False
    rigid_body.kinematic = bool(animated)
    return True


def _normalize_rigid_body_animation(armature_name=None, *, objects=None):
    """Keep the *Animated* flag correct on every generated rigid body.

    Only body proxies are dynamic.  Every other generated object -- passive
    colliders, the root anchor, the limit targets and the constraint pivots -- is
    driven by a bone or by the add-on, so it must stay Animated:

    * a body proxy left Animated is baked as a static input, so the baked cache
      comes out frozen;
    * a helper left dynamic would be simulated and fight the chain it belongs to
      (Blender can re-attach a rigid body to a constraint owner after the world
      evaluates, so this is re-asserted rather than assumed).

    Returns ``(bodies_released, helpers_reasserted)``.
    """
    bodies_released = 0
    helpers_reasserted = 0
    bookkeeping_cleared = False
    for obj in (bpy.data.objects if objects is None else objects):
        if not obj.get("rbs_generated"):
            continue
        if armature_name and obj.get("rbs_armature") != armature_name:
            continue
        kind = obj.get("rbs_kind")
        if kind in {"BODY", "DISTANCE_LINK"}:
            if _set_rigid_body_animated(obj, False):
                bodies_released += 1
            # The one-frame hand-off bookkeeping must go too, otherwise the
            # depsgraph handler would turn the flag back on while rebasing.
            for key in (
                "rbs_initial_follow_pending",
                "rbs_initial_follow_frame",
                "rbs_overlap_adjusted",
                "rbs_release_frame",
            ):
                if key in obj:
                    try:
                        del obj[key]
                        bookkeeping_cleared = True
                    except KeyError:
                        pass
        elif _set_rigid_body_animated(obj, True):
            helpers_reasserted += 1
    if bodies_released or bookkeeping_cleared:
        _rebuild_follow_object_cache()
    return bodies_released, helpers_reasserted


def _configure_collision_contact(rb, radius):
    """Keep small generated proxies from tunneling through passive colliders.

    Hair/ribbon proxies can be only a few millimetres wide.  Blender leaves
    the rigid-body margin disabled by default, which makes those thin boxes
    particularly easy to skip between Bullet steps.  Use a small, explicit
    margin that remains below the proxy radius so it improves contact without
    materially changing the visible collision size.
    """
    try:
        rb.enabled = True
        # Use the evaluated mesh source for saved files created by older
        # Blender builds.  DEFORM can retain a stale shape after reload even
        # when the object itself is no longer being deformed.
        if hasattr(rb, "mesh_source"):
            rb.mesh_source = "FINAL"
        rb.use_margin = True
        # Keep the margin below a millimetre.  It is only a numerical contact
        # aid; a large default margin would make the physical proxy visibly
        # larger than the displayed collider.
        rb.collision_margin = min(max(float(radius) * 0.02, 0.00025), 0.001)
        rb.use_deactivation = False
    except (AttributeError, TypeError, ValueError):
        # These properties are present in supported Blender versions.  Keep
        # the add-on usable with older 3.x builds that expose fewer settings.
        pass


def _configure_rigidbody_world_contact():
    """Use enough Bullet substeps for thin bone proxies to register contact."""
    scene = _current_scene()
    world = scene.rigidbody_world if scene is not None else None
    if world is None:
        return
    try:
        world.substeps_per_frame = max(int(world.substeps_per_frame), 20)
        world.solver_iterations = max(int(world.solver_iterations), 20)
    except (AttributeError, TypeError, ValueError):
        pass


def _refresh_rigidbody_collision_shape(obj, shape, update=True):
    """Rebuild a collider shape after its final parent/world matrix is set.

    Blender creates the Bullet shape lazily.  When a passive collider is
    parented to a pose bone after ``rigidbody.object_add``, the first shape can
    retain the pre-parent dimensions even though the mesh is now displayed at
    the final bone transform.  Cycling through a different shape forces
    Blender to rebuild the Bullet proxy from the evaluated object dimensions.
    The requested shape is restored before the object is used by the world.

    ``update=False`` skips the dependency-graph flush so a caller creating many
    colliders can evaluate once at the end; a full-scene evaluation per collider
    is what made adding colliders slower the more objects a scene already had.
    """
    rb = getattr(obj, "rigid_body", None)
    if rb is None:
        return
    target = str(shape)
    # Avoid a no-op assignment: Blender does not rebuild a shape when the enum
    # value is unchanged.  BOX is a cheap intermediate for all supported
    # collider shapes; use SPHERE for BOX itself.
    intermediate = "SPHERE" if target == "BOX" else "BOX"
    try:
        rb.collision_shape = intermediate
        rb.collision_shape = target
    except (RuntimeError, TypeError, ValueError):
        # Older Blender versions may reject an intermediate shape for a mesh
        # that has not been evaluated yet.  The final assignment still keeps
        # the requested API value and is safe to retry after the depsgraph
        # update below.
        rb.collision_shape = target
    if update:
        bpy.context.view_layer.update()


def _collision_layers_from_settings(settings=None):
    """Blender collision layers selected in the panel.

    The last layer (``RBS_COLLISION_BITS``) is the default so generated chains keep
    behaving exactly as earlier releases, and several layers may be selected so two
    characters' chains can be kept out of each other's way.
    """
    if settings is None:
        settings = getattr(_current_scene(), "rbs_settings", None)
    layers = getattr(settings, "chain_collision_layers", None)
    if layers is None or not any(bool(value) for value in layers):
        return RBS_COLLISION_BITS
    return tuple(bool(value) for value in layers)


def _collision_layer_summary(layers=None):
    """1-based list of the active layers, for panels and reports."""
    if layers is None:
        layers = _collision_layers_from_settings()
    numbers = [str(index + 1) for index, enabled in enumerate(layers) if enabled]
    return ", ".join(numbers) if numbers else str(RBS_COLLISION_BIT + 1)


def _rigid_body_layer_mask(rb):
    if rb is None:
        return 0
    return sum(1 << i for i, enabled in enumerate(rb.collision_collections) if enabled and i < MAX_COLLISION_BITS)


def _proxy_layer_unions(armature_name):
    """Collect global and per-armature body layers in one pass on file load."""
    masks = {}
    combined = 0
    for obj in bpy.data.objects:
        if not obj.get("rbs_generated") or obj.get("rbs_kind") != "BODY":
            continue
        owner = obj.get("rbs_armature")
        if not owner or (armature_name is not None and owner != armature_name):
            continue
        mask = _rigid_body_layer_mask(obj.rigid_body)
        if mask:
            masks[owner] = masks.get(owner, 0) | mask
            combined |= mask

    def layers(mask):
        return tuple(bool(mask & (1 << i)) for i in range(MAX_COLLISION_BITS)) if mask else RBS_COLLISION_BITS

    return layers(combined), {owner: layers(mask) for owner, mask in masks.items()}


def _proxy_layer_union(armature_name=None):
    """Union of collision layers used by the requested body proxies."""
    return _proxy_layer_unions(armature_name)[0]


def _has_manual_collider_layers(obj):
    manual = obj.get("rbs_collision_layers_manual")
    if manual is not None:
        return bool(manual)
    # Older automatic colliders kept the default legacy bit even when the
    # union changed. Only Apply Layers wrote a different highest enabled bit.
    bit = obj.get("rbs_collision_bit", RBS_COLLISION_BIT)
    return (
        isinstance(bit, int) and 0 <= bit < RBS_COLLISION_BIT
        and "rbs_collision_layers" in obj
        and bit == _rigid_body_layer_mask(obj.rigid_body).bit_length() - 1
    )


def _sync_collider_layers(armature_name=None):
    """Keep automatic colliders on their own armature's layers, preserving explicit choices."""
    union, by_armature = _proxy_layer_unions(armature_name)
    updated = 0
    for obj in bpy.data.objects:
        if not obj.get("rbs_generated") or obj.get("rbs_kind") != "COLLIDER":
            continue
        owner = obj.get("rbs_armature")
        if not owner or (armature_name is not None and owner != armature_name):
            continue
        rb = obj.rigid_body
        if rb is None:
            continue
        if "rbs_collision_layers_manual" not in obj:
            obj["rbs_collision_layers_manual"] = _has_manual_collider_layers(obj)
        if obj.get("rbs_collision_layers_manual"):
            continue
        layers = by_armature.get(owner, RBS_COLLISION_BITS)
        if tuple(rb.collision_collections) != layers:
            _set_mask(rb, layers)
        if tuple(obj.get("rbs_collision_layers", ())) != layers:
            obj["rbs_collision_layers"] = list(layers)
        updated += 1
    return updated, union


def _descendant_bone_names(armature, bone_names):
    """The given bone names plus every descendant bone."""
    names = set(bone_names)
    for name in list(bone_names):
        bone = armature.data.bones.get(name)
        if bone is None:
            continue
        stack = list(bone.children)
        while stack:
            child = stack.pop()
            if child.name in names:
                continue
            names.add(child.name)
            stack.extend(child.children)
    return names


def _proxies_for_bone_set(armature, bone_names, kinds):
    """Generated objects of ``kinds`` owned by any of the given bones."""
    wanted = set(bone_names)
    return [
        obj for obj in bpy.data.objects
        if obj.get("rbs_generated")
        and obj.get("rbs_kind") in kinds
        and obj.get("rbs_armature") == armature.name
        and obj.get("rbs_bone") in wanted
    ]


def _apply_layers_to_objects(objects, layers):
    """Write a collision-layer selection onto generated rigid bodies."""
    legacy_bit = max(
        (index for index, enabled in enumerate(layers) if enabled),
        default=RBS_COLLISION_BIT,
    )
    updated = 0
    for obj in objects:
        rb = obj.rigid_body
        if rb is None:
            continue
        _set_mask(rb, layers)
        obj["rbs_collision_bit"] = legacy_bit
        obj["rbs_collision_layers"] = [bool(value) for value in layers]
        if obj.get("rbs_kind") == "COLLIDER":
            obj["rbs_collision_layers_manual"] = True
        updated += 1
    return updated


def _normalize_body_collision_masks(armature_name=None, force=False):
    """Give generated body proxies of one armature the selected collision layers.

    Older versions assigned one of Blender's 20 collision layers to each bone,
    which made long rigs and multiple chains consume the finite layer budget.
    Proxies now share the layers selected on the panel (the last layer by
    default), and the selection only changes how proxies collide with each other;
    colliders are handled by ``_sync_collider_layers``.

    ``force=False`` only tags objects that predate the recorded selection, which
    is what the load-time pass wants: it must not move an armature that already
    has its own layers.  ``force=True`` re-applies the current selection to the
    whole armature, which is what creating a chain and the explicit "apply layers"
    button need.
    """
    layers = _collision_layers_from_settings()
    legacy_bit = max(
        (index for index, enabled in enumerate(layers) if enabled),
        default=RBS_COLLISION_BIT,
    )
    for obj in bpy.data.objects:
        if not obj.get("rbs_generated") or obj.get("rbs_kind") != "BODY":
            continue
        if armature_name is not None and obj.get("rbs_armature") != armature_name:
            continue
        if not force and obj.get("rbs_collision_layers"):
            # Already tagged by a previous run; keep whatever it was given.
            continue
        rb = obj.rigid_body
        if rb is not None:
            _set_mask(rb, layers)
        # Retain this metadata for files created by earlier releases, but make it
        # explicit which layers are actually in use.
        obj["rbs_collision_bit"] = legacy_bit
        obj["rbs_collision_layers"] = [bool(value) for value in layers]


def _local_mesh_dimensions(obj):
    """Return unscaled local bounding-box dimensions of ``obj``."""
    bbox = getattr(obj, "bound_box", None)
    if bbox and len(bbox) == 8:
        xs = [float(vertex[0]) for vertex in bbox]
        ys = [float(vertex[1]) for vertex in bbox]
        zs = [float(vertex[2]) for vertex in bbox]
        return Vector((max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)))
    scale = obj.scale
    dims = obj.dimensions
    return Vector(
        (
            abs(float(dims.x) / float(scale.x)) if abs(float(scale.x)) > 1e-8 else abs(float(dims.x)),
            abs(float(dims.y) / float(scale.y)) if abs(float(scale.y)) > 1e-8 else abs(float(dims.y)),
            abs(float(dims.z) / float(scale.z)) if abs(float(scale.z)) > 1e-8 else abs(float(dims.z)),
        )
    )


def _proxy_collision_profile(obj):
    """Return the world axis, half length and radial radius of a proxy."""
    rb = getattr(obj, "rigid_body", None)
    shape = getattr(rb, "collision_shape", "BOX") if rb is not None else "BOX"
    rotation = obj.matrix_world.to_3x3().normalized()
    local_dimensions = _local_mesh_dimensions(obj)
    world_scale = obj.matrix_world.to_scale()
    dimensions = Vector(
        (
            abs(float(local_dimensions.x) * float(world_scale.x)),
            abs(float(local_dimensions.y) * float(world_scale.y)),
            abs(float(local_dimensions.z) * float(world_scale.z)),
        )
    )
    if obj.get("rbs_kind") == "BODY":
        axis = (rotation @ Vector((0.0, 1.0, 0.0))).normalized()
        half_length = dimensions.y * 0.5
        radial_radius = max(dimensions.x, dimensions.z) * 0.5
    elif shape == "CAPSULE":
        axis = (rotation @ Vector((0.0, 0.0, 1.0))).normalized()
        half_length = dimensions.z * 0.5
        radial_radius = max(dimensions.x, dimensions.y) * 0.5
    elif shape == "BOX":
        axis = (rotation @ Vector((0.0, 1.0, 0.0))).normalized()
        half_length = dimensions.y * 0.5
        radial_radius = max(dimensions.x, dimensions.z) * 0.5
    else:
        axis = (rotation @ Vector((0.0, 0.0, 1.0))).normalized()
        half_length = max(dimensions) * 0.5
        radial_radius = half_length
    return axis, half_length, radial_radius


def _stabilize_body_collider_overlaps(armature_name=None):
    """Separate severe initial body/collider overlaps before Bullet steps.

    Bullet can resolve ordinary contact, but two long proxies starting at the
    exact same center have no reliable contact normal.  The resulting impulse
    can launch a skirt chain sideways or leave it on the wrong side of a leg.
    Move only the dynamic body, by the smallest cross-section offset needed to
    establish a contact normal.  The body remains driven by its generated
    pose targets after this one-time initialization adjustment.
    """
    bodies = []
    colliders_by_armature = {}
    for obj in bpy.data.objects:
        if not obj.get("rbs_generated") or obj.get("rbs_kind") not in {"BODY", "COLLIDER"}:
            continue
        owner = obj.get("rbs_armature")
        bone = obj.get("rbs_bone")
        if not owner or not bone or (armature_name is not None and owner != armature_name):
            continue
        mask = _rigid_body_layer_mask(obj.rigid_body)
        if not mask:
            continue
        if obj.get("rbs_kind") == "BODY":
            bodies.append((obj, owner, bone, mask))
        else:
            colliders_by_armature.setdefault(owner, []).append((obj, bone, mask))

    # Only evaluate profiles for eligible contacts, at most once per object.
    collider_profiles = {}
    changed = False
    for body, owner, body_bone, body_mask in bodies:
        body_location = None
        for collider, collider_bone, collider_mask in colliders_by_armature.get(owner, ()):
            if body_bone == collider_bone or not (body_mask & collider_mask):
                continue
            if body_location is None:
                body_axis, body_half_length, body_radius = _proxy_collision_profile(body)
                body_location = body.matrix_world.translation
            if collider not in collider_profiles:
                collider_profiles[collider] = (collider.matrix_world.translation.copy(), *_proxy_collision_profile(collider))
            collider_location, collider_axis, collider_half_length, collider_radius = collider_profiles[collider]
            delta = body_location - collider_location
            # Cheap bound first: nothing can overlap once the centres are farther
            # apart than the sum of both bodies' axial and radial extents.
            reach = body_half_length + collider_half_length + body_radius + collider_radius
            if delta.length_squared > reach * reach:
                continue
            axial_distance = abs(delta.dot(collider_axis))
            if axial_distance > body_half_length + collider_half_length:
                continue
            radial = delta - collider_axis * delta.dot(collider_axis)
            radial_distance = radial.length
            required = body_radius + collider_radius + 1e-4
            if radial_distance >= required:
                continue
            if radial_distance > 1e-6:
                direction = radial.normalized()
            else:
                direction = collider_axis.cross(body_axis)
                if direction.length <= 1e-6:
                    direction = collider_axis.cross(Vector((0.0, 0.0, 1.0)))
                if direction.length <= 1e-6:
                    direction = collider_axis.cross(Vector((0.0, 1.0, 0.0)))
                direction.normalize()
            offset = direction * (required - radial_distance)
            rb = body.rigid_body
            if rb is not None:
                # Hold the body only while its transform is written, so Bullet
                # does not fight the correction.
                rb.kinematic = True
            body.matrix_world.translation = body.matrix_world.translation + offset
            body_location = body.matrix_world.translation
            if rb is not None:
                # Release immediately.  A body proxy left on "Animated" is baked
                # as a static input, so the flag must never survive an operator;
                # the separation applied above is what avoids the first-step
                # overlap, not a one-frame hold.
                rb.kinematic = False
            changed = True
    # One evaluation for all corrections; the per-correction update this replaced
    # re-evaluated the whole scene for every adjusted body.
    if changed:
        bpy.context.view_layer.update()


def _set_display_visibility(obj, visible):
    """Hide a generated proxy without disabling its rigid-body simulation."""
    obj.hide_viewport = not visible
    obj.hide_render = not visible
    try:
        obj.hide_set(not visible)
    except RuntimeError:
        # hide_set can fail when called while a different view layer is active;
        # hide_viewport still gives the requested result in that case.
        pass


def _set_body_proxy_visibility(armature_name, visible):
    """Apply visibility to all rigid-body proxies belonging to one armature."""
    for obj in bpy.data.objects:
        if (
            obj.get("rbs_generated")
            and obj.get("rbs_armature") == armature_name
            and obj.get("rbs_kind") in BODY_PROXY_KINDS
        ):
            _set_display_visibility(obj, visible)


def _ensure_world():
    scene = _current_scene()
    if scene is None:
        return
    _migrate_spring_parameter_scale()
    if scene.rigidbody_world is None:
        try:
            bpy.ops.rigidbody.world_add()
        except RuntimeError:
            # object_add normally creates the world lazily; this is only a
            # fallback for unusual contexts.
            pass
    physics_collections()
    _migrate_generated_physics_objects()
    _migrate_dynamic_root_anchors()
    _migrate_root_damped_follow_targets()
    _rebuild_follow_object_cache()
    _migrate_body_limit_distance_constraints()
    for armature in (obj for obj in bpy.data.objects if obj.type == "ARMATURE"):
        ik_bones = _generated_ik_chain_bones(armature)
        if ik_bones:
            _restore_ik_colliders(armature)
    _configure_rigidbody_world_contact()


def _rigid_body_cache_point_cache(scene=None):
    """Return the scene's rigid-body point cache, or None when absent."""
    scene = scene or _current_scene()
    world = getattr(scene, "rigidbody_world", None) if scene is not None else None
    return getattr(world, "point_cache", None) if world is not None else None


def _rigid_body_cache_is_baked(scene=None):
    return bool(getattr(_rigid_body_cache_point_cache(scene), "is_baked", False))


def _on_main_thread():
    """Return True when the caller runs on Blender's main thread.

    Blender's cache bake calls ``BKE_scene_graph_update_for_newframe_ex`` on its
    own job thread, and that fires ``frame_change_post`` there.  Writing scene
    data from a worker thread corrupts state the main thread is using at the same
    moment; two separate crashes (a stale relation inside
    ``deg_graph_detect_cycles`` and a bad pointer inside
    ``wm_event_do_notifiers``) came from exactly that.  Handlers therefore refuse
    to write unless they are on the main thread.
    """
    return threading.current_thread() is threading.main_thread()


def _rigid_body_cache_is_baking(scene=None):
    """Return True while the rigid-body point cache is being baked.

    Blender's ``Rigid Body World > Cache > Bake`` button runs
    ``BKE_ptcache_bake`` on a window-manager job thread, and that loop calls
    ``BKE_scene_graph_update_for_newframe_ex`` once per frame.  The frame-change
    handlers therefore run on the bake thread while the main thread keeps
    redrawing the viewport, so both threads work on the same dependency graph.

    Writing object transforms, parenting or rigid-body state from a handler in
    that window mutates the graph from a second thread; Blender then follows a
    stale relation inside ``deg_graph_detect_cycles`` and dies with an access
    violation.  Every callback below therefore stays completely silent while a
    bake is in progress.
    """
    if _BAKE_SUSPENDED:
        return True
    point_cache = _rigid_body_cache_point_cache(scene)
    if point_cache is None:
        return False
    try:
        return bool(point_cache.is_baking)
    except AttributeError:
        # ``is_baking`` is available in every supported Blender version; keep
        # the guard total so a missing property can never break the handlers.
        return False


class _SuspendedSimulationCallbacks:
    """Silence this add-on's simulation callbacks for the duration of a bake."""

    __slots__ = ("_previous",)

    def __enter__(self):
        global _BAKE_SUSPENDED
        self._previous = _BAKE_SUSPENDED
        _BAKE_SUSPENDED = True
        return self

    def __exit__(self, _exc_type, _exc, _traceback):
        global _BAKE_SUSPENDED
        # Tolerate a mismatched __exit__ so a caller's mistake can never leave
        # the flag stuck on and silence the simulation callbacks forever.
        _BAKE_SUSPENDED = getattr(self, "_previous", False)
        return False


def _suspended_simulation_callbacks():
    """Context manager used by the bake operators."""
    return _SuspendedSimulationCallbacks()


def _simulation_callbacks_suspended():
    """True while this add-on has suspended its own simulation callbacks.

    Feature modules must call this instead of reading ``_BAKE_SUSPENDED``:
    ``from .core import *`` copies a module-level bool at import time, so the
    copied name would never see later rebinds.
    """
    return bool(_BAKE_SUSPENDED)


def _rigid_body_world_for_bake(scene, create=False):
    """Return the scene's rigid-body world, optionally creating it."""
    if scene is None:
        return None
    world = getattr(scene, "rigidbody_world", None)
    if world is not None or not create:
        return world
    try:
        bpy.ops.rigidbody.world_add()
    except RuntimeError:
        return getattr(scene, "rigidbody_world", None)
    return getattr(scene, "rigidbody_world", None)


def _clip_bake_iteration_value(value, minimum, maximum, fallback):
    try:
        number = int(value)
    except (AttributeError, TypeError, ValueError):
        return fallback
    return min(max(number, minimum), maximum)


def _apply_bake_iteration_settings(settings, context=None):
    """Push the panel's iteration values onto the scene's rigid-body world.

    ``settings`` is the ``AYARBS_Settings`` instance; Blender calls this as a
    property update callback with ``(settings, context)``.
    """
    scene = getattr(context, "scene", None) if context is not None else None
    scene = scene or _current_scene()
    world = getattr(scene, "rigidbody_world", None) if scene is not None else None
    if world is None or settings is None:
        return
    world.substeps_per_frame = _clip_bake_iteration_value(
        getattr(settings, "bake_substeps_per_frame", None), 1, 200, 20
    )
    world.solver_iterations = _clip_bake_iteration_value(
        getattr(settings, "bake_solver_iterations", None), 1, 1000, 20
    )


def _sync_bake_iteration_settings_from_world(scene=None):
    """Show the rigid-body world's real values in the panel.

    Users can also edit these two values in Blender's own Physics properties,
    so the panel copies them back once per file load instead of silently
    displaying stale numbers.
    """
    scene = scene or _current_scene()
    world = getattr(scene, "rigidbody_world", None) if scene is not None else None
    settings = getattr(scene, "rbs_settings", None) if scene is not None else None
    if world is None or settings is None:
        return
    substeps = _clip_bake_iteration_value(
        getattr(world, "substeps_per_frame", None), 1, 200, 20
    )
    iterations = _clip_bake_iteration_value(
        getattr(world, "solver_iterations", None), 1, 1000, 20
    )
    # Assign only on change: the properties use an update callback that writes
    # back to the world, and a no-op assignment would still fire it.
    if int(getattr(settings, "bake_substeps_per_frame", substeps)) != substeps:
        settings.bake_substeps_per_frame = substeps
    if int(getattr(settings, "bake_solver_iterations", iterations)) != iterations:
        settings.bake_solver_iterations = iterations


def _format_duration(seconds, context=None):
    """Human-readable duration for the bake estimate (localized)."""
    zh = _is_chinese_ui(context)
    try:
        value = max(float(seconds), 0.0)
    except (TypeError, ValueError):
        return "未知" if zh else "unknown"
    if value < 60.0:
        return f"{value:.1f} 秒" if zh else f"{value:.1f}s"
    minutes, rest = divmod(value, 60.0)
    if minutes < 60.0:
        return f"{int(minutes)} 分 {rest:.0f} 秒" if zh else f"{int(minutes)}m {rest:.0f}s"
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours} 小时 {minutes} 分" if zh else f"{hours}h {minutes}m"


def _restore_bake_time(scene, frame, subframe):
    """Blender reports negative subframes but frame_set accepts only [0, 1]."""
    if subframe < 0.0:
        frame -= 1
        subframe += 1.0
    scene.frame_set(frame, subframe=subframe)


def _apply_bake_frame_range(settings, context=None):
    """Write the panel's cache frame range onto the scene point cache.

    Blender's own *Rigid Body World > Cache > Bake* bakes exactly
    ``point_cache.frame_start`` .. ``point_cache.frame_end``, so these two
    properties hold that same range instead of a private copy.
    """
    scene = getattr(context, "scene", None) if context is not None else None
    scene = scene or _current_scene()
    point_cache = _rigid_body_cache_point_cache(scene)
    from .gpu_cache import has_bake as has_gpu_bake
    if (point_cache is None or settings is None or settings.solver_backend == "XPBD_GPU"
            or point_cache.is_baked or has_gpu_bake(scene)):
        return
    start = _clip_bake_iteration_value(
        getattr(settings, "bake_frame_start", None), BAKE_FRAME_MIN, BAKE_FRAME_MAX, 1
    )
    end = _clip_bake_iteration_value(
        getattr(settings, "bake_frame_end", None), BAKE_FRAME_MIN, BAKE_FRAME_MAX, 250
    )
    if end < start:
        end = start
    point_cache.frame_start = start
    point_cache.frame_end = end


def _sync_bake_frame_range_from_cache(scene=None):
    """Show the point cache's real frame range in the panel once per load."""
    scene = scene or _current_scene()
    point_cache = _rigid_body_cache_point_cache(scene)
    settings = getattr(scene, "rbs_settings", None) if scene is not None else None
    if settings is None:
        return
    from .gpu_cache import cache_info
    from . import segments
    gpu = cache_info(scene)
    if gpu is not None:
        start, end = gpu["frame_start"], gpu["frame_end"]
    elif point_cache is not None and (point_cache.is_baked or settings.solver_backend == "BULLET_CPU"):
        if not point_cache.is_baked and settings.get(segments.BULLET_OUTPUT):
            # An in-memory cache may be gone after reload. Its earlier preroll
            # start is not the requested output start.
            _apply_bake_frame_range(settings)
            return
        start, end = segments.bullet_window(scene, point_cache)
    else:
        return
    # A user can have already entered the next range while retaining the previous cache.
    if (gpu or point_cache.is_baked) and (start, end) != segments.requested(settings):
        arm = gpu.get("armature") if gpu else settings.get(segments.BULLET_OUTPUT, {}).get("arm")
        if (start, end) in segments.written_ranges(scene, arm):
            return
    # Assign only on change: the update callback writes back to the cache.
    if int(getattr(settings, "bake_frame_start", start)) != start:
        settings.bake_frame_start = start
    if int(getattr(settings, "bake_frame_end", end)) != end:
        settings.bake_frame_end = end


# Bullet cannot advance over missing frames in its unbaked point cache.
# Store the user's sync mode only for the lifetime of a live preview.
_BULLET_PREVIEW_SYNC = {}


def _live_bullet_chains(scene):
    settings = getattr(scene, "rbs_settings", None)
    world = getattr(scene, "rigidbody_world", None)
    if (not settings or settings.solver_backend != "BULLET_CPU" or settings.gpu_preview_active
            or settings.frames_bake_running or not world or not world.enabled or not world.collection
            or _rigid_body_cache_is_baked(scene) or _rigid_body_cache_is_baking(scene)):
        return False
    from .gpu_cache import has_bake
    if has_bake(scene):
        return False
    for obj in world.collection.all_objects:
        if not obj.get("rbs_generated") or obj.get("rbs_kind") != "BODY":
            continue
        rb = obj.rigid_body
        arm = scene.objects.get(obj.get("rbs_armature", ""))
        if (not rb or rb.type != "ACTIVE" or not rb.enabled or not arm or not arm.pose
                or arm.get("rbs_physics_muted")):
            continue
        bone = arm.pose.bones.get(obj.get("rbs_bone", ""))
        if bone and any(not c.mute and c.influence > 0 and c.name.startswith(f"{PREFIX}SIMULATION")
                        and c.type in {"DAMPED_TRACK", "COPY_LOCATION"} for c in bone.constraints):
            return True
    return False


@persistent
def _rbs_playback_pre(scene, _depsgraph=None):
    if not _on_main_thread() or scene.sync_mode == "NONE" or not _live_bullet_chains(scene):
        return
    _BULLET_PREVIEW_SYNC[scene.session_uid] = scene.sync_mode
    scene.sync_mode = "NONE"


@persistent
def _rbs_playback_post(scene, _depsgraph=None):
    original = _BULLET_PREVIEW_SYNC.pop(scene.session_uid, None)
    if original and scene.sync_mode == "NONE":
        scene.sync_mode = original


@persistent
def _rbs_playback_save_pre(_dummy):
    # Do not serialize the temporary playback mode if the user saves mid-preview.
    if _BULLET_PREVIEW_SYNC:
        for scene in bpy.data.scenes:
            original = _BULLET_PREVIEW_SYNC.get(scene.session_uid)
            if original and scene.sync_mode == "NONE":
                scene.sync_mode = original
            elif original:
                _BULLET_PREVIEW_SYNC.pop(scene.session_uid, None)


@persistent
def _rbs_playback_save_post(_dummy):
    if _BULLET_PREVIEW_SYNC:
        for scene in bpy.data.scenes:
            if scene.sync_mode == _BULLET_PREVIEW_SYNC.get(scene.session_uid):
                scene.sync_mode = "NONE"


def _restore_bullet_playback():
    _rbs_playback_save_pre(None)
    _BULLET_PREVIEW_SYNC.clear()


@persistent
def _rbs_load_post(_dummy):
    """Repair generated proxies when a scene made by an older build loads."""
    # During addon_enable Blender supplies a restricted context without a
    # ``scene`` attribute.  Fall back to the first loaded scene in that case.
    scene = getattr(bpy.context, "scene", None)
    if scene is None:
        try:
            scene = bpy.data.scenes[0] if bpy.data.scenes else None
        except AttributeError:
            # _RestrictData is used while register() is called from
            # addon_utils; load_post will perform the repair once normal
            # Blender data access is available.
            return
    if scene is None:
        return
    _invalidate_ui_cache()
    _RESET_RANGES.clear()
    _BULLET_PREVIEW_SYNC.clear()
    try:
        from .selection_sync import reset_selection_sync_state, register_selection_sync_msgbus
        reset_selection_sync_state()
        register_selection_sync_msgbus()
    except (ImportError, AttributeError, RuntimeError):
        pass
    # Repair old writes before cache sync and GPU resume can reapply the old shot.
    from .segments import detach_missing_actions
    for scn in getattr(bpy.data, "scenes", ()):
        scn_settings = getattr(scn, "rbs_settings", None)
        if scn_settings is not None and getattr(scn_settings, "frames_bake_running", False):
            scn_settings.frames_bake_running = False
            scn_settings.frames_bake_progress = 0.0
            scn_settings.frames_bake_status = ""
        detach_missing_actions(scn)
    _migrate_spring_parameter_scale()
    generated = any(obj.get("rbs_generated") for obj in bpy.data.objects)
    # Never create RBS collections or alter Rigid Body World solver steps in
    # unrelated .blend files that merely contain non-RBS rigid bodies.
    if not generated:
        return
    physics_collections()
    _migrate_generated_physics_objects()
    _migrate_dynamic_root_anchors()
    _migrate_root_damped_follow_targets()
    _rebuild_follow_object_cache()
    _migrate_body_limit_distance_constraints()
    _remove_nonphysics_rigid_bodies()
    _normalize_body_collision_masks()
    _sync_collider_layers()
    for armature in (obj for obj in bpy.data.objects if obj.type == "ARMATURE"):
        ik_bones = _generated_ik_chain_bones(armature)
        if ik_bones:
            _restore_ik_colliders(armature)
    _sync_bake_iteration_settings_from_world(scene)
    _sync_bake_frame_range_from_cache(scene)
    # Keep dynamic bodies non-kinematic on file load so baked/live runs do not freeze.
    _normalize_rigid_body_animation()
    _sync_bullet_drape(scene)
    _configure_rigidbody_world_contact()
    _invalidate_ui_cache()


@persistent
def _rbs_frame_change_post(scene):
    """Release overlap and initial-follow proxies after the first frame."""
    if not _on_main_thread():
        # Never write from a bake job thread; see _on_main_thread.
        return
    if _rigid_body_cache_is_baking(scene):
        # A bake evaluates the rigid-body world on its own job thread.  The
        # chains stay attached only because the anchors, the root follow targets
        # and the static IK helpers are moved *imperatively* by this add-on, so
        # those transform writes must keep running: without them a bake hangs
        # every chain at its build position (playback would still follow, which
        # is exactly the "only during baking" symptom).  Structural and
        # rigid-body writes stay off because rebuilding graph relations from the
        # bake thread crashed Blender inside deg_graph_detect_cycles.
        _update_follow_transforms_for_bake(scene)
        return
    settings = getattr(scene, "rbs_settings", None)
    if settings and not _SUSPEND_FOLLOW_DEPTH and not settings.frames_bake_running:
        from .segments import apply_empty_tails
        apply_empty_tails(scene)
    from .gpu_cache import is_playing
    if is_playing(scene):
        return
    if (_RESET_RANGES and not _SUSPEND_FOLLOW_DEPTH and not _rigid_body_cache_is_baked(scene)
            and not getattr(settings, "frames_bake_running", False)):
        from .chain import _apply_reset_range
        _apply_reset_range(scene)
    if getattr(settings, "gpu_preview_active", False):
        return
    if _rigid_body_cache_is_baked(scene):
        # A baked cache already contains body transforms and kinematic state.
        # Do not scan every object or touch any rigid-body property while
        # previewing it; only refresh the lightweight root target once.
        _update_root_follow_targets()
        return
    _update_dynamic_root_anchors()
    _sync_pending_initial_follow()
    current = int(getattr(scene, "frame_current", 0))
    # This set contains only the one-frame kinematic hand-off state. Cleanup
    # of accidental helpers/bodies remains in explicit repair/reset paths.
    for name in tuple(_FOLLOW_RELEASE_NAMES):
        obj = bpy.data.objects.get(name)
        if obj is None or obj.rigid_body is None:
            _FOLLOW_RELEASE_NAMES.discard(name)
            continue
        if obj.get("rbs_overlap_adjusted"):
            release_frame = int(obj.get("rbs_release_frame", current))
            if current >= release_frame:
                obj.rigid_body.kinematic = False
                try:
                    del obj["rbs_overlap_adjusted"]
                    del obj["rbs_release_frame"]
                except KeyError:
                    pass
        if obj.get("rbs_initial_follow_pending"):
            build_frame = int(obj.get("rbs_initial_follow_frame", current))
            if current != build_frame and not obj.get("rbs_overlap_adjusted"):
                obj.rigid_body.kinematic = False
                try:
                    del obj["rbs_initial_follow_pending"]
                    del obj["rbs_initial_follow_frame"]
                except KeyError:
                    pass
        if not obj.get("rbs_overlap_adjusted") and not obj.get("rbs_initial_follow_pending"):
            _FOLLOW_RELEASE_NAMES.discard(name)
    # ROOT_FOLLOW is intentionally updated once per frame. Updating it from
    # depsgraph_update_post can run dozens of times during one viewport frame,
    # especially while a rigid-body cache is being previewed.
    _update_root_follow_targets()


def _rbs_deferred_repair():
    """Run the active-scene migration after addon registration context ends."""
    if getattr(bpy.context, "scene", None) is None:
        return 0.1
    _rbs_load_post(None)
    if not any(obj.get("rbs_generated") for obj in bpy.data.objects):
        return None
    active = bpy.context.object
    active_name = active.name if active is not None else None
    selected_names = [obj.name for obj in bpy.context.selected_objects]
    restore_mode = None
    if active is not None and active.type == "ARMATURE":
        restore_mode = active.mode
        if restore_mode != "OBJECT":
            try:
                bpy.ops.object.mode_set(mode="OBJECT")
            except RuntimeError:
                restore_mode = None
    _remove_constraint_rigid_bodies()
    _remove_nonphysics_rigid_bodies()
    if active_name:
        original_active = bpy.data.objects.get(active_name)
        if original_active is not None:
            for obj in bpy.context.selected_objects:
                obj.select_set(False)
            original_active.select_set(True)
            bpy.context.view_layer.objects.active = original_active
            for name in selected_names:
                selected = bpy.data.objects.get(name)
                if selected is not None:
                    selected.select_set(True)
    if restore_mode is not None and restore_mode != "OBJECT":
        try:
            bpy.ops.object.mode_set(mode=restore_mode)
        except RuntimeError:
            pass
    return None


def _bone_points(armature, pose_bone):
    head = armature.matrix_world @ pose_bone.head
    tail = armature.matrix_world @ pose_bone.tail
    delta = tail - head
    length = max(delta.length, 0.001)
    return head, tail, delta, length


def _bone_world_rotation(armature, pose_bone):
    """Return the current pose bone rotation, including bone roll."""
    world_matrix = armature.matrix_world @ pose_bone.matrix
    # Normalizing removes pose/armature scale from the rotation while keeping
    # the current orientation and roll. Proxy mesh dimensions are set in world
    # units separately, so applying scale here would double-scale the body.
    return world_matrix.to_3x3().normalized().to_quaternion()


def _make_box_mesh(name, radius, length, start_y=0.0):
    """Create a box along local Y; pass ``-length / 2`` for a centered mesh."""
    r = radius
    end_y = start_y + length
    verts = [
        (-r, start_y, -r), (r, start_y, -r), (r, start_y, r), (-r, start_y, r),
        (-r, end_y, -r), (r, end_y, -r), (r, end_y, r), (-r, end_y, r),
    ]
    faces = [
        (0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
        (1, 5, 6, 2), (2, 6, 7, 3), (4, 0, 3, 7),
    ]
    mesh = bpy.data.meshes.new(name + "_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh["rbs_generated"] = True
    return mesh


def _rebuild_box_mesh_vertices(mesh, radius, length, start_y=0.0):
    """Resize an existing 8-vertex RBS box mesh in place without recreating objects."""
    if mesh is None or len(mesh.vertices) != 8:
        return False
    r = max(float(radius), 0.001)
    end_y = float(start_y) + max(float(length), 0.001)
    coords = (
        (-r, start_y, -r), (r, start_y, -r), (r, start_y, r), (-r, start_y, r),
        (-r, end_y, -r), (r, end_y, -r), (r, end_y, r), (-r, end_y, r),
    )
    for vertex, co in zip(mesh.vertices, coords):
        vertex.co = co
    mesh.update()
    return True


def _make_capsule_mesh(name, radius, length, start_y=0.0, segments=16, hemisphere_rings=4):
    """Create a capsule along local +Z for Blender's CAPSULE rigid-body shape.

    ``length`` is the cylinder section length.  The caller supplies a
    centered ``start_y`` for backward compatibility with older generated
    files; the resulting mesh is converted to local Z before it is returned.
    """
    radius = max(radius, 0.001)
    length = max(length, 0.001)
    ring_specs = []
    # Lower hemisphere, from the lower pole to the head equator.
    for i in range(1, hemisphere_rings):
        angle = -pi * 0.5 + (pi * 0.5) * (i / hemisphere_rings)
        ring_specs.append((radius * sin(angle), radius * cos(angle)))
    ring_specs.append((0.0, radius))
    # Cylinder section ends at the tail equator.
    ring_specs.append((length, radius))
    # Upper hemisphere, from the tail equator to the upper pole.
    for i in range(1, hemisphere_rings):
        angle = (pi * 0.5) * (i / hemisphere_rings)
        ring_specs.append((length + radius * sin(angle), radius * cos(angle)))

    verts = [(0.0, start_y - radius, 0.0)]
    rings = []
    for y, ring_radius in ring_specs:
        ring = []
        for segment in range(segments):
            angle = 2.0 * pi * segment / segments
            ring.append(len(verts))
            verts.append((ring_radius * cos(angle), y + start_y, ring_radius * sin(angle)))
        rings.append(ring)
    top_pole = len(verts)
    verts.append((0.0, start_y + length + radius, 0.0))

    faces = []
    first = rings[0]
    for segment in range(segments):
        nxt = (segment + 1) % segments
        faces.append((0, first[nxt], first[segment]))
    for lower, upper in zip(rings, rings[1:]):
        for segment in range(segments):
            nxt = (segment + 1) % segments
            faces.append((lower[segment], lower[nxt], upper[nxt], upper[segment]))
    last = rings[-1]
    for segment in range(segments):
        nxt = (segment + 1) % segments
        faces.append((last[segment], last[nxt], top_pole))

    # The ring vertices are emitted counter-clockwise when viewed from the
    # outside, while the pole-to-ring winding above is opposite to Blender's
    # outward convention.  Flip every face so the visible capsule and any
    # optional mesh-based rigid-body fallback have outward normals.  Without
    # this, the capsule looks inside-out under solid shading and can produce
    # broken-looking highlights at the bone ends.
    faces = [tuple(reversed(face)) for face in faces]

    # Blender's CAPSULE rigid-body primitive is aligned to local Z.  The
    # capsule is built in Y above to retain the existing ring construction;
    # convert the mesh to Z and reverse winding once more because the axis
    # swap changes handedness.
    verts = [(x, z, y) for x, y, z in verts]
    faces = [tuple(reversed(face)) for face in faces]

    mesh = bpy.data.meshes.new(name + "_Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    mesh["rbs_generated"] = True
    return mesh


def _parent_to_pose_bone_preserve_world(obj, armature, pose_bone, world_matrix):
    """Parent an object to a pose bone without changing its world transform."""
    bpy.context.view_layer.update()
    obj.parent = armature
    obj.parent_type = "BONE"
    obj.parent_bone = pose_bone.name
    bpy.context.view_layer.update()
    obj.matrix_world = world_matrix
    bpy.context.view_layer.update()


def _bone_has_simulation_driver(pose_bone):
    """Return whether a pose bone is fed back from a simulated proxy.

    A collider parented to such a bone creates a dependency cycle in Blender:
    rigid-body world -> collider transform -> pose bone -> simulated body.
    Colliders on animated/non-simulated bones can still use normal bone
    parenting and follow the animation in real time.
    """
    return any(
        constraint.name.startswith(f"{PREFIX}SIMULATION")
        for constraint in pose_bone.constraints
    )


def _flatten_matrix(matrix):
    return [float(value) for row in matrix for value in row]


def _matrix_from_flat(raw):
    if raw is None or len(raw) != 16:
        return None
    try:
        return Matrix(
            tuple(tuple(float(raw[row * 4 + col]) for col in range(4)) for row in range(4))
        )
    except (TypeError, ValueError):
        return None


def _matrices_differ(a, b, epsilon=1.0e-7):
    return any(
        abs(float(a[row][col]) - float(b[row][col])) > epsilon
        for row in range(4)
        for col in range(4)
    )


def _rebuild_follow_object_cache():
    """Index only RBS follow objects so depsgraph callbacks avoid scene scans."""
    _DYNAMIC_ROOT_ANCHOR_NAMES.clear()
    _ROOT_FOLLOW_TARGET_NAMES.clear()
    _STATIC_IK_HELPER_NAMES.clear()
    _FOLLOW_RELEASE_NAMES.clear()
    for obj in bpy.data.objects:
        if obj.get("rbs_kind") in {"ANCHOR", "DISTANCE_ANCHOR"} and obj.get("rbs_follow_mode") == "DYNAMIC_ROOT":
            _DYNAMIC_ROOT_ANCHOR_NAMES.add(obj.name)
        elif obj.get("rbs_kind") == "ROOT_FOLLOW":
            _ROOT_FOLLOW_TARGET_NAMES.add(obj.name)
        elif obj.get("rbs_follow_mode") == "STATIC_IK":
            _STATIC_IK_HELPER_NAMES.add(obj.name)
        if obj.get("rbs_overlap_adjusted") or obj.get("rbs_initial_follow_pending"):
            _FOLLOW_RELEASE_NAMES.add(obj.name)


def _chain_objects(armature_name, chain_id):
    return [
        obj for obj in bpy.data.objects
        if obj.get("rbs_generated")
        and obj.get("rbs_armature") == armature_name
        and obj.get("rbs_chain_id") == chain_id
        and obj.get("rbs_kind") in CHAIN_OBJECT_KINDS
    ]


def _update_dynamic_root_anchors(structural=True):
    """Move every dynamic root anchor onto its follow bone.

    ``structural=False`` writes transforms only.  That mode is used while a bake
    runs: re-parenting and rigid-body state changes rebuild dependency-graph
    relations, and doing that from the bake job thread crashed Blender inside
    ``deg_graph_detect_cycles``.
    """
    global _UPDATING_DYNAMIC_ROOT_ANCHORS
    if _UPDATING_DYNAMIC_ROOT_ANCHORS:
        return
    _UPDATING_DYNAMIC_ROOT_ANCHORS = True
    try:
        for name in tuple(_DYNAMIC_ROOT_ANCHOR_NAMES):
            anchor = bpy.data.objects.get(name)
            if anchor is None:
                _DYNAMIC_ROOT_ANCHOR_NAMES.discard(name)
                continue
            if anchor.get("rbs_follow_mode") != "DYNAMIC_ROOT":
                continue
            armature = bpy.data.objects.get(anchor.get("rbs_armature", ""))
            # ``rbs_bone`` was used by the first dynamic-anchor prototype.
            # Prefer the explicit follow-bone metadata but keep old files
            # readable until the migration pass has run.
            if "rbs_follow_bone" in anchor:
                # Explicit empty string means follow the armature object itself
                # (top-level root bone or simulated upstream parent). Do NOT
                # fall back to rbs_bone via `or`, which double-multiplied the
                # root bone's rotation matrix.
                follow_bone_name = str(anchor.get("rbs_follow_bone") or "")
            else:
                follow_bone_name = str(anchor.get("rbs_bone") or "")
            pose_bone = (
                armature.pose.bones.get(follow_bone_name)
                if follow_bone_name
                and armature is not None
                and armature.type == "ARMATURE"
                else None
            )
            follow_matrix = _matrix_from_flat(anchor.get("rbs_root_follow_matrix"))
            if armature is None or armature.type != "ARMATURE" or follow_matrix is None:
                continue
            if pose_bone is not None:
                follow_base = armature.matrix_world @ pose_bone.matrix
            else:
                follow_base = armature.matrix_world.copy()
            target_matrix = follow_base @ follow_matrix
            if _matrices_differ(anchor.matrix_world, target_matrix):
                if structural:
                    anchor.parent = None
                anchor.matrix_world = target_matrix
            if (
                structural
                and anchor.rigid_body is not None
                and not anchor.rigid_body.kinematic
            ):
                # Mark the object as a kinematic input after the transform
                # update so Bullet consumes the new world matrix on the next
                # simulation step.
                anchor.rigid_body.kinematic = True
    finally:
        _UPDATING_DYNAMIC_ROOT_ANCHORS = False


def _migrate_dynamic_root_anchors():
    """Detach legacy bone-parented anchors and preserve their rest offset."""
    for anchor in bpy.data.objects:
        if (
            anchor.get("rbs_kind") != "ANCHOR"
            or not anchor.get("rbs_generated")
        ):
            continue
        armature = bpy.data.objects.get(anchor.get("rbs_armature", ""))
        if armature is None or armature.type != "ARMATURE":
            continue
        root_bone = armature.pose.bones.get(str(anchor.get("rbs_bone", "")))
        if root_bone is None:
            continue
        follow_bone = root_bone.parent
        if follow_bone is not None and _bone_has_simulation_driver(follow_bone):
            follow_bone = None
        follow_base = (
            armature.matrix_world @ follow_bone.matrix
            if follow_bone is not None
            else armature.matrix_world.copy()
        )
        follow_matrix = _matrix_from_flat(anchor.get("rbs_root_follow_matrix"))
        if anchor.parent is not None or follow_matrix is None:
            world = anchor.matrix_world.copy()
            anchor.parent = None
            anchor.parent_type = "OBJECT"
            anchor.parent_bone = ""
            anchor.matrix_world = world
            anchor["rbs_follow_mode"] = "DYNAMIC_ROOT"
            anchor["rbs_follow_bone"] = follow_bone.name if follow_bone else ""
            anchor["rbs_root_follow_matrix"] = _flatten_matrix(
                follow_base.inverted() @ world
            )
        elif anchor.get("rbs_follow_mode") != "DYNAMIC_ROOT":
            anchor["rbs_follow_mode"] = "DYNAMIC_ROOT"
            anchor["rbs_follow_bone"] = follow_bone.name if follow_bone else ""


def _make_root_follow_target(armature, root_bone, body, collection, chain_id=""):
    """Create a non-parented target for the root's damped-follow constraint."""
    name = f"{DAMPED_FOLLOW_PREFIX}{armature.name}_{root_bone.name}_TARGET"
    target = bpy.data.objects.get(name)
    if target is None or target.get("rbs_kind") != "ROOT_FOLLOW":
        target = bpy.data.objects.new(name, None)
        collection.objects.link(target)
        _link_to_physics_root(target)
    target.matrix_world = body.matrix_world.copy()
    target.location = body.matrix_world.translation.copy()
    bpy.context.view_layer.update()
    target["rbs_generated"] = True
    target["rbs_kind"] = "ROOT_FOLLOW"
    target["rbs_armature"] = armature.name
    target["rbs_bone"] = root_bone.name
    target["rbs_source_body"] = body.name
    if chain_id:
        target["rbs_chain_id"] = chain_id
    _set_display_visibility(target, False)
    return target


def _update_root_follow_targets():
    """Copy body transforms to root follow targets outside the depsgraph graph."""
    global _UPDATING_ROOT_FOLLOW_TARGETS
    if _UPDATING_ROOT_FOLLOW_TARGETS:
        return
    _UPDATING_ROOT_FOLLOW_TARGETS = True
    try:
        for name in tuple(_ROOT_FOLLOW_TARGET_NAMES):
            target = bpy.data.objects.get(name)
            if target is None:
                _ROOT_FOLLOW_TARGET_NAMES.discard(name)
                continue
            if target.get("rbs_kind") != "ROOT_FOLLOW":
                continue
            body = bpy.data.objects.get(str(target.get("rbs_source_body", "")))
            if body is not None and _matrices_differ(target.matrix_world, body.matrix_world):
                target.matrix_world = body.matrix_world.copy()
    finally:
        _UPDATING_ROOT_FOLLOW_TARGETS = False


def _update_follow_transforms_for_bake(scene=None):
    """Refresh the imperative follow transforms while a bake is running.

    The chains are attached by callbacks, not by parenting: the root anchor, the
    root follow target the root bone tracks, and the static IK helpers are all
    moved here.  A bake that skipped this would leave every chain hanging at its
    build position while normal playback still followed correctly, which is the
    "proxies only stop following during a bake" symptom.

    Only transforms are written.  Re-parenting and rigid-body state changes are
    deliberately excluded, because they rebuild dependency-graph relations and
    that is what crashed Blender when it ran on the bake job thread.
    """
    _update_dynamic_root_anchors(structural=False)
    _update_root_follow_targets()
    _update_static_ik_helpers(scene, None, allow_during_bake=True)


def _migrate_root_damped_follow_targets():
    """Break legacy root BODY targets by inserting ROOT_FOLLOW helpers."""
    _root, body_collection, _colliders = physics_collections()
    for armature in (obj for obj in bpy.data.objects if obj.type == "ARMATURE"):
        for pose_bone in armature.pose.bones:
            for constraint in pose_bone.constraints:
                if (
                    constraint.type != "DAMPED_TRACK"
                    or not constraint.name.startswith(DAMPED_FOLLOW_PREFIX)
                ):
                    continue
                body = getattr(constraint, "target", None)
                if (
                    body is None
                    or body.get("rbs_kind") != "BODY"
                    or body.get("rbs_armature") != armature.name
                ):
                    continue
                chain_id = str(body.get("rbs_chain_id", ""))
                helper = _make_root_follow_target(
                    armature,
                    pose_bone,
                    body,
                    body_collection,
                    chain_id=chain_id,
                )
                constraint.target = helper


def _sync_pending_initial_follow():
    """Rebase a chain only while its initial-follow hand-off is pending.

    Parent edits and animated Center/Spine transforms after that hand-off are
    intentionally left for the root spring. Rebasing the complete chain on
    every depsgraph update would keep all bodies kinematic and disable physics.
    """
    global _UPDATING_INITIAL_FOLLOW
    if _UPDATING_INITIAL_FOLLOW:
        return
    if not any(
        (
            (anchor := bpy.data.objects.get(name)) is not None
            and anchor.get("rbs_initial_follow_pending")
        )
        for name in tuple(_DYNAMIC_ROOT_ANCHOR_NAMES)
    ):
        return
    _UPDATING_INITIAL_FOLLOW = True
    try:
        for anchor in list(bpy.data.objects):
            if (
                anchor.get("rbs_kind") != "ANCHOR"
                or anchor.rigid_body is None
            ):
                continue
            chain_id = str(anchor.get("rbs_chain_id", ""))
            arm_name = str(anchor.get("rbs_armature", ""))
            if not chain_id or not arm_name:
                continue
            previous = _matrix_from_flat(anchor.get("rbs_sync_anchor_matrix"))
            current = anchor.matrix_world.copy()
            if previous is None:
                anchor["rbs_sync_anchor_matrix"] = _flatten_matrix(current)
                continue
            delta = current @ previous.inverted()
            changed = any(abs(float(delta[row][col]) - (1.0 if row == col else 0.0)) > 1.0e-6 for row in range(4) for col in range(4))
            if changed:
                current_frame = int(getattr(_current_scene(), "frame_current", 0))
                chain_objects = _chain_objects(arm_name, chain_id)
                # Rebase only during the build frame. Once the initial
                # follow hand-off has passed, an animated Center/Spine parent
                # must pull the root joint through its spring; rebasing the
                # complete chain every depsgraph update would keep every body
                # kinematic forever and eliminate simulation.
                rebase_initial = any(
                    obj.get("rbs_kind") == "BODY"
                    and obj.rigid_body is not None
                    and obj.get("rbs_initial_follow_pending")
                    and int(obj.get("rbs_initial_follow_frame", -1)) == current_frame
                    for obj in chain_objects
                )
                if rebase_initial:
                    for obj in chain_objects:
                        if obj == anchor:
                            continue
                        # The root constraint is parented to the anchor and
                        # will follow it automatically; other helpers need
                        # the same world-space delta during initialization.
                        if obj.parent == anchor:
                            continue
                        obj.matrix_world = delta @ obj.matrix_world
                        if obj.get("rbs_kind") == "BODY" and obj.rigid_body is not None:
                            obj.rigid_body.kinematic = True
                anchor["rbs_sync_anchor_matrix"] = _flatten_matrix(current)
    finally:
        _UPDATING_INITIAL_FOLLOW = False


@persistent
def _rbs_depsgraph_update_post(scene, _depsgraph):
    # Skip while build_chain is assembling half-built anchors/bodies/joints.
    if _SUSPEND_FOLLOW_DEPTH > 0:
        return
    # Never write from a bake job thread; see _on_main_thread.
    if not _on_main_thread():
        return
    # Never touch the graph while a bake job thread is rebuilding it; see
    # _rigid_body_cache_is_baking for the crash this prevents.
    if _rigid_body_cache_is_baking(scene):
        return
    try:
        from .selection_sync import sync_selection_if_changed
        sync_selection_if_changed(bpy.context)
    except (ImportError, AttributeError, RuntimeError, TypeError, ReferenceError):
        pass
    # A baked cache already contains the evaluated kinematic input. Skipping
    # anchor writes during preview prevents recursive depsgraph invalidation.
    if _rigid_body_cache_is_baked(scene):
        return
    from .gpu_cache import is_playing
    if is_playing(scene) or bool(getattr(getattr(scene, "rbs_settings", None), "gpu_preview_active", False)):
        return
    _update_dynamic_root_anchors()
    _sync_pending_initial_follow()


def _freeze_colliders_on_simulated_bones(armature):
    """Detach colliders that would otherwise feed a simulated bone back into physics."""
    for obj in bpy.data.objects:
        if (
            obj.get("rbs_kind") != "COLLIDER"
            or obj.get("rbs_armature") != armature.name
            or obj.parent != armature
            or obj.parent_type != "BONE"
        ):
            continue
        pose_bone = armature.pose.bones.get(obj.get("rbs_bone", ""))
        if pose_bone is None or not _bone_has_simulation_driver(pose_bone):
            continue
        raw_matrix = obj.get("rbs_initial_world_matrix")
        if raw_matrix is not None and len(raw_matrix) == 16:
            world_matrix = Matrix(
                tuple(tuple(raw_matrix[row * 4 + col] for col in range(4)) for row in range(4))
            )
        else:
            # Legacy colliders may not have a snapshot; this fallback is only
            # used when the object predates cycle protection.
            world_matrix = obj.matrix_world.copy()
        obj.parent = None
        obj.matrix_world = world_matrix
        obj["rbs_follow_mode"] = "STATIC_SIMULATED_BONE"


def _restore_colliders_on_unsimulated_bones(armature):
    """Resume bone following after the rigid-body drivers have been removed."""
    for obj in bpy.data.objects:
        if (
            obj.get("rbs_kind") != "COLLIDER"
            or obj.get("rbs_armature") != armature.name
            or obj.get("rbs_follow_mode") != "STATIC_SIMULATED_BONE"
        ):
            continue
        pose_bone = armature.pose.bones.get(obj.get("rbs_bone", ""))
        if pose_bone is None or _bone_has_simulation_driver(pose_bone):
            continue
        world_matrix = obj.matrix_world.copy()
        _parent_to_pose_bone_preserve_world(obj, armature, pose_bone, world_matrix)
        obj["rbs_follow_mode"] = "BONE"
        if "rbs_ik_follow_matrix" in obj:
            del obj["rbs_ik_follow_matrix"]


def _restore_ik_colliders(armature):
    """Restore bone parenting for IK colliders with animated rigid bodies."""
    ik_bones = _generated_ik_chain_bones(armature)
    if not ik_bones:
        return
    for obj in bpy.data.objects:
        if (
            obj.get("rbs_kind") != "COLLIDER"
            or obj.get("rbs_armature") != armature.name
            or obj.get("rbs_bone") not in ik_bones
            or obj.get("rbs_follow_mode") != "STATIC_IK"
        ):
            continue
        pose_bone = armature.pose.bones.get(obj.get("rbs_bone", ""))
        if pose_bone is None or _bone_has_simulation_driver(pose_bone):
            continue
        world_matrix = obj.matrix_world.copy()
        _parent_to_pose_bone_preserve_world(obj, armature, pose_bone, world_matrix)
        obj["rbs_follow_mode"] = "BONE"
        if "rbs_ik_follow_matrix" in obj:
            del obj["rbs_ik_follow_matrix"]
        if obj.rigid_body is not None:
            obj.rigid_body.kinematic = True


def _freeze_helpers_on_ik_chain(armature, bone_names):
    """Detach IK-chain helpers that would feed a dependency cycle."""
    bone_names = set(bone_names)
    for obj in bpy.data.objects:
        if (
            not obj.get("rbs_generated")
            or obj.get("rbs_armature") != armature.name
            or obj.get("rbs_kind") != "ANCHOR"
            or obj.parent != armature
            or obj.parent_type != "BONE"
            or obj.parent_bone not in bone_names
        ):
            continue
        world_matrix = obj.matrix_world.copy()
        obj.parent = None
        obj.matrix_world = world_matrix
        obj["rbs_follow_mode"] = "STATIC_IK"
        pose_bone = armature.pose.bones.get(obj.get("rbs_bone", ""))
        if pose_bone is not None:
            bone_world = armature.matrix_world @ pose_bone.matrix
            follow_matrix = bone_world.inverted() @ world_matrix
            obj["rbs_ik_follow_matrix"] = [
                float(value) for row in follow_matrix for value in row
            ]
        _STATIC_IK_HELPER_NAMES.add(obj.name)


def _update_static_ik_helpers(_scene, _depsgraph, allow_during_bake=False):
    """Follow IK bones imperatively without creating a dependency cycle."""
    global _UPDATING_STATIC_IK
    if _UPDATING_STATIC_IK:
        return
    if not _on_main_thread():
        # Writing matrix_world from the bake thread corrupts the dependency
        # graph; see _on_main_thread.
        return
    if not allow_during_bake and _rigid_body_cache_is_baking(_scene):
        # Writing matrix_world from a bake job thread corrupts the dependency
        # graph; the helpers resync on the next normal frame instead.  The
        # build-in bake path passes allow_during_bake because it is known to run
        # on the main thread.
        return
    if not _STATIC_IK_HELPER_NAMES:
        return
    _UPDATING_STATIC_IK = True
    try:
        for name in tuple(_STATIC_IK_HELPER_NAMES):
            obj = bpy.data.objects.get(name)
            if obj is None:
                _STATIC_IK_HELPER_NAMES.discard(name)
                continue
            if obj.get("rbs_follow_mode") != "STATIC_IK":
                _STATIC_IK_HELPER_NAMES.discard(name)
                continue
            armature = bpy.data.objects.get(obj.get("rbs_armature", ""))
            pose_bone = (
                armature.pose.bones.get(obj.get("rbs_bone", ""))
                if armature is not None and armature.type == "ARMATURE"
                else None
            )
            raw = obj.get("rbs_ik_follow_matrix")
            if pose_bone is None or raw is None or len(raw) != 16:
                continue
            follow_matrix = Matrix(
                tuple(tuple(float(raw[row * 4 + col]) for col in range(4)) for row in range(4))
            )
            target_matrix = (armature.matrix_world @ pose_bone.matrix) @ follow_matrix
            if _matrices_differ(obj.matrix_world, target_matrix):
                obj.matrix_world = target_matrix
    finally:
        _UPDATING_STATIC_IK = False


def _restore_helpers_after_ik(armature):
    """Resume bone following for helpers after generated IK is removed."""
    for obj in bpy.data.objects:
        if (
            not obj.get("rbs_generated")
            or obj.get("rbs_armature") != armature.name
            or obj.get("rbs_follow_mode") != "STATIC_IK"
        ):
            continue
        pose_bone = armature.pose.bones.get(obj.get("rbs_bone", ""))
        if pose_bone is None or _bone_has_simulation_driver(pose_bone):
            continue
        world_matrix = obj.matrix_world.copy()
        _parent_to_pose_bone_preserve_world(obj, armature, pose_bone, world_matrix)
        obj["rbs_follow_mode"] = "BONE"
        _STATIC_IK_HELPER_NAMES.discard(obj.name)


def _generated_ik_chain_bones(armature):
    """Return bones participating in generated IK constraints on an armature."""
    result = set()
    for pose_bone in armature.pose.bones:
        for constraint in pose_bone.constraints:
            if constraint.type != "IK" or not constraint.name.startswith(f"{PREFIX}IK_"):
                continue
            result.add(pose_bone.name)
            current = pose_bone.parent
            for _index in range(max(constraint.chain_count - 1, 0)):
                if current is None:
                    break
                result.add(current.name)
                current = current.parent
    return result


def _make_body_proxy(
    armature,
    pose_bone,
    radius,
    length_scale,
    collection,
    mask,
    mass,
    lin_damp,
    ang_damp,
    initial_world_matrix=None,
):
    head, tail, _delta, full_length = _bone_points(armature, pose_bone)
    proxy_length = max(full_length * min(max(length_scale, 0.1), 1.0), 0.001)
    name = f"{PREFIX}BODY_{armature.name}_{pose_bone.name}"
    mesh = _make_box_mesh(name, radius, proxy_length, -proxy_length * 0.5)
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    _link_to_physics_root(obj)
    obj.rotation_mode = "QUATERNION"
    if initial_world_matrix is None:
        obj.rotation_quaternion = _bone_world_rotation(armature, pose_bone)
        obj.location = (head + tail) * 0.5
        bpy.context.view_layer.update()
        initial_world_matrix = obj.matrix_world.copy()
    else:
        initial_world_matrix = initial_world_matrix.copy()
        obj.matrix_world = initial_world_matrix
    # ``rigidbody.object_add`` evaluates the dependency graph immediately.
    # If the armature has keyed motion, that refresh can replace the freshly
    # assigned transform with a later evaluated pose before the chain is
    # finished.  Keep the exact pose sampled above and restore it after the
    # operator returns so the simulation starts where the bone is visible.
    rb = _add_rigidbody(obj, "ACTIVE")
    # Hold the body kinematic while the rest of this chain is assembled. The
    # rigid-body operator may evaluate a keyed armature during construction;
    # releasing it only after constraints and all initial transforms exist
    # prevents that transient evaluation from becoming the simulation state.
    rb.kinematic = True
    obj.matrix_world = initial_world_matrix
    bpy.context.view_layer.update()
    rb.collision_shape = "BOX"
    rb.mass = mass
    rb.linear_damping = lin_damp
    rb.angular_damping = ang_damp
    _configure_collision_contact(rb, radius)
    _set_mask(rb, mask)
    obj["rbs_generated"] = True
    obj["rbs_kind"] = "BODY"
    obj["rbs_armature"] = armature.name
    obj["rbs_bone"] = pose_bone.name
    obj["rbs_radius"] = float(radius)
    obj["rbs_length_scale"] = length_scale
    obj["rbs_full_length"] = full_length
    # Per-bone collision layers are intentionally not used.  Keep the legacy
    # property at -1 so callers can distinguish the shared mask from old
    # files that allocated a unique bit to each bone.
    obj["rbs_collision_bit"] = RBS_COLLISION_BIT
    # Record the layers this proxy was created with, so a later non-forcing
    # normalization can tell it apart from a proxy that predates the setting.
    obj["rbs_collision_layers"] = [bool(value) for value in mask]
    return obj


def _migrate_body_limit_distance_constraints(armature_name=None, distance=None):
    """Migrate old object-level limits to native MMD-style joints.

    A generated BODY -> visible pose-bone LIMIT_DISTANCE edge is cyclic once
    that pose bone receives the rigid-body driver. Remove only generated
    legacy objects; user constraints and user armatures are left untouched.
    """
    for body in bpy.data.objects:
        if (
            body.get("rbs_kind") != "BODY"
            or body.rigid_body is None
            or not body.get("rbs_generated")
            or (
                armature_name is not None
                and body.get("rbs_armature") != armature_name
            )
        ):
            continue
        for constraint in list(body.constraints):
            if (
                constraint.type == "LIMIT_DISTANCE"
                and constraint.name.startswith(BODY_LIMIT_DISTANCE_PREFIX)
            ):
                body.constraints.remove(constraint)
    legacy_helpers = [
        obj for obj in bpy.data.objects
        if obj.get("rbs_generated")
        and (
            obj.get("rbs_kind") == "LIMIT_TARGET"
            or (
                obj.get("rbs_kind") == "CONSTRAINT"
                and obj.get("rbs_limit_constraint")
            )
        )
        and (
            armature_name is None
            or obj.get("rbs_armature") == armature_name
        )
    ]
    for obj in legacy_helpers:
        _remove_object_and_orphan_data(obj)
    # Delete only reference armatures generated by this add-on. An imported
    # second armature without this marker is never touched.
    references = [
        obj for obj in bpy.data.objects
        if obj.type == "ARMATURE"
        and obj.get("rbs_reference_for")
        and (
            armature_name is None
            or obj.get("rbs_reference_for") == armature_name
        )
    ]
    for obj in references:
        _remove_object_and_orphan_data(obj)


def _make_body_driver_targets(proxy, armature, pose_bone, full_length, collection):
    """Create hidden head/tail targets for driving a bone from a centered body."""
    targets = []
    for suffix, local_y in (("HEAD", -full_length * 0.5), ("TAIL", full_length * 0.5)):
        target = bpy.data.objects.new(
            f"{PREFIX}DRIVER_{armature.name}_{pose_bone.name}_{suffix}", None
        )
        collection.objects.link(target)
        _link_to_physics_root(target)
        target.parent = proxy
        target.location = (0.0, local_y, 0.0)
        target["rbs_generated"] = True
        target["rbs_kind"] = "DRIVER"
        target["rbs_armature"] = armature.name
        target["rbs_bone"] = pose_bone.name
        _set_display_visibility(target, False)
        targets.append(target)
    return targets[0], targets[1]


def _make_anchor(armature, root_bone, collection, initial_world_matrix=None):
    _head, tail, _delta, _length = _bone_points(armature, root_bone)
    name = f"{PREFIX}ANCHOR_{armature.name}_{root_bone.name}"
    # Use a tiny mesh because Blender's rigidbody.object_add operator does not
    # accept Empty objects as rigid-body participants in all 4.x contexts.
    anchor = bpy.data.objects.new(name, _make_box_mesh(name, 0.04, 0.08))
    collection.objects.link(anchor)
    _link_to_physics_root(anchor)
    # The first dynamic child starts at the root bone tail. Placing the
    # kinematic anchor at the root head creates an initial spring offset and
    # makes the chain jump as soon as rigid-body evaluation starts.
    anchor.matrix_world.translation = tail
    # MMD-style root: the passive endpoint follows the *upstream* animation
    # bone, never the root pose bone that will DAMPED_TRACK the first BODY.
    # Do not parent the rigid-body object to that bone. Blender 5.2 evaluates
    # a bone-parented passive/kinematic body as a static Bullet transform, so
    # the visible object moves while the solver still sees the old position.
    # The follow relation is stored and applied imperatively by
    # ``_update_dynamic_root_anchors`` instead.
    upstream = root_bone.parent
    anchor.parent = None
    anchor.parent_type = "OBJECT"
    anchor.parent_bone = ""
    if initial_world_matrix is not None:
        initial_world_matrix = initial_world_matrix.copy()
        anchor.matrix_world = initial_world_matrix
    else:
        bpy.context.view_layer.update()
        anchor.matrix_world = Matrix.Identity(4)
        anchor.matrix_world.translation = tail
        initial_world_matrix = anchor.matrix_world.copy()
    rb = _add_rigidbody(anchor, "PASSIVE")
    anchor.matrix_world = initial_world_matrix
    bpy.context.view_layer.update()
    rb.kinematic = True
    _set_mask(rb, NO_BITS)
    _set_display_visibility(anchor, False)
    anchor["rbs_generated"] = True
    anchor["rbs_kind"] = "ANCHOR"
    anchor["rbs_armature"] = armature.name
    anchor["rbs_bone"] = root_bone.name
    if upstream is not None and not _bone_has_simulation_driver(upstream):
        follow_base = armature.matrix_world @ upstream.matrix
        follow_bone_name = upstream.name
    else:
        # A root whose parent is already simulated cannot safely be read by a
        # physics object. Follow only the armature object transform in that
        # case, avoiding a second dependency edge into the simulated pose.
        follow_base = armature.matrix_world.copy()
        follow_bone_name = ""
    anchor["rbs_follow_mode"] = "DYNAMIC_ROOT"
    anchor["rbs_follow_bone"] = follow_bone_name
    anchor["rbs_root_follow_matrix"] = _flatten_matrix(
        follow_base.inverted() @ initial_world_matrix
    )
    return anchor


def _apply_constraint_angle_limits(constraint_obj, enabled, swing_rad, twist_rad):
    """Apply Bullet-safe angular swing (X/Z) and twist (Y) limits on a joint."""
    con = getattr(constraint_obj, "rigid_body_constraint", None)
    if con is None:
        return
    swing, twist = _clamp_swing_twist_rad(swing_rad, twist_rad)
    flag = bool(enabled)
    con.use_limit_ang_x = flag
    con.use_limit_ang_z = flag
    con.use_limit_ang_y = flag
    if flag:
        con.limit_ang_x_lower = -swing
        con.limit_ang_x_upper = swing
        con.limit_ang_z_lower = -swing
        con.limit_ang_z_upper = swing
        con.limit_ang_y_lower = -twist
        con.limit_ang_y_upper = twist
    constraint_obj["rbs_use_angle_limit"] = flag
    constraint_obj["rbs_max_swing_rad"] = swing
    constraint_obj["rbs_max_twist_rad"] = twist


def _make_constraint(
    name,
    object1,
    object2,
    location,
    collection,
    stiffness,
    damping,
    disable_collisions=True,
    max_distance=None,
    rotation_quaternion=None,
    use_angle_limit=False,
    max_swing_rad=None,
    max_twist_rad=None,
    ang_stiffness=None,
    ang_damping=None,
    is_root_joint=False,
):
    # Share one tiny mesh across every joint helper instead of allocating a
    # separate Mesh datablock per bone junction.
    empty = bpy.data.objects.new(name, _shared_constraint_mesh())
    empty.rotation_mode = "QUATERNION"
    empty.location = location
    aligned = rotation_quaternion is not None
    rot_q = rotation_quaternion.normalized() if aligned else Quaternion((1.0, 0.0, 0.0, 0.0))
    empty.rotation_quaternion = rot_q
    collection.objects.link(empty)
    _link_to_physics_root(empty)
    # Constraint helpers use a rigid-body *constraint*, not a rigid-body object.
    _activate(empty)
    bpy.ops.rigidbody.constraint_add()
    if empty.rigid_body is not None:
        bpy.ops.rigidbody.object_remove()
    # Restore requested world pivot and local bone-aligned orientation after
    # constraint_add (which can reset the transform to the 3D cursor).
    empty.location = location
    empty.rotation_mode = "QUATERNION"
    empty.rotation_quaternion = rot_q
    bpy.context.view_layer.update()
    con = empty.rigid_body_constraint
    con.type = "GENERIC_SPRING"
    con.object1 = object1
    con.object2 = object2
    con.disable_collisions = disable_collisions
    lin_stiff = max(float(stiffness), 0.0)
    lin_damp = max(float(damping), 0.0)
    a_stiff = lin_stiff if ang_stiffness is None else max(float(ang_stiffness), 0.0)
    a_damp = lin_damp if ang_damping is None else max(float(ang_damping), 0.0)
    for axis in "xyz":
        setattr(con, f"use_spring_{axis}", True)
        setattr(con, f"spring_stiffness_{axis}", lin_stiff)
        setattr(con, f"spring_damping_{axis}", lin_damp)
    use_ang_spring = a_stiff > 1e-6 or a_damp > 1e-6
    for axis in "xyz":
        setattr(con, f"use_spring_ang_{axis}", use_ang_spring)
        setattr(con, f"spring_stiffness_ang_{axis}", a_stiff)
        setattr(con, f"spring_damping_ang_{axis}", a_damp)
    if max_distance is not None:
        distance = max(float(max_distance), 0.0)
        for axis in "xyz":
            setattr(con, f"use_limit_lin_{axis}", True)
            setattr(con, f"limit_lin_{axis}_lower", -distance)
            setattr(con, f"limit_lin_{axis}_upper", distance)
        empty["rbs_max_distance"] = distance
        empty["rbs_joint_limit"] = True
    swing_val = math.radians(45.0) if max_swing_rad is None else max_swing_rad
    twist_val = math.radians(15.0) if max_twist_rad is None else max_twist_rad
    _apply_constraint_angle_limits(empty, use_angle_limit, swing_val, twist_val)
    _set_display_visibility(empty, False)
    empty["rbs_generated"] = True
    empty["rbs_kind"] = "CONSTRAINT"
    empty["rbs_armature"] = object1.get("rbs_armature", "")
    empty["rbs_joint_aligned"] = aligned
    empty["rbs_is_root_joint"] = bool(is_root_joint)
    return empty


def _find_body_proxy(armature, bone_name):
    """Return the generated rigid-body proxy for one armature bone."""
    for obj in bpy.data.objects:
        if (
            obj.get("rbs_generated")
            and obj.get("rbs_kind") == "BODY"
            and obj.get("rbs_armature") == armature.name
            and obj.get("rbs_bone") == bone_name
            and obj.rigid_body is not None
        ):
            return obj
    return None


def _first_child_body_proxy(armature, pose_bone):
    """Return the proxy for the selected bone's first child, if it exists."""
    children = list(getattr(pose_bone, "children", ()) or ())
    if not children:
        return None, None
    child = children[0]
    return child, _find_body_proxy(armature, child.name)


def _ensure_damped_follow_constraint(armature, pose_bone, target, strength, overwrite=False, chain_id=""):
    """Create or update a DAMPED_TRACK to a child body proxy.

    The target is deliberately the first child rigid-body object. Existing
    generated constraints are reused so repeated presses do not stack them.
    """
    if pose_bone is None or target is None:
        return None, False
    damped = [constraint for constraint in pose_bone.constraints if constraint.type == "DAMPED_TRACK"]
    generated = next(
        (item for item in damped if item.name.startswith(DAMPED_FOLLOW_PREFIX)),
        None,
    )
    muted_existing = next(
        (
            item for item in damped
            if item.mute
            and getattr(item, "target", None) is not None
            and item.target.get("rbs_generated")
            and item.target.get("rbs_kind") in {"BODY", "ROOT_FOLLOW"}
            and item.target.get("rbs_armature") == armature.name
        ),
        None,
    )
    # A hidden/muted constraint already targeting an RBS BODY is reusable.
    # Unrelated user constraints are left untouched.
    if generated is None:
        generated = muted_existing
    # Automatic chain creation does not retarget an unrelated active user
    # constraint. It creates a separate chain-owned constraint in that case;
    # an already hidden/muted one is reused above. The explicit panel action
    # may intentionally reuse the first existing constraint.
    if generated is None and damped and overwrite:
        generated = damped[0]
    constraint = generated
    created = constraint is None
    if created:
        constraint = pose_bone.constraints.new("DAMPED_TRACK")
        constraint.name = f"{DAMPED_FOLLOW_PREFIX}{pose_bone.name}"
    constraint.target = target
    constraint.mute = False
    constraint.track_axis = "TRACK_Y"
    # Blender constraints do not support custom ID properties. Use the stable
    # generated name plus the target body's chain metadata for ownership.
    if not constraint.name.startswith(DAMPED_FOLLOW_PREFIX):
        constraint.name = f"{DAMPED_FOLLOW_PREFIX}{pose_bone.name}"
    constraint.target_space = "WORLD"
    constraint.owner_space = "WORLD"
    if created or overwrite:
        constraint.influence = max(0.0, min(float(strength), 1.0))
    return constraint, created


def _bone_connected_to_parent_rest(pose_bone):
    """Return True when ``pose_bone`` head rests on its parent bone tail."""
    parent = getattr(pose_bone, "parent", None)
    if parent is None:
        return False
    if bool(getattr(pose_bone.bone, "use_connect", False)):
        return True
    try:
        return (pose_bone.bone.head_local - parent.bone.tail_local).length < 1e-4
    except (AttributeError, TypeError):
        return False


def _apply_pose_angle_clamp(
    armature,
    pose_bone,
    enabled,
    swing_rad,
    twist_rad,
    keep_connected=False,
    head_target=None,
):
    """Add/update/remove hard local LIMIT_ROTATION clamp and anti-detachment hook."""
    if pose_bone is None:
        return None
    for old in list(pose_bone.constraints):
        if old.name == SIMULATION_LIMIT_ROTATION_NAME:
            pose_bone.constraints.remove(old)

    loc_con = pose_bone.constraints.get(f"{PREFIX}SIMULATION_LOCATION")
    flag = bool(enabled)
    swing, twist = _clamp_swing_twist_rad(swing_rad, twist_rad)
    limit = None
    if flag:
        limit = pose_bone.constraints.new("LIMIT_ROTATION")
        limit.name = SIMULATION_LIMIT_ROTATION_NAME
        limit.owner_space = "LOCAL"
        if hasattr(limit, "euler_order"):
            limit.euler_order = "XYZ"
        limit.use_transform_limit = False
        limit.use_limit_x = True
        limit.use_limit_y = True
        limit.use_limit_z = True
        limit.min_x = -swing
        limit.max_x = swing
        limit.min_z = -swing
        limit.max_z = swing
        limit.min_y = -twist
        limit.max_y = twist
        limit.influence = 1.0
        if (
            loc_con is not None
            and keep_connected
            and armature is not None
            and _bone_connected_to_parent_rest(pose_bone)
        ):
            loc_con.target = armature
            loc_con.subtarget = pose_bone.parent.name
            loc_con.head_tail = 1.0
    else:
        if loc_con is not None and head_target is not None:
            loc_con.target = head_target
            loc_con.subtarget = ""
            loc_con.head_tail = 0.0
    return limit


def _add_pose_driver(
    pose_bone,
    head_target,
    tail_target,
    armature=None,
    use_pose_angle_clamp=False,
    max_swing_rad=None,
    max_twist_rad=None,
    keep_connected=False,
):
    for old in list(pose_bone.constraints):
        # Keep the IK module independent from rigid-body regeneration.
        if old.name.startswith(f"{PREFIX}SIMULATION"):
            pose_bone.constraints.remove(old)
    location = pose_bone.constraints.new("COPY_LOCATION")
    location.name = f"{PREFIX}SIMULATION_LOCATION"
    location.target = head_target
    location.target_space = "WORLD"
    location.owner_space = "WORLD"
    location.influence = 1.0
    rotation = pose_bone.constraints.new("DAMPED_TRACK")
    rotation.name = f"{PREFIX}SIMULATION_ROTATION"
    rotation.target = tail_target
    rotation.target_space = "WORLD"
    rotation.owner_space = "WORLD"
    rotation.track_axis = "TRACK_Y"
    rotation.influence = 1.0
    if use_pose_angle_clamp:
        swing_val = math.radians(45.0) if max_swing_rad is None else max_swing_rad
        twist_val = math.radians(15.0) if max_twist_rad is None else max_twist_rad
        _apply_pose_angle_clamp(
            armature,
            pose_bone,
            True,
            swing_val,
            twist_val,
            keep_connected=keep_connected,
            head_target=head_target,
        )
    return location


CHAIN_OBJECT_KINDS = frozenset(
    {"BODY", "ANCHOR", "CONSTRAINT", "DRIVER", "LIMIT_TARGET", "ROOT_FOLLOW"}
)


def _chain_id(armature, root_bone, chain):
    """Return a stable id for one generated chain.

    The id is stored on every proxy created for the chain.  It lets a rebuild
    replace only the selected chain while leaving unrelated chains intact.
    """
    names = ",".join(pb.name for pb in chain)
    return f"{armature.name}|{root_bone.name}|{names}"


def _remove_chain_damped_follow(armature, chain_id="", bone_names=()):
    """Remove only RBS damped-follow constraints belonging to a chain."""
    names = set(bone_names)
    removed = 0
    for pose_bone in armature.pose.bones:
        for constraint in list(pose_bone.constraints):
            if constraint.type != "DAMPED_TRACK":
                continue
            if not constraint.name.startswith(DAMPED_FOLLOW_PREFIX):
                continue
            target = getattr(constraint, "target", None)
            tagged_chain = str(target.get("rbs_chain_id", "")) if target is not None else ""
            tagged_arm = str(target.get("rbs_armature", armature.name)) if target is not None else armature.name
            tagged_bone = pose_bone.name
            if tagged_arm != armature.name:
                continue
            if chain_id and tagged_chain and tagged_chain != chain_id:
                continue
            if names and tagged_bone not in names:
                continue
            pose_bone.constraints.remove(constraint)
            removed += 1
    return removed


def _remove_chain_for_build(armature, chain, root_bone):
    """Remove generated proxies that overlap the chain being rebuilt.

    A chain may now be rebuilt from a different root (any selected bone), so
    every existing chain that shares a bone with the new one is removed as a
    whole.  Removing only the overlapping objects would leave the rest of the
    old chain behind with an anchor and a damped follow pointing at nothing.

    Older files may not have ``rbs_chain_id`` metadata, so the fallback uses
    the generated object's bone metadata.  Objects for other bones remain in
    place and continue simulating.
    """
    bone_names = {pb.name for pb in chain}
    root_name = root_bone.name
    chain_prefix = f"{armature.name}|{root_name}|"

    # First pass: which existing chains does this build replace?
    replaced_chain_ids = set()
    for obj in bpy.data.objects:
        if (
            not obj.get("rbs_generated")
            or obj.get("rbs_armature") != armature.name
            or obj.get("rbs_kind") not in CHAIN_OBJECT_KINDS
        ):
            continue
        chain_id = str(obj.get("rbs_chain_id", ""))
        if not chain_id:
            continue
        # A rebuild with the same root may use a different selected length, so
        # the prior complete chain is replaced even outside the new selection.
        if chain_id.startswith(chain_prefix):
            replaced_chain_ids.add(chain_id)
            continue
        # A different root: the old chain contains bones of the new chain, or it
        # already owns the bone this build uses as its root (which would leave a
        # body and an anchor on the same bone).  Either way it is superseded and
        # must not be left half deleted.
        bone = obj.get("rbs_bone")
        if bone in bone_names or bone == root_name:
            replaced_chain_ids.add(chain_id)

    # The superseded chain's own damped follow has to go before its target
    # objects are removed, otherwise the constraint is left with an empty
    # target.  A same-root rebuild keeps it so the existing constraint is reused.
    for chain_id in replaced_chain_ids:
        if not chain_id.startswith(chain_prefix):
            _remove_chain_damped_follow(armature, chain_id=chain_id)

    candidates = []
    for obj in bpy.data.objects:
        if (
            not obj.get("rbs_generated")
            or obj.get("rbs_armature") != armature.name
            or obj.get("rbs_kind") not in CHAIN_OBJECT_KINDS
        ):
            continue
        if str(obj.get("rbs_chain_id", "")) in replaced_chain_ids:
            candidates.append(obj)
            continue
        kind = obj.get("rbs_kind")
        if kind == "ANCHOR":
            overlaps = obj.get("rbs_bone") == root_name
        elif kind in {"BODY", "DRIVER", "LIMIT_TARGET"}:
            overlaps = obj.get("rbs_bone") in bone_names
        else:
            overlaps = False
        if overlaps:
            candidates.append(obj)

    # Constraints do not carry a bone name.  Remove constraints attached to
    # an overlapping body/anchor, including old files without chain metadata.
    candidate_set = set(candidates)
    for obj in bpy.data.objects:
        if (
            obj.get("rbs_generated")
            and obj.get("rbs_armature") == armature.name
            and obj.get("rbs_kind") == "CONSTRAINT"
        ):
            rbcon = obj.rigid_body_constraint
            if rbcon and (rbcon.object1 in candidate_set or rbcon.object2 in candidate_set):
                candidates.append(obj)

    affected_bones = set(bone_names)
    for pb in armature.pose.bones:
        if pb.name in affected_bones:
            continue
        for con in pb.constraints:
            if con.name.startswith(f"{PREFIX}SIMULATION") and getattr(con, "target", None) in candidate_set:
                affected_bones.add(pb.name)
                break
    # Clean up any distance-limit groups whose endpoints or bones are being replaced.
    stale_dist_ids = set()
    candidate_names = {obj.name for obj in candidate_set}
    for obj in bpy.data.objects:
        if (
            obj.get("rbs_generated")
            and obj.get("rbs_armature") == armature.name
            and obj.get("rbs_kind") == "DISTANCE_CONSTRAINT"
            and obj.get("rbs_dist_role") == "SLIDER_LIMIT"
        ):
            did = str(obj.get("rbs_dist_id", "") or "")
            if not did:
                continue
            ba = str(obj.get("rbs_bone_a", "") or "")
            bb = str(obj.get("rbs_bone_b", "") or "")
            ea = str(obj.get("rbs_endpoint_a", "") or "")
            eb = str(obj.get("rbs_endpoint_b", "") or "")
            rbcon = obj.rigid_body_constraint
            if (
                ba in affected_bones
                or bb in affected_bones
                or ea in candidate_names
                or eb in candidate_names
                or (rbcon and (rbcon.object1 in candidate_set or rbcon.object2 in candidate_set))
            ):
                stale_dist_ids.add(did)
    if stale_dist_ids:
        for obj in bpy.data.objects:
            if (
                obj.get("rbs_generated")
                and obj.get("rbs_armature") == armature.name
                and obj.get("rbs_kind") in DISTANCE_OBJECT_KINDS
                and str(obj.get("rbs_dist_id", "") or "") in stale_dist_ids
            ):
                candidates.append(obj)
    for pb in armature.pose.bones:
        if pb.name not in affected_bones:
            continue
        for con in list(pb.constraints):
            if con.name.startswith(f"{PREFIX}SIMULATION"):
                pb.constraints.remove(con)
    # Keep the chain-owned root DAMPED_TRACK while rebuilding. Its target is
    # replaced below, which lets a hidden constraint be reused instead of
    # creating a second one. Explicit delete operators remove it separately.
    for obj in set(candidates):
        _remove_object_and_orphan_data(obj)
    _cleanup_unused_shared_constraint_mesh()
    _invalidate_ui_cache()


def _remove_generated(armature_name=None, object_kinds=None, constraint_prefixes=()):
    """Remove selected generated objects and pose constraints in object mode."""
    for arm in [o for o in bpy.data.objects if o.type == "ARMATURE"]:
        if armature_name and arm.name != armature_name:
            continue
        for pb in arm.pose.bones:
            for con in list(pb.constraints):
                if any(con.name.startswith(prefix) for prefix in constraint_prefixes):
                    pb.constraints.remove(con)
    for obj in list(bpy.data.objects):
        if not obj.get("rbs_generated"):
            continue
        if armature_name and obj.get("rbs_armature") != armature_name:
            continue
        if object_kinds is not None and obj.get("rbs_kind") not in object_kinds:
            continue
        _remove_object_and_orphan_data(obj)
    _cleanup_unused_shared_constraint_mesh()
    _invalidate_ui_cache()
    # Remove empty generated collections only when clearing everything.
    if armature_name is None:
        for name in (ROOT_COLLECTION, BODIES_COLLECTION, COLLIDERS_COLLECTION):
            coll = bpy.data.collections.get(name)
            if coll is not None and not coll.objects:
                bpy.data.collections.remove(coll)


def _selected_bone_names_in_armature(armature):
    """PoseBone.select remains readable outside Pose Mode in Blender 5.2."""
    pose = getattr(armature, "pose", None)
    return [bone.name for bone in pose.bones if bone.select] if pose else []


def _current_selected_bone_name(context, armature):
    """Return the active selected pose bone name for a targeted delete.

    The panel is also available outside Pose mode, so fall back to the active
    or uniquely selected armature bone when no pose-bone context exists.
    """
    if context.object is not armature:
        return None
    pose_bone = getattr(context, "active_pose_bone", None)
    if pose_bone is not None:
        selected = context.selected_pose_bones or []
        if not selected or pose_bone in selected:
            return pose_bone.name
    selected_names = _selected_bone_names_in_armature(armature)
    active = getattr(armature.data.bones, "active", None)
    active_name = getattr(active, "name", None)
    if active_name:
        active_pose = armature.pose.bones.get(active_name)
        if active_pose is not None and active_pose.select:
            return active_name
    return selected_names[0] if len(selected_names) == 1 else None


def _selected_bone_names(context, armature):
    """Return all selected bone names for targeted per-bone operations.

    Pose-bone selection must be read before an operator changes mode.  The
    armature fallback keeps the targeted delete usable when the panel is drawn
    outside Pose mode when context.selected_pose_bones is empty.
    """
    if context.object is not armature:
        return []

    selected_pose = getattr(context, "selected_pose_bones", None) or []
    names = [pose_bone.name for pose_bone in selected_pose]
    if names:
        return names

    names = _selected_bone_names_in_armature(armature)
    if names:
        return names

    active_name = _current_selected_bone_name(context, armature)
    return [active_name] if active_name else []


def _remove_selected_chain_generated(armature, bone_name):
    """Remove only chain proxies and simulation binding for one bone."""
    candidates = {
        obj for obj in bpy.data.objects
        if obj.get("rbs_generated")
        and obj.get("rbs_armature") == armature.name
        and obj.get("rbs_kind") in CHAIN_OBJECT_KINDS
        and obj.get("rbs_bone") == bone_name
    }
    # A constraint has no bone metadata; follow its linked body or anchor.
    for obj in bpy.data.objects:
        if (
            obj.get("rbs_generated")
            and obj.get("rbs_armature") == armature.name
            and obj.get("rbs_kind") == "CONSTRAINT"
            and obj.rigid_body_constraint is not None
            and (
                obj.rigid_body_constraint.object1 in candidates
                or obj.rigid_body_constraint.object2 in candidates
            )
        ):
            candidates.add(obj)

    affected = {bone_name}
    # Remove any distance-limit groups referencing this bone.
    stale_dist_ids = set()
    for obj in bpy.data.objects:
        if (
            obj.get("rbs_generated")
            and obj.get("rbs_armature") == armature.name
            and obj.get("rbs_kind") == "DISTANCE_CONSTRAINT"
            and obj.get("rbs_dist_role") == "SLIDER_LIMIT"
        ):
            if obj.get("rbs_bone_a") == bone_name or obj.get("rbs_bone_b") == bone_name:
                did = str(obj.get("rbs_dist_id", "") or "")
                if did:
                    stale_dist_ids.add(did)
    if stale_dist_ids:
        for obj in bpy.data.objects:
            if (
                obj.get("rbs_generated")
                and obj.get("rbs_armature") == armature.name
                and obj.get("rbs_kind") in DISTANCE_OBJECT_KINDS
                and str(obj.get("rbs_dist_id", "") or "") in stale_dist_ids
            ):
                candidates.add(obj)
    for pose_bone in armature.pose.bones:
        if pose_bone.name in affected:
            continue
        for constraint in pose_bone.constraints:
            if constraint.name.startswith(f"{PREFIX}SIMULATION") and getattr(constraint, "target", None) in candidates:
                affected.add(pose_bone.name)
                break
    for pose_bone in armature.pose.bones:
        if pose_bone.name not in affected:
            continue
        for constraint in list(pose_bone.constraints):
            if constraint.name.startswith(f"{PREFIX}SIMULATION"):
                pose_bone.constraints.remove(constraint)
    for obj in candidates:
        _remove_object_and_orphan_data(obj)
    _cleanup_unused_shared_constraint_mesh()
    _restore_colliders_on_unsimulated_bones(armature)
    _invalidate_ui_cache()
    return len(candidates)


def _remove_selected_colliders(armature, bone_name):
    """Remove generated passive colliders attached to one bone."""
    candidates = [
        obj for obj in bpy.data.objects
        if obj.get("rbs_generated")
        and obj.get("rbs_armature") == armature.name
        and obj.get("rbs_kind") == "COLLIDER"
        and obj.get("rbs_bone") == bone_name
    ]
    for obj in candidates:
        _remove_object_and_orphan_data(obj)
    _invalidate_ui_cache()
    return len(candidates)


def _ik_chain_bone_names(owner, constraint):
    """Return the bones covered by one IK constraint, including its target.

    ``owner`` is the pose bone that holds the constraint, so the solved chain
    can be walked upwards from it without a second collection lookup.
    """
    names = set()
    subtarget = str(getattr(constraint, "subtarget", "") or "")
    if subtarget:
        names.add(subtarget)
    if owner is None:
        return names
    names.add(owner.name)
    current = owner.parent
    for _index in range(max(constraint.chain_count - 1, 0)):
        if current is None:
            break
        names.add(current.name)
        current = current.parent
    return names


def _remove_ik_generated_for_bone(armature, bone_name):
    """Remove the IK solver generated for one selected bone.

    The selected bone may be the IK control (target), the bone that owns the IK
    constraint, or any bone inside the solved chain.  Only constraints created
    by this add-on are removed, and generated control bones are deleted while
    user-authored ``.ik`` bones are preserved.
    """
    removed_constraints = 0
    target_names = set()
    for pose_bone in armature.pose.bones:
        for constraint in list(pose_bone.constraints):
            if constraint.type != "IK" or not constraint.name.startswith(f"{PREFIX}IK_"):
                continue
            chain_names = _ik_chain_bone_names(pose_bone, constraint)
            if bone_name not in chain_names:
                continue
            # Read the target before removing the constraint; the Python
            # reference is invalidated as soon as the constraint is deleted.
            subtarget = str(getattr(constraint, "subtarget", "") or "")
            is_owner = pose_bone.name == bone_name
            pose_bone.constraints.remove(constraint)
            removed_constraints += 1
            if not subtarget:
                continue
            target_bone = armature.data.bones.get(subtarget)
            if target_bone is not None and target_bone.get("rbs_ik_generated"):
                target_names.add(subtarget)
            elif is_owner:
                target_names.add(subtarget)

    if not removed_constraints and not target_names:
        return 0

    # Remove generated control bones that are no longer referenced by any
    # add-on IK constraint, while keeping user-authored ``.ik`` bones intact.
    still_referenced = {
        str(getattr(constraint, "subtarget", ""))
        for pose_bone in armature.pose.bones
        for constraint in pose_bone.constraints
        if constraint.type == "IK" and constraint.name.startswith(f"{PREFIX}IK_")
    }
    remove_names = {
        name for name in target_names
        if name
        and name not in still_referenced
        and (armature.data.bones.get(name) is not None)
        and armature.data.bones[name].get("rbs_ik_generated")
    }

    old_mode = armature.mode
    if remove_names and old_mode != "EDIT":
        bpy.ops.object.mode_set(mode="EDIT")
    for name in remove_names:
        edit_bone = armature.data.edit_bones.get(name)
        if edit_bone is not None:
            armature.data.edit_bones.remove(edit_bone)
    if remove_names and old_mode != "EDIT":
        bpy.ops.object.mode_set(mode=old_mode)

    for obj in list(bpy.data.objects):
        if (
            obj.get("rbs_generated")
            and obj.get("rbs_armature") == armature.name
            and obj.get("rbs_kind") == "IK_SHAPE"
            and obj.get("rbs_bone") in remove_names
        ):
            _remove_object_and_orphan_data(obj)
    _restore_helpers_after_ik(armature)
    _invalidate_ui_cache()
    return len(remove_names) + removed_constraints


def _remove_ik_generated(armature):
    """Remove only generated IK constraints, target bones, and custom shapes."""
    for pb in armature.pose.bones:
        for con in list(pb.constraints):
            if con.name.startswith(f"{PREFIX}IK_"):
                pb.constraints.remove(con)

    generated_names = [
        bone.name for bone in armature.data.bones
        if bone.get("rbs_ik_generated")
    ]
    if generated_names:
        bpy.context.view_layer.objects.active = armature
        armature.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        for name in generated_names:
            edit_bone = armature.data.edit_bones.get(name)
            if edit_bone is not None:
                armature.data.edit_bones.remove(edit_bone)
        bpy.ops.object.mode_set(mode="OBJECT")

    for obj in list(bpy.data.objects):
        if (
            obj.get("rbs_generated")
            and obj.get("rbs_armature") == armature.name
            and obj.get("rbs_kind") == "IK_SHAPE"
        ):
            _remove_object_and_orphan_data(obj)
    _invalidate_ui_cache()


def _selected_chain(armature, root):
    selected = {pb.name: pb for pb in bpy.context.selected_pose_bones or []}
    if root.name not in selected:
        return []
    result = []
    for pb in selected.values():
        if pb == root:
            continue
        parent = pb.parent
        belongs = False
        while parent is not None:
            if parent == root:
                belongs = True
                break
            parent = parent.parent
        if belongs:
            result.append(pb)
    result.sort(key=lambda b: _bone_depth_from(b, root))
    return result


def _selected_chain_roots(selected_pose_bones):
    """Validate a multi-island chain selection and return its roots.

    Returns ``(roots, reason)`` where ``roots`` is ``None`` when the selection is
    not a valid multi-island selection.  Two rules apply, because either
    violation would build a rigid-body chain twice on the same bone chain and
    leave two overlapping proxies fighting each other:

    * every island must contain exactly one bone, and
    * no two islands may sit on the same bone chain.

    Islands use the same direct parent-child components as the IK island
    workflow, so a selection that spans an unselected gap counts as two islands
    and is then rejected by the second rule.
    """
    components = _selected_bone_components(selected_pose_bones)
    oversized = [component for component in components if len(component) != 1]
    if oversized:
        names = "、".join(pose_bone.name for pose_bone in oversized[0])
        return None, (
            f"{names} 位于同一个孤岛上：多孤岛模式下每个孤岛只能选择一根骨骼，"
            "请只保留每条链作为根的那一根骨骼"
        )

    roots = [component[0] for component in components]
    for index, root in enumerate(roots):
        for other in roots[index + 1:]:
            if _is_pose_descendant(root, other) or _is_pose_descendant(other, root):
                return None, (
                    f"{root.name} 与 {other.name} 位于同一条骨骼链上："
                    "同一条链只会创建一次刚体链，请为每条链只选择一根骨骼"
                )
    roots.sort(key=_pose_bone_depth)
    return roots, None


def _all_descendant_chain(root):
    """Return every descendant below *root*, ordered parent-to-child."""
    result = []
    queue = list(getattr(root, "children", ()) or ())
    while queue:
        current = queue.pop(0)
        result.append(current)
        queue.extend(getattr(current, "children", ()) or ())
    result.sort(key=lambda bone: _bone_depth_from(bone, root))
    return result


def _selected_chain_plans(armature, active_pose_bone, selected_pose_bones):
    """Return ``(plans, reason)`` for one chain build.

    ``plans`` is ``[(root, descendants), ...]``.  A chain is always built
    *downwards* from whichever bone is treated as its root: the add-on no longer
    walks up to the top of the bone chain, so a chain may start at any bone and
    the damped follow no longer has to sit on the most rootward bone.

    The original active-root plus selected-descendants workflow is still
    preserved when the selection is exactly that chain (it is also how a chain is
    trimmed).  Every other selection must provide one root bone per island; see
    :func:`_selected_chain_roots`, which reports why an invalid one is refused.
    ``reason`` carries that message so the operator can show it verbatim.
    """
    selected = list(selected_pose_bones or [])
    if active_pose_bone is None or not selected:
        return [], None

    # Preserve the original active-root plus selected-descendants workflow
    # only when the selection contains exactly that one chain.
    legacy_chain = _selected_chain(armature, active_pose_bone)
    legacy_names = {active_pose_bone.name}
    legacy_names.update(pb.name for pb in legacy_chain)
    selected_names = {pb.name for pb in selected}
    if legacy_chain and selected_names == legacy_names:
        return [(active_pose_bone, legacy_chain)], None

    roots, reason = _selected_chain_roots(selected)
    if roots is None:
        return [], reason

    plans = []
    childless = []
    for root in roots:
        chain = _all_descendant_chain(root)
        if chain:
            plans.append((root, chain))
        else:
            childless.append(root.name)
    if childless:
        return [], (
            "以下骨骼没有子骨骼，不能作为刚体链的根："
            + "、".join(childless)
            + "；请改选链条中靠上的骨骼作为根"
        )
    plans.sort(key=lambda item: _pose_bone_depth(item[0]))
    return plans, None


def _rotation_transfer_pairs(armature, active_pose_bone, selected_pose_bones):
    """Return ``(owner, source)`` pairs for rotation-transfer constraints.

    A selected chain may have either its root or its tip active.  Every
    following bone copies the preceding bone's local X rotation.  With one
    selected bone there is no chain to walk, so its immediate parent is used
    as the source; a root bone falls back to itself to keep the operation
    available on standalone root controls.
    """
    selected = {pb.name: pb for pb in selected_pose_bones}
    if active_pose_bone is None or active_pose_bone.name not in selected:
        return []
    if len(selected) == 1:
        source = active_pose_bone.parent or active_pose_bone
        return [(active_pose_bone, source)]

    ordered = _selected_rotation_chain(armature, active_pose_bone)
    if len(ordered) < 2:
        return []
    return [(owner, source) for source, owner in zip(ordered, ordered[1:])]


def _bone_depth_from(bone, root):
    depth = 0
    cur = bone
    while cur is not None and cur != root:
        depth += 1
        cur = cur.parent
    return depth


def _pose_bone_depth(pose_bone):
    """Return the hierarchy depth of a pose bone; the root is zero."""
    depth = 0
    current = pose_bone.parent
    while current is not None:
        depth += 1
        current = current.parent
    return depth


def _is_pose_descendant(pose_bone, ancestor):
    """Return True when pose_bone sits below ancestor in the rig."""
    current = pose_bone.parent
    while current is not None:
        if current == ancestor:
            return True
        current = current.parent
    return False


def _selected_ik_chain(active_pose_bone):
    """Return the legacy IK chain: the active bone and selected ancestors."""
    selected = {pb.name for pb in bpy.context.selected_pose_bones or []}
    if active_pose_bone is None or active_pose_bone.name not in selected:
        return []
    chain = [active_pose_bone]
    parent = active_pose_bone.parent
    while parent is not None and parent.name in selected:
        chain.append(parent)
        parent = parent.parent
    return chain


def _selected_bone_components(selected_pose_bones):
    """Return connected components of the selected pose-bone subgraph.

    Two selected bones are connected only when one is the other's direct parent
    or child, so an unselected gap splits the selection into separate islands.
    Both the IK island workflow and the chain-root validation use this.
    """
    selected = {pb.name: pb for pb in (selected_pose_bones or []) if pb is not None}
    remaining = set(selected)
    components = []
    while remaining:
        start = remaining.pop()
        stack = [selected[start]]
        component = []
        while stack:
            pose_bone = stack.pop()
            component.append(pose_bone)
            neighbors = []
            parent = pose_bone.parent
            if parent is not None and parent.name in selected:
                neighbors.append(parent)
            neighbors.extend(child for child in pose_bone.children if child.name in selected)
            for neighbor in neighbors:
                if neighbor.name in remaining:
                    remaining.remove(neighbor.name)
                    stack.append(neighbor)
        component.sort(key=_pose_bone_depth)
        components.append(component)
    return components


def _selected_ik_two_island_chain(selected_pose_bones, active_pose_bone):
    """Validate and return ``(chain, reason)`` for the two-island workflow."""
    components = _selected_bone_components(selected_pose_bones)
    if len(components) != 2:
        return None, None
    active_component = next(
        (component for component in components if any(pb == active_pose_bone for pb in component)),
        None,
    )
    if active_component is None:
        return None, "活动骨骼必须属于选中骨骼"
    if len(active_component) != 1:
        return None, "两孤岛模式下活动项所在孤岛只能包含一个IK骨骼"
    chain_component = next(component for component in components if component is not active_component)
    chain_names = {pb.name for pb in chain_component}
    for pose_bone in chain_component:
        degree = int(pose_bone.parent is not None and pose_bone.parent.name in chain_names)
        degree += sum(child.name in chain_names for child in pose_bone.children)
        if degree > 2:
            return None, "IK骨骼链孤岛不能包含分支"
    tips = [
        pb for pb in chain_component
        if not any(child.name in chain_names for child in pb.children)
    ]
    roots = [
        pb for pb in chain_component
        if pb.parent is None or pb.parent.name not in chain_names
    ]
    if len(roots) != 1 or len(tips) != 1:
        return None, "另一个孤岛必须是连续的单链"
    ordered = sorted(chain_component, key=_pose_bone_depth)
    if ordered[-1] != tips[0] or any(cur.parent != prev for prev, cur in zip(ordered, ordered[1:])):
        return None, "另一个孤岛必须是连续的单链"
    return ordered, None


def _selected_rotation_chain(armature, active_pose_bone):
    """Return a selected linear bone chain ordered from root to tip."""
    selected = {
        pb.name: pb for pb in (bpy.context.selected_pose_bones or [])
    }
    if active_pose_bone is None or active_pose_bone.name not in selected:
        return []
    if len(selected) == 1:
        return [active_pose_bone]

    # The finger workflow usually leaves the tip active, while the rigid-body
    # workflow leaves the root active. Prefer the contiguous selected ancestor
    # chain when it exists, otherwise walk selected direct children from the
    # active root. This keeps branches out of a linear transfer chain.
    ancestors = [active_pose_bone]
    current = active_pose_bone.parent
    while current is not None and current.name in selected:
        ancestors.append(current)
        current = current.parent
    if len(ancestors) > 1:
        return list(reversed(ancestors))

    chain = [active_pose_bone]
    current = active_pose_bone
    while True:
        children = [child for child in current.children if child.name in selected]
        if not children:
            break
        # A rotation-transfer chain is linear. For an accidental branch use
        # the first child in armature order and leave the other selection
        # untouched rather than creating ambiguous constraints.
        current = children[0]
        chain.append(current)
    return chain


def _make_ik_shape(armature, bone_name, size, collection):
    """Create a hidden rectangular prism used as an IK bone custom shape.

    Blender still draws an object's mesh when it is assigned to
    ``PoseBone.custom_shape`` even though the source object is hidden from the
    normal viewport.  Keeping the source object hidden prevents an unwanted
    duplicate cube in the scene while the custom shape remains selectable on
    the generated IK bone.
    """
    name = f"{PREFIX}IK_SHAPE_{armature.name}_{bone_name}"
    mesh = bpy.data.meshes.new(name + "_Mesh")
    half = 0.5
    verts = [
        (-half, -half, -half), (half, -half, -half), (half, half, -half), (-half, half, -half),
        (-half, -half, half), (half, -half, half), (half, half, half), (-half, half, half),
    ]
    faces = [
        (0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
        (1, 5, 6, 2), (2, 6, 7, 3), (4, 0, 3, 7),
    ]
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    shape = bpy.data.objects.new(name, mesh)
    collection.objects.link(shape)
    # Use a solid display for a clear rectangular IK handle.  The mesh is
    # stretched through ``custom_shape_scale_xyz`` when assigned below.
    shape.display_type = "SOLID"
    shape.hide_viewport = True
    shape.hide_render = True
    shape.hide_select = True
    shape["rbs_generated"] = True
    shape["rbs_kind"] = "IK_SHAPE"
    shape["rbs_armature"] = armature.name
    shape["rbs_bone"] = bone_name
    shape["rbs_ik_size"] = size
    return shape


_CHAIN_PRESET_ITEMS_REF = []


def _chain_preset_items(self, context):
    """Build the dropdown entries from built-ins plus scene-persisted presets."""
    global _CHAIN_PRESET_ITEMS_REF
    context = context or getattr(bpy, "context", None)
    english_labels = {
        "DEFAULT": "Default",
        "HAIR": "Long Hair (Natural Drape)",
        "HAIR_SHORT": "Bangs / Short Hair",
        "SKIRT": "Skirt (Single / Pleated)",
        "SKIRT_LAYERED": "Multi-Layer Dress",
        "RIBBON": "Ribbon / Sash",
        "CAPE_SLEEVE": "Cape / Wide Sleeve",
        "TAIL_EAR": "Tail / Animal Ears",
        "ACCESSORY": "Pendant / Metal Charm",
        "SOFT_ELASTIC": "Soft Elastic / Jiggle",
    }
    items = [
        (
            key,
            _ui_text(context, values["label"], english_labels.get(key, key.title())),
            _ui_text(
                context,
                f"应用{values['label']}刚体链参数",
                f"Apply {english_labels.get(key, key.title())} rigid-body chain settings",
            ),
        )
        for key, values in _BUILTIN_CHAIN_PRESETS.items()
    ]
    items.append(
        (
            "CURRENT_SELECTION",
            _ui_text(context, "当前选中", "Current Selection"),
            _ui_text(
                context,
                "显示或重新读取当前选中骨骼链的参数",
                "Show or reload parameters from currently selected bone chain(s)",
            ),
        )
    )
    builtin_aliases = {
        alias
        for aliases in _BUILTIN_PRESET_ALIASES.values()
        for alias in (_normalize_preset_name(value) for value in aliases)
    }
    for index, preset in enumerate(getattr(self, "chain_presets", ())):
        label = preset.preset_name.strip() or _ui_text(
            context, f"自定义预设 {index + 1}", f"Custom Preset {index + 1}"
        )
        # A pinyin preset used as a built-in override is an implementation
        # detail and should not duplicate the three Chinese menu entries.
        normalized = _normalize_preset_name(label)
        if normalized in builtin_aliases:
            continue
        items.append(
            (
                f"USER_{index}",
                label,
                _ui_text(context, "应用用户保存的刚体链参数", "Apply saved user rigid-body chain settings"),
            )
        )
    _CHAIN_PRESET_ITEMS_REF = items
    return _CHAIN_PRESET_ITEMS_REF


def _collider_shape_items(self, context):
    """Translate collider shape labels without changing their identifiers."""
    return [
        ("BOX", _ui_text(context, "盒体", "Box"), ""),
        ("CAPSULE", _ui_text(context, "胶囊", "Capsule"), ""),
        ("SPHERE", _ui_text(context, "球体", "Sphere"), ""),
    ]


def _apply_chain_preset(self, context):
    """Apply the selected built-in or scene-persisted chain preset."""
    from .selection_sync import (
        clear_mixed_fields,
        is_syncing_selection_ui,
        suspend_selection_sync_callbacks,
        sync_selection_if_changed,
    )
    if is_syncing_selection_ui():
        return
    key = self.chain_preset
    if key == "CURRENT_SELECTION":
        sync_selection_if_changed(context, force=True, chain_only=True)
        return
    values = _BUILTIN_CHAIN_PRESETS.get(key)
    if values is not None:
        # User-tuned pinyin presets override the shipped values while the
        # menu continues to expose the four built-in entries.
        _index, override = _builtin_override(self, key)
        if override is not None:
            values = override
    if values is None and key.startswith("USER_"):
        try:
            index = int(key[5:])
        except (TypeError, ValueError):
            index = -1
        presets = getattr(self, "chain_presets", ())
        if 0 <= index < len(presets):
            values = presets[index]
    if values is None:
        return
    defaults = _BUILTIN_CHAIN_PRESETS["DEFAULT"]
    prev_tail_guard = bool(getattr(self, "distance_limit_tail_guard", True))
    clear_mixed_fields(_CHAIN_PRESET_FIELDS)
    with suspend_selection_sync_callbacks():
        for field in _CHAIN_PRESET_FIELDS:
            _copy_preset_field(self, values, field, defaults[field])
    if bool(getattr(self, "distance_limit_tail_guard", True)) != prev_tail_guard:
        try:
            from .gpu_solver import refresh_active_gpu_session
            refresh_active_gpu_session(context)
        except (ImportError, AttributeError, RuntimeError):
            pass
    try:
        from .unity_livelink import on_livelink_slider_updated
        on_livelink_slider_updated(self, context)
    except (ImportError, AttributeError, RuntimeError):
        pass


def _selected_user_preset_index(settings):
    """Return the selected user preset index, or ``-1`` for built-ins.

    Built-in entries (including their hidden pinyin override records) are
    intentionally protected from deletion.  Keeping this check in one helper
    makes the operator and the panel use the same rule.
    """
    key = str(getattr(settings, "chain_preset", "") or "")
    if not key.startswith("USER_"):
        return -1
    try:
        index = int(key[5:])
    except (TypeError, ValueError):
        return -1
    presets = getattr(settings, "chain_presets", ())
    return index if 0 <= index < len(presets) else -1


# Export private helpers too: feature modules and the compatibility facade
__all__ = [name for name in globals() if not name.startswith('__')]
