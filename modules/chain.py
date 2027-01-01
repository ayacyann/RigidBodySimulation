"""v1.2.0 feature module for rigid-body bone chains, angle limits, and presets."""
import json
from pathlib import Path

from .core import *

try:
    from bpy_extras.io_utils import ExportHelper as _ExportHelper
    from bpy_extras.io_utils import ImportHelper as _ImportHelper
except ImportError:  # pragma: no cover - outside Blender
    class _ExportHelper:
        filepath: StringProperty(subtype="FILE_PATH")

    class _ImportHelper:
        filepath: StringProperty(subtype="FILE_PATH")

_PRESET_SCHEMA_VERSION = 1
_MULTI_BUILD_DISPATCH = False
_BUILD_CHAIN_OVERRIDE = None


class AYARBS_OT_apply_collision_layers(bpy.types.Operator):
    """Give an existing armature the collision layers selected on the panel."""

    bl_idname = "rbs.apply_collision_layers"
    bl_label = "应用碰撞层到选中骨骼"
    bl_description = (
        "把面板上勾选的碰撞层应用到选中的骨骼：刚体代理按选中骨骼向下包含其全部"
        "子骨骼（选链的根骨骼即整条链），被动碰撞体只设置被选中骨骼自己的；"
        "不必再逐个代理到刚体属性里手动设置碰撞层"
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = getattr(context, "object", None)
        return obj is not None and obj.type == "ARMATURE"

    def execute(self, context):
        arm = context.object
        settings = getattr(context.scene, "rbs_settings", None)
        from .selection_sync import is_field_mixed
        if is_field_mixed("chain_collision_layers"):
            self.report(
                {"WARNING"},
                "碰撞层当前为混合状态 (-)，请先点击上方层号按钮统一碰撞层后再应用",
            )
            return {"CANCELLED"}
        layers = _collision_layers_from_settings(settings)
        bone_names = _selected_bone_names(context, arm)
        if not bone_names:
            self.report(
                {"WARNING"},
                "请先在姿态模式下选择骨骼（可多选）：选刚体链的根骨骼会设置整条链的"
                "刚体代理，碰撞体只设置被选中骨骼自己的",
            )
            return {"CANCELLED"}
        # Proxies follow the selection downwards, so selecting a chain's root sets
        # every descendant proxy; colliders are set for the selected bones only.
        proxies = _proxies_for_bone_set(
            arm, _descendant_bone_names(arm, bone_names), frozenset({"BODY"})
        )
        colliders = _proxies_for_bone_set(arm, bone_names, frozenset({"COLLIDER"}))
        proxy_count = _apply_layers_to_objects(proxies, layers)
        collider_count = _apply_layers_to_objects(colliders, layers)
        if not proxy_count and not collider_count:
            self.report(
                {"WARNING"},
                "选中的骨骼没有刚体代理或碰撞体（代理包含其子骨骼，碰撞体只算选中骨骼）",
            )
            return {"CANCELLED"}
        message = (
            f"已把碰撞层 {_collision_layer_summary(layers)} 应用到 "
            f"{proxy_count} 个刚体代理（选中骨骼及其子骨骼）与 "
            f"{collider_count} 个碰撞体（仅选中骨骼）"
        )
        if proxy_count:
            _, union = _sync_collider_layers(arm.name)
        else:
            union = _proxy_layer_union(arm.name)
        overlap = any(layers[index] and union[index] for index in range(len(layers)))
        from .gpu_solver import hot_reload_active_gpu_params
        hot_reload_active_gpu_params(context, armature=arm)
        if collider_count and not overlap:
            # Both sides must share a layer or the collider silently stops blocking
            # the chain, which is easy to do by accident with a manual selection.
            self.report(
                {"WARNING"},
                message + "；注意：该层与刚体代理使用的层没有交集，这些碰撞体将不再阻挡代理",
            )
        else:
            self.report({"INFO"}, message)
        return {"FINISHED"}


class AYARBS_OT_build_chain(bpy.types.Operator):
    bl_idname = "rbs.build_chain"
    bl_label = "生成选中骨骼链刚体"
    bl_description = (
        "以选中的骨骼作为根向下创建刚体链：插件不再向上查找链条根部，"
        "因此刚体链可以从任意一根骨骼开始，阻尼跟随也不必落在最根部。"
        "选择多个孤岛时，每个孤岛只能选一根骨骼，且各孤岛不能位于同一条骨骼链上"
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return (
            context.object is not None
            and context.object.type == "ARMATURE"
            and context.object.mode == "POSE"
            and context.active_pose_bone is not None
        )

    def execute(self, context):
        global _MULTI_BUILD_DISPATCH, _BUILD_CHAIN_OVERRIDE
        arm = context.object
        active_before = context.active_pose_bone
        selected_before = list(context.selected_pose_bones or [])
        plans, reason = _selected_chain_plans(arm, active_before, selected_before)
        if not plans:
            self.report(
                {"WARNING"},
                reason
                or "请选择作为根的骨骼：活动骨骼会成为它所在孤岛的根，刚体从该骨骼向下创建",
            )
            return {"CANCELLED"}

        # The original single-chain mode remains byte-for-byte compatible:
        # active bone is the root and the selection is exactly that chain.  That
        # mode needs at least one *selected* descendant; a selection without one
        # goes through the plan path instead, which is what lets a single
        # selected bone grow a chain downwards from itself.
        legacy_chain = _selected_chain(arm, active_before)
        legacy_names = {active_before.name}
        legacy_names.update(pb.name for pb in legacy_chain)
        is_legacy = (
            not _MULTI_BUILD_DISPATCH
            and bool(legacy_chain)
            and len(plans) == 1
            and plans[0][0].name == active_before.name
            and {pb.name for pb in selected_before} == legacy_names
        )
        if not _MULTI_BUILD_DISPATCH and not is_legacy:
            original_active = active_before.name
            created = 0
            built_roots = []
            _MULTI_BUILD_DISPATCH = True
            try:
                for root, chain in plans:
                    root_name = root.name
                    chain_names = [pb.name for pb in chain]
                    _BUILD_CHAIN_OVERRIDE = (root_name, chain_names)
                    result = self.execute(bpy.context)
                    if "FINISHED" in result:
                        created += len(chain)
                        built_roots.append(root_name)
            finally:
                _MULTI_BUILD_DISPATCH = False
                _BUILD_CHAIN_OVERRIDE = None
                arm.data.bones.active = arm.data.bones.get(original_active)
                bpy.context.view_layer.update()
            if not built_roots:
                return {"CANCELLED"}
            from .selection_sync import mark_selection_synced
            from .gpu_solver import refresh_active_gpu_session
            refresh_active_gpu_session(context, armature=arm)
            mark_selection_synced(context)
            self.report(
                {"INFO"},
                f"已创建 {len(built_roots)} 条刚体链，共生成 {created} 个动态刚体；根骨骼：{', '.join(built_roots)}",
            )
            return {"FINISHED"}

        root_bone = (
            arm.pose.bones.get(_BUILD_CHAIN_OVERRIDE[0])
            if _BUILD_CHAIN_OVERRIDE is not None
            else context.active_pose_bone
        )
        # Operators invoked from Pose mode may carry a stale evaluated pose
        # from the last animation update. Re-evaluate the current frame before
        # sampling any bone transforms used to initialize Bullet objects.
        current_frame = context.scene.frame_current
        context.scene.frame_set(current_frame)
        bpy.context.view_layer.update()
        if _BUILD_CHAIN_OVERRIDE is not None:
            chain = [
                arm.pose.bones[name]
                for name in _BUILD_CHAIN_OVERRIDE[1]
                if arm.pose.bones.get(name) is not None
            ]
        else:
            chain = _selected_chain(arm, root_bone)
        if not chain:
            self.report(
                {"WARNING"},
                "选中的根骨骼没有子骨骼：请改选链条中靠上的骨骼作为根，刚体会从它向下创建",
            )
            return {"CANCELLED"}
        settings = context.scene.rbs_settings
        chain_id = _chain_id(arm, root_bone, chain)
        # Capture the visible pose before switching modes or adding rigid-body
        # objects. Those operators refresh keyed armatures immediately, so
        # using live pose coordinates below can otherwise start a chain at a
        # later animation pose.
        _root_head, root_tail, _root_delta, _root_length = _bone_points(arm, root_bone)
        root_tail = root_tail.copy()
        initial_anchor_matrix = Matrix(arm.matrix_world @ root_bone.matrix)
        # Accessing a pose matrix may invalidate other pose-bone wrappers;
        # refresh the requested frame once more before sampling child points.
        context.scene.frame_set(current_frame)
        bpy.context.view_layer.update()
        initial_body_matrices = {}
        for pb in chain:
            head, tail, _delta, _length = _bone_points(arm, pb)
            midpoint = (head + tail) * 0.5
            body_matrix = _bone_world_rotation(arm, pb).to_matrix().to_4x4()
            body_matrix.translation = midpoint
            initial_body_matrices[pb.name] = body_matrix
        initial_anchor_matrix.translation = root_tail
        _ensure_world()
        n_chain = len(chain)
        from .selection_sync import (
            CHAIN_SYNC_FIELDS,
            get_mixed_fields,
            mark_selection_synced,
            read_chain_params,
        )
        mixed_fields = get_mixed_fields()
        eff = {f: getattr(settings, f) for f in CHAIN_SYNC_FIELDS}
        if any(f in mixed_fields for f in CHAIN_SYNC_FIELDS):
            old_bodies = [
                obj for obj in bpy.data.objects
                if obj.get("rbs_generated")
                and obj.get("rbs_armature") == arm.name
                and obj.get("rbs_kind") == "BODY"
                and str(obj.get("rbs_chain_id", "")) == chain_id
                and obj.rigid_body is not None
            ]
            if old_bodies:
                old_joints = [
                    obj for obj in bpy.data.objects
                    if obj.get("rbs_generated")
                    and obj.get("rbs_armature") == arm.name
                    and obj.get("rbs_kind") == "CONSTRAINT"
                    and str(obj.get("rbs_chain_id", "")) == chain_id
                    and obj.rigid_body_constraint is not None
                ]
                existing = read_chain_params(arm, chain_id, old_bodies, old_joints)
                for f in CHAIN_SYNC_FIELDS:
                    if f in mixed_fields and f in existing:
                        eff[f] = existing[f]
        eff_radius = float(eff["chain_radius"])
        eff_length_scale = float(eff["body_length_scale"])
        eff_mass = float(eff["mass"])
        eff_lin_damp = float(eff["linear_damping"])
        eff_ang_damp = float(eff["angular_damping"])
        eff_follow = float(eff["follow_strength"])
        eff_spring_stiff = float(eff["spring_stiffness"])
        eff_spring_damp = float(eff["spring_damping"])
        taper_radius_tip = float(eff["taper_radius_tip"])
        taper_mass_tip = float(eff["taper_mass_tip"])
        taper_stiff_tip = float(eff["taper_stiffness_tip"])
        taper_swing_tip = float(eff["taper_swing_tip"])
        use_angle_limit = bool(eff["use_angle_limit"])
        base_swing = float(eff["max_swing_angle"])
        base_twist = float(eff["max_twist_angle"])
        use_pose_clamp = bool(eff["use_pose_angle_clamp"])
        ang_spring_scale = float(eff["angular_spring_scale"])
        root_bone_name = root_bone.name
        chain_bone_names = [pb.name for pb in chain]
        # Operators that create rigid bodies require Object mode. Use context
        # managers so exceptions never strand the armature in OBJECT mode and
        # depsgraph follow callbacks do not perturb half-assembled chains.
        from .distance_limit import (
            create_or_update_distance_limit,
            snapshot_distance_limits_for_bones,
        )
        saved_dist_limits = snapshot_distance_limits_for_bones(
            arm.name, set(chain_bone_names) | {root_bone_name}
        )
        with _suspend_follow_handlers(), _preserve_object_mode(context, arm):
            _remove_constraint_rigid_bodies()
            _remove_chain_for_build(arm, chain, root_bone)
            _normalize_body_collision_masks(arm.name)
            root_coll, body_coll, _collider_coll = physics_collections()
            anchor = _make_anchor(arm, root_bone, body_coll, initial_anchor_matrix)
            anchor["rbs_chain_id"] = chain_id
            anchor["rbs_initial_follow_pending"] = True
            anchor["rbs_initial_follow_frame"] = int(current_frame)
            anchor["rbs_sync_anchor_matrix"] = _flatten_matrix(anchor.matrix_world)
            existing_ik_bones = _generated_ik_chain_bones(arm)
            bodies = []
            driver_targets = []
            seg_stiffs = []
            seg_swings = []
            seg_twists = []
            chain_layers = _collision_layers_from_settings(settings)
            for index, pb in enumerate(chain):
                t = index / max(n_chain - 1, 1)
                seg_radius = _lerp_taper(eff_radius, taper_radius_tip, t, min_value=0.001)
                seg_mass = _lerp_taper(eff_mass, taper_mass_tip, t, min_value=0.001)
                seg_stiff_ui = _lerp_taper(
                    eff_spring_stiff, taper_stiff_tip, t, min_value=0.1, max_value=100.0
                )
                seg_swing, seg_twist = _clamp_swing_twist_rad(
                    _lerp_taper(base_swing, taper_swing_tip, t, min_value=0.0),
                    base_twist,
                )
                seg_stiffs.append(seg_stiff_ui)
                seg_swings.append(seg_swing)
                seg_twists.append(seg_twist)
                body = _make_body_proxy(
                    arm, pb, seg_radius, eff_length_scale, body_coll, chain_layers,
                    seg_mass, eff_lin_damp, eff_ang_damp,
                    initial_body_matrices.get(pb.name),
                )
                body["rbs_chain_id"] = chain_id
                body["rbs_chain_index"] = int(index)
                body["rbs_chain_length"] = int(n_chain)
                body["rbs_base_radius"] = eff_radius
                body["rbs_base_mass"] = eff_mass
                body["rbs_follow_strength"] = eff_follow
                body["rbs_spring_stiffness_ui"] = eff_spring_stiff
                body["rbs_spring_damping_ui"] = eff_spring_damp
                body["rbs_angular_spring_scale"] = ang_spring_scale
                body["rbs_use_angle_limit"] = use_angle_limit
                body["rbs_base_swing_rad"] = base_swing
                body["rbs_base_twist_rad"] = base_twist
                body["rbs_use_pose_angle_clamp"] = use_pose_clamp
                body["rbs_taper_radius_tip"] = taper_radius_tip
                body["rbs_taper_mass_tip"] = taper_mass_tip
                body["rbs_taper_stiffness_tip"] = taper_stiff_tip
                body["rbs_taper_swing_tip"] = taper_swing_tip
                body["rbs_initial_follow_pending"] = True
                body["rbs_initial_follow_frame"] = int(current_frame)
                bodies.append(body)
                targets = _make_body_driver_targets(body, arm, pb, body["rbs_full_length"], body_coll)
                for target in targets:
                    target["rbs_chain_id"] = chain_id
                body["rbs_head_target_name"] = targets[0].name
                body["rbs_tail_target_name"] = targets[1].name
                driver_targets.append(targets)
            # Anchor-to-first spring uses follow_strength with bounded damping so
            # very low follow_strength never explodes Bullet's spring integrator.
            follow = max(min(eff_follow, 1.0), 0.05)
            damp_factor = _safe_root_damping_factor(follow)
            if bodies:
                root_allowance = 0.5 * float(bodies[0].get("rbs_full_length", 0.0))
                root_lin_stiff = seg_stiffs[0] * SPRING_PARAMETER_SCALE * follow
                root_lin_damp = eff_spring_damp * SPRING_PARAMETER_SCALE * damp_factor
                first_rot = initial_body_matrices[chain_bone_names[0]].to_quaternion()
                constraint_obj = _make_constraint(
                    f"{CONSTRAINT_PREFIX}{arm.name}_{root_bone_name}_ROOT",
                    anchor, bodies[0], driver_targets[0][0].matrix_world.translation,
                    body_coll,
                    root_lin_stiff,
                    root_lin_damp,
                    True,
                    max_distance=root_allowance,
                    rotation_quaternion=first_rot,
                    use_angle_limit=use_angle_limit,
                    max_swing_rad=seg_swings[0],
                    max_twist_rad=seg_twists[0],
                    ang_stiffness=root_lin_stiff * ang_spring_scale,
                    ang_damping=root_lin_damp * ang_spring_scale,
                    is_root_joint=True,
                )
                root_constraint_world = constraint_obj.matrix_world.copy()
                constraint_obj.parent = anchor
                constraint_obj.matrix_parent_inverse = anchor.matrix_world.inverted()
                constraint_obj.matrix_world = root_constraint_world
                constraint_obj["rbs_chain_id"] = chain_id
                constraint_obj["rbs_chain_index"] = 0
                root_follow_target = _make_root_follow_target(
                    arm,
                    root_bone,
                    bodies[0],
                    body_coll,
                    chain_id=chain_id,
                )
                if not _bone_has_simulation_driver(root_bone):
                    _ensure_damped_follow_constraint(
                        arm,
                        arm.pose.bones[root_bone_name],
                        root_follow_target,
                        eff_follow,
                        overwrite=False,
                        chain_id=chain_id,
                    )
            for index in range(1, len(bodies)):
                parent = bodies[index - 1]
                child = bodies[index]
                lin_stiff = seg_stiffs[index] * SPRING_PARAMETER_SCALE
                lin_damp = eff_spring_damp * SPRING_PARAMETER_SCALE
                child_rot = initial_body_matrices[chain_bone_names[index]].to_quaternion()
                constraint_obj = _make_constraint(
                    f"{CONSTRAINT_PREFIX}{arm.name}_{chain_bone_names[index - 1]}_{chain_bone_names[index]}",
                    parent, child, driver_targets[index][0].matrix_world.translation,
                    body_coll,
                    lin_stiff,
                    lin_damp,
                    True,
                    max_distance=0.0,
                    rotation_quaternion=child_rot,
                    use_angle_limit=use_angle_limit,
                    max_swing_rad=seg_swings[index],
                    max_twist_rad=seg_twists[index],
                    ang_stiffness=lin_stiff * ang_spring_scale,
                    ang_damping=lin_damp * ang_spring_scale,
                    is_root_joint=False,
                )
                constraint_obj["rbs_chain_id"] = chain_id
                constraint_obj["rbs_chain_index"] = int(index)
            for index, (pb_name, (head_target, tail_target)) in enumerate(zip(chain_bone_names, driver_targets)):
                _add_pose_driver(
                    arm.pose.bones[pb_name],
                    head_target,
                    tail_target,
                    armature=arm,
                    use_pose_angle_clamp=use_pose_clamp,
                    max_swing_rad=seg_swings[index],
                    max_twist_rad=seg_twists[index],
                    keep_connected=True,
                )
            if existing_ik_bones:
                _freeze_helpers_on_ik_chain(arm, existing_ik_bones)
            _freeze_colliders_on_simulated_bones(arm)
            _sync_collider_layers(arm.name)
            _stabilize_body_collider_overlaps(arm.name)
            _set_body_proxy_visibility(arm.name, settings.bodies_visible)
            _rebuild_follow_object_cache()
        arm.data.bones.active = arm.data.bones.get(root_bone_name)
        _remove_nonphysics_rigid_bodies()
        _normalize_rigid_body_animation(arm.name)
        _sync_bullet_drape(context.scene)
        if saved_dist_limits:
            for d_ba, d_bb, d_mult, d_init, d_min_mult in saved_dist_limits:
                if _find_body_proxy(arm, d_ba) is not None or _find_body_proxy(arm, d_bb) is not None:
                    create_or_update_distance_limit(
                        context,
                        arm,
                        d_ba,
                        d_bb,
                        d_mult,
                        preserve_initial_distance=True,
                        initial_distance_override=d_init if d_init > 1e-5 else None,
                        min_multiplier=d_min_mult,
                    )
        if not _MULTI_BUILD_DISPATCH:
            from .gpu_solver import refresh_active_gpu_session
            refresh_active_gpu_session(context, armature=arm)
        _invalidate_ui_cache()
        bpy.context.view_layer.update()
        if not _MULTI_BUILD_DISPATCH:
            mark_selection_synced(context)
        self.report({"INFO"}, f"已生成 {len(chain)} 个动态刚体；根骨骼 {root_bone_name} 保持动画跟随")
        return {"FINISHED"}


_NEUTRAL_CHANNELS = {
    "location": (0.0, 0.0, 0.0),
    "rotation_euler": (0.0, 0.0, 0.0),
    "rotation_quaternion": (1.0, 0.0, 0.0, 0.0),
    "rotation_axis_angle": (0.0, 0.0, 1.0, 0.0),
    "scale": (1.0, 1.0, 1.0),
}


def _future_only_paths(arm, paths, end):
    """Exclude any property with real animation in or before this shot."""
    from .frames import _frames_curve_collections

    candidates, excluded = set(), set()
    for _collection, fc in _frames_curve_collections(arm):
        path = fc.data_path
        if path not in paths or fc.mute:
            continue
        if (fc.extrapolation == "CONSTANT" and not fc.modifiers and fc.keyframe_points
                and fc.keyframe_points[0].co.x > end):
            candidates.add(path)
        else:
            excluded.add(path)
    excluded.update(fc.data_path for fc in arm.animation_data.drivers)
    return candidates - excluded


def _remember_reset_range(scene, arm, proxies):
    """A later shot's first key would otherwise pull a cleared chain back on frame_set."""
    from .frames import _bone_data_path

    key = (scene.session_uid, arm.session_uid)
    _RESET_RANGES.pop(key, None)
    ad = arm.animation_data
    settings = scene.rbs_settings
    start, end = settings.bake_frame_start, settings.bake_frame_end
    if (ad is None or ad.action is None or not start <= scene.frame_current <= end
            or (ad.use_nla and any(not track.mute for track in ad.nla_tracks))):
        return
    paths = {
        _bone_data_path(obj["rbs_bone"], prop): (obj["rbs_bone"], prop, obj.name)
        for obj in proxies for prop in _NEUTRAL_CHANNELS
    }
    future = _future_only_paths(arm, paths, end)
    if future:
        _RESET_RANGES[key] = (
            arm.name, ad.action.session_uid, getattr(ad, "action_slot_handle", 0),
            start, end, {path: paths[path] for path in future},
        )


def _apply_reset_range(scene):
    """Keep only the explicitly reset, extrapolated channels neutral for this shot."""
    # Called by frame_change_post. Blender evaluates changes after this callback.
    for key, (arm_name, action_id, slot, start, end, paths) in list(_RESET_RANGES.items()):
        if key[0] != scene.session_uid:
            continue
        arm = scene.objects.get(arm_name)
        ad = arm.animation_data if arm else None
        if (not start <= scene.frame_current <= end or ad is None or ad.action is None
                or arm.session_uid != key[1] or ad.action.session_uid != action_id
                or getattr(ad, "action_slot_handle", 0) != slot
                or (ad.use_nla and any(not track.mute for track in ad.nla_tracks))):
            del _RESET_RANGES[key]
            continue
        # Re-check ownership and actual keys so an edit or removed chain
        # immediately wins. No curve, keyframe or mute flag is ever changed.
        future = _future_only_paths(arm, paths, end)
        for path in tuple(paths):
            name, prop, owner = paths[path]
            obj = scene.objects.get(owner)
            bone = arm.pose.bones.get(name)
            if (path not in future or bone is None or obj is None or not obj.get("rbs_generated")
                    or obj.get("rbs_armature") != arm_name or obj.get("rbs_bone") != name
                    or obj.get("rbs_kind") not in {"BODY", "ANCHOR"}):
                del paths[path]
                continue
            if tuple(getattr(bone, prop)) != _NEUTRAL_CHANNELS[prop]:
                setattr(bone, prop, _NEUTRAL_CHANNELS[prop])
        if not paths:
            del _RESET_RANGES[key]


def _reset_pose_matrices(scene, arm, evaluated):
    """Read freshly reset chain transforms before Blender's second evaluation pass."""
    reset = _RESET_RANGES.get((scene.session_uid, arm.session_uid))
    if not reset or not reset[3] <= scene.frame_current <= reset[4]:
        return None
    # On a backwards seek the solver snaps during frame_change_post. Evaluated
    # matrices still contain extrapolated animation from the following shot.
    # Compose the just-reset local channels with the animated parent directly.
    names = {name for name, _channel, _proxy in reset[5].values()}
    bones = [arm.pose.bones[n] for n in names if n in arm.pose.bones]
    matrices = {}
    for pb in sorted(bones, key=lambda b: len(b.parent_recursive)):
        parent = pb.parent
        args = {}
        if parent is not None:
            args = {
                "parent_matrix": matrices.get(parent.name, evaluated.pose.bones[parent.name].matrix),
                "parent_matrix_local": parent.bone.matrix_local,
            }
        matrices[pb.name] = pb.bone.convert_local_to_pose(
            pb.matrix_basis, pb.bone.matrix_local, **args,
        )
    return matrices


def _chain_pose_targets(scene, arm):
    """Only generated body bones and their own roots belong to a chain."""
    kinds = CHAIN_OBJECT_KINDS | DISTANCE_OBJECT_KINDS
    objects = [
        obj for obj in scene.objects
        if obj.get("rbs_generated") and obj.get("rbs_armature") == arm.name
        and obj.get("rbs_kind") in kinds
    ]
    bodies = [
        obj for obj in objects
        if obj.get("rbs_kind") == "BODY" and obj.rigid_body is not None
        and obj.get("rbs_bone", "") in arm.pose.bones
    ]
    chain_ids = {body.get("rbs_chain_id") for body in bodies}
    # rbs_follow_bone is the animated parent. Never expand through parents,
    # descendants, selection, colliders, IK helpers or distance endpoints.
    anchors = [
        obj for obj in objects
        if obj.get("rbs_kind") == "ANCHOR" and obj.get("rbs_chain_id") in chain_ids
        and obj.get("rbs_bone", "") in arm.pose.bones
    ]
    # Only realign secondary helpers that belong to one of these chains.
    body_names = {body.name for body in bodies}
    distance_ids = {
        obj["rbs_dist_id"] for obj in objects
        if obj.get("rbs_kind") == "DISTANCE_CONSTRAINT" and obj.get("rbs_dist_id")
        and (obj.get("rbs_endpoint_a") in body_names or obj.get("rbs_endpoint_b") in body_names)
    }
    helpers = [
        obj for obj in objects
        if (obj.get("rbs_kind") in {"CONSTRAINT", "ROOT_FOLLOW"} and obj.get("rbs_chain_id") in chain_ids)
        or (obj.get("rbs_kind") in DISTANCE_OBJECT_KINDS and obj.get("rbs_dist_id") in distance_ids)
    ]
    return bodies, anchors, helpers


def _chain_simulation_drivers(arm, proxies):
    """Identify the generated constraints even if the old mute list was lost."""
    chains = {}
    for obj in proxies:
        chains.setdefault(obj["rbs_bone"], set()).add(obj.get("rbs_chain_id"))
    for name, chain_ids in chains.items():
        bone = arm.pose.bones[name]
        for con in bone.constraints:
            if con.name == SIMULATION_LIMIT_ROTATION_NAME and con.type == "LIMIT_ROTATION":
                yield name, con
                continue
            location = con.name == f"{PREFIX}SIMULATION_LOCATION" and con.type == "COPY_LOCATION"
            rotation = con.name == f"{PREFIX}SIMULATION_ROTATION" and con.type == "DAMPED_TRACK"
            follow = con.name.startswith(DAMPED_FOLLOW_PREFIX) and con.type == "DAMPED_TRACK"
            if not (location or rotation or follow):
                continue
            target = con.target
            # The connected-bone angle clamp may read the parent's tail.
            if location and target == arm and bone.parent and con.subtarget == bone.parent.name:
                yield name, con
            elif (target and target.get("rbs_generated") and target.get("rbs_armature") == arm.name
                  and target.get("rbs_chain_id") in chain_ids
                  and target.get("rbs_kind") in ({"ROOT_FOLLOW", "BODY"} if follow else {"DRIVER", "BODY"})):
                yield name, con


def _reset_chain_proxies(scene, arm, bodies, anchors, helpers):
    """Sample the cleared pose while the generated drivers are muted."""
    from .distance_limit import reset_distance_limits_for_armature

    # Snapshot every target before moving any proxy, including the joint pivots.
    targets = {}
    for body in bodies:
        bone = arm.pose.bones[body["rbs_bone"]]
        head, tail, _delta, _length = _bone_points(arm, bone)
        world = _bone_world_rotation(arm, bone).to_matrix().to_4x4()
        world.translation = (head + tail) * 0.5
        targets[body.name] = (world, head, tail)

    root_targets = {}
    for anchor in anchors:
        root = arm.pose.bones[anchor["rbs_bone"]]
        world = _bone_world_rotation(arm, root).to_matrix().to_4x4()
        world.translation = _bone_points(arm, root)[1]
        root_targets[root.name] = world
        anchor.matrix_world = world
        # A chain built in a posed frame can have a non-neutral follow offset.
        # Rebase it or the next depsgraph update will undo the reset.
        follow = arm.pose.bones.get(anchor.get("rbs_follow_bone", ""))
        base = arm.matrix_world @ follow.matrix if follow else arm.matrix_world
        anchor["rbs_root_follow_matrix"] = _flatten_matrix(base.inverted_safe() @ world)
        anchor["rbs_sync_anchor_matrix"] = _flatten_matrix(world)
        # Only dynamic bodies are released when the timeline moves.
        for key in ("rbs_initial_follow_pending", "rbs_initial_follow_frame"):
            if key in anchor:
                del anchor[key]

    for body in bodies:
        world, head, tail = targets[body.name]
        body.matrix_world = world
        # Recompute the hidden driver offsets, including inherited scale.
        inverse = world.inverted_safe()
        for key, point in (("rbs_head_target_name", head), ("rbs_tail_target_name", tail)):
            driver = scene.objects.get(body.get(key, ""))
            if (driver and driver.parent == body and driver.get("rbs_generated")
                    and driver.get("rbs_kind") == "DRIVER" and driver.get("rbs_armature") == arm.name):
                driver.location = inverse @ point

    for obj in helpers:
        if obj.get("rbs_kind") == "ROOT_FOLLOW":
            # On a curved chain, tracking the first child's center would
            # rotate the root as soon as its DAMPED_TRACK is unmuted. Aim
            # along the cleared root until normal frame updates resume.
            target = root_targets.get(obj.get("rbs_bone", ""))
            if target is not None:
                obj.matrix_world = target
        if obj.get("rbs_kind") != "CONSTRAINT" or obj.rigid_body_constraint is None:
            continue
        child = obj.rigid_body_constraint.object2
        if child is None or child.name not in targets:
            continue
        world, head, _tail = targets[child.name]
        # Root joints must remain parented even with Blender's .001 suffix.
        if obj.parent is not None and not _is_root_joint_object(obj):
            obj.parent = None
        pivot = world.copy() if obj.get("rbs_joint_aligned") else obj.matrix_world.copy()
        pivot.translation = head
        obj.matrix_world = pivot

    reset_distance_limits_for_armature(arm, objects=helpers)
    objects = bodies + anchors + helpers
    _normalize_rigid_body_animation(arm.name, objects=objects)
    # Mid-simulation Bullet otherwise immediately replaces the new world
    # transforms with its old point-cache sample. Use the existing one-frame
    # hand-off. A bake also releases these bodies before it starts.
    world = scene.rigidbody_world
    if world and world.enabled and scene.frame_current_final > world.point_cache.frame_start:
        for obj in objects:
            if obj.get("rbs_kind") in {"BODY", "DISTANCE_LINK"} and obj.rigid_body:
                obj.rigid_body.kinematic = True
                obj["rbs_initial_follow_frame"] = int(scene.frame_current)
                obj["rbs_initial_follow_pending"] = True
        _rebuild_follow_object_cache()


class _ResetChainPose:
    """Both manual reset buttons use the same chain-only operation."""
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        arm = context.object
        return arm is not None and arm.type == "ARMATURE" and arm.mode != "EDIT"

    @classmethod
    def description(cls, context, _properties):
        return _ui_text(
            context,
            "重置当前骨架所有刚体链（含链根）的位置、旋转和缩放，再对齐刚体。保留其他骨骼和所有关键帧",
            "Clear local transforms on all rigid-body chains of this armature, including roots, "
            "then align the bodies. Keep other bones and all keyframes",
        )

    def execute(self, context):
        from .bake import has_bake, _resume_bullet_world
        from .gpu_solver import reset_active_gpu_session

        arm, scene = context.object, context.scene
        if has_bake(scene) or _rigid_body_cache_is_baking(scene) or scene.rbs_settings.frames_bake_running:
            self.report({"WARNING"}, _ui_text(context, "烘焙中或已有缓存，无法重置", "Cannot reset during a bake or with a baked cache"))
            return {"CANCELLED"}
        bodies, anchors, helpers = _chain_pose_targets(scene, arm)
        if not bodies:
            self.report({"WARNING"}, _ui_text(context, "当前骨架没有可重置的刚体链", "No rigid-body chains on this armature"))
            return {"CANCELLED"}

        if scene.rbs_settings.solver_backend == "BULLET_CPU":
            _resume_bullet_world(scene, arm)
        names = {obj["rbs_bone"] for obj in bodies + anchors}
        bones = [arm.pose.bones[name] for name in names]
        drivers = [
            con for bone in bones for con in bone.constraints
            if not con.mute and con.name.startswith((f"{PREFIX}SIMULATION", DAMPED_FOLLOW_PREFIX))
        ]
        with _suspend_follow_handlers():
            try:
                for con in drivers:
                    con.mute = True
                # Direct channel writes ignore selection and auto-keying. Do not
                # frame_set here: it would reapply animation before we sample.
                for bone in bones:
                    for channel, value in _NEUTRAL_CHANNELS.items():
                        setattr(bone, channel, value)
                context.view_layer.update()
                reset_active_gpu_session(scene, arm, bones)
                _reset_chain_proxies(scene, arm, bodies, anchors, helpers)
                _remember_reset_range(scene, arm, bodies + anchors)
                context.view_layer.update()
            finally:
                for con in drivers:
                    con.mute = False
                context.view_layer.update()

        self.report({"INFO"}, _ui_text(
            context,
            f"已重置 {len(names)} 根刚体链骨骼，对齐 {len(bodies)} 个刚体",
            f"Reset {len(names)} chain bones and aligned {len(bodies)} rigid bodies",
        ))
        return {"FINISHED"}


class AYARBS_OT_reset_body_positions(_ResetChainPose, bpy.types.Operator):
    bl_idname = "rbs.reset_body_positions"
    bl_label = "重置刚体位置"


def _bound_subsurf_modifiers(armature):
    """Return subdivision modifiers on meshes bound to ``armature`` (cached)."""
    if armature is None or armature.type != "ARMATURE":
        return []
    cache_key = (armature.name, _UI_CACHE_GENERATION, len(bpy.data.objects))
    cached = _SUBSURF_MODIFIERS_CACHE.get(armature.name)
    if cached is not None and cached[0] == cache_key:
        resolved = []
        valid = True
        for mesh_name, mod_name in cached[1]:
            mesh = bpy.data.objects.get(mesh_name)
            mod = mesh.modifiers.get(mod_name) if mesh is not None else None
            if mod is None or mod.type != "SUBSURF" or not hasattr(mod, "use_limit_surface"):
                valid = False
                break
            resolved.append((mesh, mod))
        if valid:
            return resolved

    modifiers = []
    entries = []
    for mesh in bpy.data.objects:
        if mesh.type != "MESH":
            continue
        if not any(
            modifier.type == "ARMATURE" and modifier.object == armature
            for modifier in mesh.modifiers
        ):
            continue
        for modifier in mesh.modifiers:
            if modifier.type == "SUBSURF" and hasattr(modifier, "use_limit_surface"):
                modifiers.append((mesh, modifier))
                entries.append((mesh.name, modifier.name))
    _SUBSURF_MODIFIERS_CACHE[armature.name] = (cache_key, tuple(entries))
    return modifiers


class AYARBS_OT_optimize_baked_preview(bpy.types.Operator):
    bl_idname = "rbs.optimize_baked_preview"
    bl_label = "优化烘焙预览"
    bl_description = "切换当前骨架绑定网格的细分修改器：按下时关闭使用极限表面，再次点击恢复"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return (
            context.object is not None
            and context.object.type == "ARMATURE"
            and context.scene is not None
        )

    def execute(self, context):
        armature = context.object
        has_rbs_chain = any(
            obj.get("rbs_generated")
            and obj.get("rbs_armature") == armature.name
            and obj.get("rbs_kind") in {"BODY", "ANCHOR"}
            for obj in bpy.data.objects
        )
        if not has_rbs_chain:
            self.report({"WARNING"}, "当前骨架还没有创建刚体链")
            return {"CANCELLED"}

        modifiers = _bound_subsurf_modifiers(armature)
        if not modifiers:
            self.report({"WARNING"}, "没有找到绑定当前骨架且带细分修改器的网格")
            return {"CANCELLED"}

        enable_limit_surface = not any(
            modifier.use_limit_surface for _mesh, modifier in modifiers
        )
        for _mesh, modifier in modifiers:
            modifier.use_limit_surface = enable_limit_surface

        action_text = "启用" if enable_limit_surface else "关闭"
        self.report(
            {"INFO"},
            (
                f"已检查 {len({mesh.name for mesh, _modifier in modifiers})} 个绑定网格，"
                f"{action_text} {len(modifiers)} 个细分修改器的使用极限表面"
            ),
        )
        return {"FINISHED"}


_NON_APPLICABLE_MODIFIER_TYPES = frozenset({
    "ARMATURE",
    "COLLISION",
    "CLOTH",
    "SOFT_BODY",
    "FLUID",
    "DYNAMIC_PAINT",
    "PARTICLE_SYSTEM",
    "PARTICLE_INSTANCE",
})
_APPLICABLE_MODS_CACHE = {}


def _bound_applicable_modifiers(armature):
    """Return ``(no_sk_list, sk_list)`` of bound meshes with viewport-active non-skin modifiers."""
    if armature is None or armature.type != "ARMATURE":
        return [], []
    vl_objs = bpy.context.view_layer.objects if getattr(bpy.context, "view_layer", None) else bpy.data.objects
    no_sk = []
    with_sk = []
    for obj in vl_objs:
        if obj.type != "MESH" or obj.get("rbs_generated"):
            continue
        if not any(m.type == "ARMATURE" and m.object == armature for m in obj.modifiers):
            continue
        mod_names = [
            m.name for m in obj.modifiers
            if m.show_viewport and m.type not in _NON_APPLICABLE_MODIFIER_TYPES
        ]
        if not mod_names:
            continue
        sk = getattr(obj.data, "shape_keys", None)
        if sk is not None and len(getattr(sk, "key_blocks", ())) > 0:
            with_sk.append((obj, mod_names))
        else:
            no_sk.append((obj, mod_names))
    return no_sk, with_sk


def _has_bound_applicable_modifiers(armature):
    """Cached O(1) UI check for whether ``rbs.apply_mesh_modifiers`` has any target."""
    if armature is None or armature.type != "ARMATURE":
        return False
    cache_key = (armature.name, _UI_CACHE_GENERATION, len(bpy.data.objects))
    cached = _APPLICABLE_MODS_CACHE.get(armature.name)
    if cached is not None and cached[0] == cache_key:
        return cached[1]
    no_sk, with_sk = _bound_applicable_modifiers(armature)
    has_any = bool(no_sk or with_sk)
    _APPLICABLE_MODS_CACHE[armature.name] = (cache_key, has_any)
    return has_any


def _find_apply_sk_plugin_fn():
    """Detect ``apply_modifiers_with_shape_keys`` extension and return a callable wrapper."""
    import sys as _sys

    if not hasattr(bpy.types, "OBJECT_OT_apply_modifiers_with_shape_keys"):
        return None
    for mod_name, mod_obj in list(_sys.modules.items()):
        if mod_name.endswith("apply_modifiers_with_shape_keys.functions"):
            fn = getattr(mod_obj, "apply_modifiers_with_shape_keys", None)
            if callable(fn):
                return fn

    def _op_wrapper(context, mod_names):
        try:
            items = [{"name": mn, "apply_modifier": True} for mn in mod_names]
            res = bpy.ops.object.apply_modifiers_with_shape_keys(collection_property=items)
            return (res == {"FINISHED"}, None if res == {"FINISHED"} else f"Operator returned {res}")
        except Exception as exc:
            return False, str(exc)

    return _op_wrapper


def _apply_modifiers_without_shape_keys(context, mesh_obj, mod_names):
    """Apply ``mod_names`` on a mesh without shape keys while keeping ARMATURE/physics intact."""
    if mesh_obj.data is not None and mesh_obj.data.users > 1:
        mesh_obj.data = mesh_obj.data.copy()
    disabled = []
    for m in mesh_obj.modifiers:
        if m.type in _NON_APPLICABLE_MODIFIER_TYPES and m.show_viewport:
            m.show_viewport = False
            disabled.append(m)
    try:
        for o in list(context.selected_objects):
            o.select_set(False)
        mesh_obj.select_set(True)
        context.view_layer.objects.active = mesh_obj
        applied = 0
        for mn in mod_names:
            if mesh_obj.modifiers.get(mn) is not None:
                bpy.ops.object.modifier_apply(modifier=mn)
                applied += 1
        return applied
    finally:
        for m in disabled:
            try:
                m.show_viewport = True
            except ReferenceError:
                pass


class AYARBS_OT_apply_mesh_modifiers(bpy.types.Operator):
    bl_idname = "rbs.apply_mesh_modifiers"
    bl_label = "应用网格修改器（加速预览）"
    bl_description = (
        "将绑定网格上的非蒙皮修改器（如镜像/细分/实体化）安全应用以大幅提升时间轴预览帧率；"
        "自动保留 ARMATURE 蒙皮并检测 apply_modifiers_with_shape_keys 插件保护形态键"
    )
    bl_options = {"REGISTER", "UNDO"}

    include_shape_key_meshes: BoolProperty(
        name="含形态键网格也使用插件应用",
        default=True,
        description="使用 apply_modifiers_with_shape_keys 插件应用含形态键网格的修改器（无损保留形态键）",
    )
    apply_no_sk_only_when_missing_plugin: BoolProperty(
        name="仅应用无形态键网格（保留含形态键网格）",
        default=True,
        description="未检测到 apply_modifiers_with_shape_keys 插件时，仅应用无形态键的网格，完整保留含形态键网格不动",
    )

    @classmethod
    def poll(cls, context):
        return (
            context.object is not None
            and context.object.type == "ARMATURE"
            and context.scene is not None
        )

    def invoke(self, context, _event):
        no_sk, with_sk = _bound_applicable_modifiers(context.object)
        if not no_sk and not with_sk:
            self.report({"INFO"}, "当前骨架绑定的网格没有可应用的非蒙皮修改器")
            return {"CANCELLED"}
        return context.window_manager.invoke_props_dialog(self, width=440)

    def draw(self, context):
        layout = self.layout
        no_sk, with_sk = _bound_applicable_modifiers(context.object)
        has_plugin = _find_apply_sk_plugin_fn() is not None

        warn_box = layout.box()
        wrow = warn_box.row()
        wrow.alert = True
        wrow.label(text="注意：应用修改器不可逆！请先另存/备份当前 .blend 文件", icon="ERROR")
        warn_box.label(text="保留含修改器的旧文件，方便日后回到原版本继续建模优化。")
        if getattr(bpy.data, "is_dirty", False) or not getattr(bpy.data, "filepath", ""):
            drow = warn_box.row()
            drow.alert = True
            drow.label(text="当前工程有未保存改动或尚未保存，建议先 Ctrl+S / 另存为备份！", icon="FILE_TICK")

        info_box = layout.box()
        info_box.label(
            text=f"待处理：无形态键网格 {len(no_sk)} 个 · 含形态键网格 {len(with_sk)} 个（自动保留 ARMATURE 蒙皮）",
            icon="MODIFIER",
        )
        preview = no_sk + with_sk
        for obj, mnames in preview[:8]:
            sk_tag = " [含形态键]" if any(x[0] == obj for x in with_sk) else ""
            info_box.label(text=f"• {obj.name}{sk_tag}: {', '.join(mnames)}", icon="MESH_DATA")
        if len(preview) > 8:
            info_box.label(text=f"… 其余 {len(preview) - 8} 个网格", icon="DOT")

        pol_box = layout.box()
        if with_sk and has_plugin:
            pol_box.label(
                text="已检测到 apply_modifiers_with_shape_keys 插件，将无损保留形态键。",
                icon="CHECKMARK",
            )
            pol_box.prop(self, "include_shape_key_meshes", text="同时应用含形态键网格（保留形态键）")
        elif with_sk and not has_plugin:
            erow = pol_box.row()
            erow.alert = True
            erow.label(text="未检测到 apply_modifiers_with_shape_keys 插件！", icon="ERROR")
            pol_box.label(text="可在「偏好设置 → 获取扩展」搜索安装 Apply modifier with shape keys，或自行手动应用。")
            if no_sk:
                pol_box.prop(
                    self,
                    "apply_no_sk_only_when_missing_plugin",
                    text="仅应用无形态键网格，其余含形态键网格保持不变",
                )
            else:
                pol_box.label(text="当前所有待应用网格均含形态键，为避免覆盖形态键，本次将不会执行。", icon="INFO")
        else:
            pol_box.label(text="所有待应用网格均不含形态键，可直接安全应用。", icon="CHECKMARK")

    def execute(self, context):
        arm = context.object
        no_sk, with_sk = _bound_applicable_modifiers(arm)
        if not no_sk and not with_sk:
            self.report({"INFO"}, "当前骨架绑定的网格没有可应用的非蒙皮修改器")
            return {"CANCELLED"}

        sk_fn = _find_apply_sk_plugin_fn()
        if with_sk and sk_fn is None:
            if not no_sk or not self.apply_no_sk_only_when_missing_plugin:
                self.report(
                    {"WARNING"},
                    "未安装 apply_modifiers_with_shape_keys 插件，已取消应用以保护形态键（请安装该插件或勾选仅应用无形态键网格）",
                )
                return {"CANCELLED"}
            do_no_sk = True
            do_sk = False
        else:
            do_no_sk = True
            do_sk = bool(with_sk and sk_fn is not None and self.include_shape_key_meshes)

        prev_active = context.view_layer.objects.active
        prev_mode = getattr(prev_active, "mode", "OBJECT") if prev_active is not None else "OBJECT"
        prev_selected = list(context.selected_objects)

        applied_meshes = 0
        applied_mods = 0
        skipped_sk = len(with_sk) if not do_sk else 0
        errors = []
        try:
            if prev_active is not None and prev_mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")

            if do_no_sk:
                for mesh_obj, mod_names in no_sk:
                    try:
                        n_app = _apply_modifiers_without_shape_keys(context, mesh_obj, mod_names)
                        if n_app > 0:
                            applied_meshes += 1
                            applied_mods += n_app
                    except Exception as exc:
                        errors.append(f"{mesh_obj.name}: {exc}")

            if do_sk and sk_fn is not None:
                for mesh_obj, mod_names in with_sk:
                    try:
                        if mesh_obj.data is not None and mesh_obj.data.users > 1:
                            mesh_obj.data = mesh_obj.data.copy()
                        for o in list(context.selected_objects):
                            o.select_set(False)
                        mesh_obj.select_set(True)
                        context.view_layer.objects.active = mesh_obj
                        ok, err_msg = sk_fn(context, mod_names)
                        if ok:
                            applied_meshes += 1
                            applied_mods += len(mod_names)
                        else:
                            errors.append(f"{mesh_obj.name}: {err_msg or 'plugin failed'}")
                    except Exception as exc:
                        errors.append(f"{mesh_obj.name}: {exc}")
        finally:
            try:
                for o in list(context.selected_objects):
                    o.select_set(False)
                for o in prev_selected:
                    if o is not None and o.name in context.view_layer.objects:
                        o.select_set(True)
                if prev_active is not None and prev_active.name in context.view_layer.objects:
                    context.view_layer.objects.active = prev_active
                    if prev_mode != "OBJECT" and prev_active.mode != prev_mode:
                        bpy.ops.object.mode_set(mode=prev_mode)
            except (RuntimeError, ReferenceError, TypeError):
                pass
            _APPLICABLE_MODS_CACHE.clear()
            _invalidate_ui_cache()
            bpy.context.view_layer.update()

        msg = f"已应用 {applied_meshes} 个网格共 {applied_mods} 个修改器（保留 ARMATURE 蒙皮）"
        if skipped_sk:
            msg += f"；保留 {skipped_sk} 个含形态键网格"
        if errors:
            msg += f"；失败 {len(errors)} 个（{errors[0]}）"
            self.report({"WARNING"}, msg)
        else:
            self.report({"INFO"}, msg)
        return {"FINISHED"}


class AYARBS_OT_create_damped_follow(bpy.types.Operator):
    bl_idname = "rbs.create_damped_follow"
    bl_label = "创建阻尼跟随"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return (
            context.object is not None
            and context.object.type == "ARMATURE"
            and context.object.mode == "POSE"
            and context.active_pose_bone is not None
        )

    def execute(self, context):
        arm = context.object
        settings = context.scene.rbs_settings
        selected = list(context.selected_pose_bones or [])
        if not selected:
            selected = [context.active_pose_bone]
        created = 0
        updated = 0
        skipped = []
        for pose_bone in selected:
            # A chain root is represented by an ANCHOR, while its first child
            # is the BODY target for the damped follow. Do not reject that
            # valid root merely because an anchor exists for it.
            if _find_body_proxy(arm, pose_bone.name) is not None:
                skipped.append(pose_bone.name)
                continue
            child, target = _first_child_body_proxy(arm, pose_bone)
            if child is None or target is None:
                skipped.append(pose_bone.name)
                continue
            constraint, was_created = _ensure_damped_follow_constraint(
                arm,
                pose_bone,
                target,
                settings.damped_follow_strength,
                overwrite=True,
                chain_id=str(target.get("rbs_chain_id", "")),
            )
            if constraint is None:
                skipped.append(pose_bone.name)
            elif was_created:
                created += 1
            else:
                updated += 1
        if not created and not updated:
            self.report({"WARNING"}, "选中骨骼的第一根子骨骼没有刚体代理，未创建阻尼跟随")
            return {"CANCELLED"}
        from .gpu_solver import hot_reload_active_gpu_params
        hot_reload_active_gpu_params(context, armature=arm)
        message = f"已创建 {created} 个、覆盖 {updated} 个阻尼跟随"
        if skipped:
            message += f"；跳过 {len(skipped)} 根没有第一子骨骼刚体代理的骨骼"
        self.report({"INFO"}, message)
        return {"FINISHED"}

class AYARBS_OT_reset_chain_defaults(bpy.types.Operator):
    bl_idname = "rbs.reset_chain_defaults"
    bl_label = "恢复刚体链默认参数"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.rbs_settings
        from .selection_sync import clear_mixed_fields, suspend_selection_sync_callbacks
        clear_mixed_fields(_CHAIN_PRESET_FIELDS)
        defaults = _BUILTIN_CHAIN_PRESETS["DEFAULT"]
        with suspend_selection_sync_callbacks():
            for name in _CHAIN_PRESET_FIELDS:
                _copy_preset_field(settings, defaults, name, defaults[name])
        settings.chain_preset = "DEFAULT"
        self.report({"INFO"}, "刚体链参数已恢复默认预设")
        return {"FINISHED"}

class AYARBS_OT_add_chain_preset(bpy.types.Operator):
    bl_idname = "rbs.add_chain_preset"
    bl_label = "添加刚体链预设"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.scene is not None and hasattr(context.scene, "rbs_settings")

    def execute(self, context):
        settings = context.scene.rbs_settings
        name = settings.chain_preset_name.strip()
        if not name:
            # An empty name means "overwrite the current preset".  This is
            # useful while tuning a built-in entry: selecting 默认/裙摆/头发/飘带,
            # changing its values, and pressing 添加 stores the result in the
            # scene under its conventional pinyin alias.
            current = settings.chain_preset
            if current == "CURRENT_SELECTION":
                self.report(
                    {"WARNING"},
                    "当前为「当前选中」状态，请输入新预设名称，或先切换到一个预设再覆盖",
                )
                return {"CANCELLED"}
            if current.startswith("USER_"):
                try:
                    preset_index = int(current[5:])
                except (TypeError, ValueError):
                    preset_index = -1
                if not (0 <= preset_index < len(settings.chain_presets)):
                    self.report({"WARNING"}, "当前预设无效，请先选择一个有效预设")
                    return {"CANCELLED"}
                preset = settings.chain_presets[preset_index]
                defaults = _BUILTIN_CHAIN_PRESETS["DEFAULT"]
                for field in _CHAIN_PRESET_FIELDS:
                    _copy_preset_field(preset, settings, field, defaults[field])
                self.report({"INFO"}, f"已覆盖当前刚体链预设：{preset.preset_name or '未命名预设'}")
                return {"FINISHED"}

            if current not in _BUILTIN_CHAIN_PRESETS:
                self.report({"WARNING"}, "请先选择一个刚体链预设")
                return {"CANCELLED"}
            preset_index, preset = _builtin_override(settings, current)
            if preset is None:
                preset = settings.chain_presets.add()
                preset_index = len(settings.chain_presets) - 1
                # Keep the override hidden from the menu while retaining a
                # readable name in the .blend file for future edits.
                preset.preset_name = current.lower()
            defaults = _BUILTIN_CHAIN_PRESETS["DEFAULT"]
            for field in _CHAIN_PRESET_FIELDS:
                _copy_preset_field(preset, settings, field, defaults[field])
            self.report({"INFO"}, f"已覆盖内置预设：{_BUILTIN_CHAIN_PRESETS[current]['label']}")
            return {"FINISHED"}

        # Reusing a name updates its values instead of creating ambiguous menu
        # entries.  The collection is part of the Scene, so it persists with
        # the .blend file without requiring an external preferences file.
        normalized_name = _normalize_preset_name(name)
        preset_index = next(
            (
                index
                for index, item in enumerate(settings.chain_presets)
                if item.preset_name == name
                or (
                    normalized_name
                    in {
                        _normalize_preset_name(value)
                        for aliases in _BUILTIN_PRESET_ALIASES.values()
                        for value in aliases
                    }
                    and _normalize_preset_name(item.preset_name) == normalized_name
                )
            ),
            -1,
        )
        if preset_index < 0:
            preset = settings.chain_presets.add()
            preset_index = len(settings.chain_presets) - 1
        else:
            preset = settings.chain_presets[preset_index]
        preset.preset_name = name
        defaults = _BUILTIN_CHAIN_PRESETS["DEFAULT"]
        for field in _CHAIN_PRESET_FIELDS:
            _copy_preset_field(preset, settings, field, defaults[field])

        # Alias presets are consumed through their Chinese built-in entry and
        # therefore stay hidden from the dropdown.  Keep the enum on that
        # built-in item after saving instead of assigning an unavailable
        # ``USER_*`` value.
        alias_key = next(
            (
                key
                for key, aliases in _BUILTIN_PRESET_ALIASES.items()
                if _normalize_preset_name(name)
                in {_normalize_preset_name(value) for value in aliases}
            ),
            None,
        )
        settings.chain_preset = alias_key or f"USER_{preset_index}"
        settings.chain_preset_name = ""
        self.report({"INFO"}, f"已保存刚体链预设：{name}")
        return {"FINISHED"}

class AYARBS_OT_remove_chain_preset(bpy.types.Operator):
    bl_idname = "rbs.remove_chain_preset"
    bl_label = "删除刚体链预设"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        settings = getattr(getattr(context, "scene", None), "rbs_settings", None)
        return settings is not None and _selected_user_preset_index(settings) >= 0

    def execute(self, context):
        settings = context.scene.rbs_settings
        preset_index = _selected_user_preset_index(settings)
        if preset_index < 0:
            self.report({"WARNING"}, "基础预设不可删除，请先选择用户预设")
            return {"CANCELLED"}

        preset_name = settings.chain_presets[preset_index].preset_name.strip()
        settings.chain_presets.remove(preset_index)
        # The removed USER_<index> enum value is no longer valid.  Selecting a
        # built-in also restores a valid, deterministic parameter state.
        settings.chain_preset = "DEFAULT"
        settings.chain_preset_name = ""
        self.report({"INFO"}, f"已删除刚体链预设：{preset_name or '未命名预设'}")
        return {"FINISHED"}

class AYARBS_OT_toggle_body_proxies(bpy.types.Operator):
    bl_idname = "rbs.toggle_body_proxies"
    bl_label = "快速隐藏/显示当前骨架刚体代理"
    bl_description = "Toggle Body Proxies"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == "ARMATURE"

    def execute(self, context):
        arm = context.object
        settings = context.scene.rbs_settings
        settings.bodies_visible = not settings.bodies_visible
        _set_body_proxy_visibility(arm.name, settings.bodies_visible)
        state = "显示" if settings.bodies_visible else "隐藏"
        self.report({"INFO"}, f"当前骨架的刚体代理已{state}（物理仍然生效）")
        return {"FINISHED"}

def _selected_chain_ids(context, armature):
    """Return ordered unique chain IDs intersecting the selected bones."""
    bone_names = set(_selected_bone_names(context, armature))
    if not bone_names:
        return []
    found = []
    seen = set()
    for obj in bpy.data.objects:
        if not obj.get("rbs_generated") or obj.get("rbs_armature") != armature.name:
            continue
        if obj.get("rbs_kind") not in {"BODY", "ANCHOR"}:
            continue
        if obj.get("rbs_bone") not in bone_names:
            continue
        cid = str(obj.get("rbs_chain_id", "") or "")
        if cid and cid not in seen:
            seen.add(cid)
            found.append(cid)
    return found


def _serialize_presets_payload(settings):
    """Serialize scene user presets (all 24 fields) into a versioned JSON-ready dict."""
    items = []
    defaults = _BUILTIN_CHAIN_PRESETS["DEFAULT"]
    for preset in getattr(settings, "chain_presets", ()):
        name = str(getattr(preset, "preset_name", "") or "").strip()
        if not name:
            continue
        entry = {"preset_name": name}
        for field in _CHAIN_PRESET_FIELDS:
            default_val = defaults[field]
            val = getattr(preset, field, default_val)
            if field == "chain_collision_layers":
                entry[field] = _coerce_preset_layers(val, default_val)
            elif field == "distance_limit_match_mode":
                mode = str(val)
                entry[field] = mode if mode in _VALID_DISTANCE_MATCH_MODES else str(default_val)
            elif isinstance(default_val, bool):
                entry[field] = bool(val)
            elif isinstance(default_val, int):
                entry[field] = int(val)
            elif val is not None:
                entry[field] = float(val)
        items.append(entry)
    return {"schema_version": _PRESET_SCHEMA_VERSION, "presets": items}


def _import_presets_payload(settings, payload):
    """Validate and merge a versioned JSON presets dict into ``settings``."""
    if not isinstance(payload, dict):
        raise ValueError("Preset JSON root must be an object")
    items = payload.get("presets")
    if not isinstance(items, list):
        raise ValueError("Preset JSON must contain a 'presets' list")
    defaults = _BUILTIN_CHAIN_PRESETS["DEFAULT"]
    added = 0
    updated = 0
    for raw in items:
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("preset_name", "") or "").strip()
        if not name:
            continue
        norm = _normalize_preset_name(name)
        target = next(
            (p for p in settings.chain_presets if _normalize_preset_name(p.preset_name) == norm),
            None,
        )
        if target is None:
            target = settings.chain_presets.add()
            target.preset_name = name
            added += 1
        else:
            updated += 1
        for field in _CHAIN_PRESET_FIELDS:
            _copy_preset_field(target, raw, field, defaults[field])
    return added, updated


class AYARBS_OT_pick_chain_settings(bpy.types.Operator):
    """Read parameters and angle limits from the selected rigid-body chain."""

    bl_idname = "rbs.pick_chain_settings"
    bl_label = "吸取选中链参数"
    bl_description = "从当前选中骨骼所属的刚体链读取物理参数与最大旋转角度到面板"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = getattr(context, "object", None)
        return obj is not None and obj.type == "ARMATURE"

    def execute(self, context):
        arm = context.object
        chain_ids = _selected_chain_ids(context, arm)
        if not chain_ids:
            self.report({"WARNING"}, "请先选中一条已生成刚体链中的骨骼")
            return {"CANCELLED"}
        from .selection_sync import CHAIN_SYNC_FIELDS, get_mixed_fields, sync_selection_if_changed
        sync_selection_if_changed(context, force=True, chain_only=True)
        tracked = CHAIN_SYNC_FIELDS + ("chain_collision_layers",)
        mixed = [f for f in tracked if f in get_mixed_fields()]
        if mixed:
            self.report({"INFO"}, f"已从 {len(chain_ids)} 条刚体链读取参数（{len(mixed)} 项不同，已显示为 -）")
        else:
            self.report({"INFO"}, f"已从 {len(chain_ids)} 条刚体链吸取参数")
        return {"FINISHED"}


class AYARBS_OT_apply_chain_settings(bpy.types.Operator):
    """Update parameters and angle limits on existing selected rigid-body chains."""

    bl_idname = "rbs.apply_chain_settings"
    bl_label = "应用参数到选中链"
    bl_description = "将当前面板的物理参数、最大旋转角度与渐变倍率直接应用到选中骨骼所属的已有刚体链，无需删链重建"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = getattr(context, "object", None)
        return obj is not None and obj.type == "ARMATURE"

    def execute(self, context):
        arm = context.object
        settings = context.scene.rbs_settings
        chain_ids = _selected_chain_ids(context, arm)
        if not chain_ids:
            self.report({"WARNING"}, "请先选中至少一条已生成刚体链中的骨骼")
            return {"CANCELLED"}
        cid_set = set(chain_ids)
        bodies_by_chain = {cid: [] for cid in chain_ids}
        joints_by_chain = {cid: [] for cid in chain_ids}
        for obj in bpy.data.objects:
            if not obj.get("rbs_generated") or obj.get("rbs_armature") != arm.name:
                continue
            cid = str(obj.get("rbs_chain_id", "") or "")
            if cid not in cid_set:
                continue
            kind = obj.get("rbs_kind")
            if kind == "BODY" and obj.rigid_body is not None:
                bodies_by_chain[cid].append(obj)
            elif kind == "CONSTRAINT" and obj.rigid_body_constraint is not None:
                joints_by_chain[cid].append(obj)

        from .selection_sync import (
            CHAIN_SYNC_FIELDS,
            get_mixed_fields,
            mark_selection_synced,
            read_chain_params,
        )
        mixed_fields = get_mixed_fields()
        any_chain_mixed = any(f in mixed_fields for f in CHAIN_SYNC_FIELDS)

        updated_bodies = 0
        updated_joints = 0
        for cid in chain_ids:
            bodies = bodies_by_chain.get(cid) or []
            if not bodies:
                continue
            chain_joints = joints_by_chain.get(cid) or []
            eff = {f: getattr(settings, f) for f in CHAIN_SYNC_FIELDS}
            if any_chain_mixed:
                existing = read_chain_params(arm, cid, bodies, chain_joints)
                for f in CHAIN_SYNC_FIELDS:
                    if f in mixed_fields and f in existing:
                        eff[f] = existing[f]

            eff_radius = float(eff["chain_radius"])
            eff_length_scale = float(eff["body_length_scale"])
            eff_mass = float(eff["mass"])
            eff_lin_damp = float(eff["linear_damping"])
            eff_ang_damp = float(eff["angular_damping"])
            eff_follow = float(eff["follow_strength"])
            eff_spring_stiff = float(eff["spring_stiffness"])
            eff_spring_damp = float(eff["spring_damping"])
            taper_radius_tip = float(eff["taper_radius_tip"])
            taper_mass_tip = float(eff["taper_mass_tip"])
            taper_stiff_tip = float(eff["taper_stiffness_tip"])
            taper_swing_tip = float(eff["taper_swing_tip"])
            use_angle_limit = bool(eff["use_angle_limit"])
            base_swing = float(eff["max_swing_angle"])
            base_twist = float(eff["max_twist_angle"])
            use_pose_clamp = bool(eff["use_pose_angle_clamp"])
            ang_spring_scale = float(eff["angular_spring_scale"])
            follow = max(min(eff_follow, 1.0), 0.05)
            damp_factor = _safe_root_damping_factor(follow)

            # Preserve bone chain order even for legacy chains lacking rbs_chain_index.
            bone_order = {}
            parts = cid.split("|")
            if len(parts) >= 3:
                for idx, name in enumerate(parts[2].split(",")):
                    bone_order[name] = idx
            bodies.sort(key=lambda o: int(o.get("rbs_chain_index", bone_order.get(str(o.get("rbs_bone", "")), 0))))
            n_chain = len(bodies)
            index_by_body_name = {}
            seg_params = {}
            for index, body in enumerate(bodies):
                t = index / max(n_chain - 1, 1)
                seg_radius = _lerp_taper(eff_radius, taper_radius_tip, t, min_value=0.001)
                seg_mass = _lerp_taper(eff_mass, taper_mass_tip, t, min_value=0.001)
                seg_stiff_ui = _lerp_taper(eff_spring_stiff, taper_stiff_tip, t, min_value=0.1, max_value=100.0)
                seg_swing, seg_twist = _clamp_swing_twist_rad(
                    _lerp_taper(base_swing, taper_swing_tip, t, min_value=0.0),
                    base_twist,
                )
                index_by_body_name[body.name] = index
                seg_params[index] = (seg_stiff_ui, seg_swing, seg_twist)
                rb = body.rigid_body
                rb.mass = seg_mass
                rb.linear_damping = eff_lin_damp
                rb.angular_damping = eff_ang_damp
                _configure_collision_contact(rb, seg_radius)
                full_length = float(body.get("rbs_full_length", 0.0))
                pb = arm.pose.bones.get(str(body.get("rbs_bone", "")))
                if full_length <= 0.0 and pb is not None:
                    full_length = float(_bone_points(arm, pb)[3])
                    if full_length > 0.0:
                        body["rbs_full_length"] = full_length
                if full_length > 0.0 and body.data is not None:
                    proxy_len = max(full_length * min(max(eff_length_scale, 0.1), 1.0), 0.001)
                    if _rebuild_box_mesh_vertices(body.data, seg_radius, proxy_len, -proxy_len * 0.5):
                        _refresh_rigidbody_collision_shape(body, rb.collision_shape, update=False)
                body["rbs_chain_index"] = int(index)
                body["rbs_chain_length"] = int(n_chain)
                body["rbs_radius"] = seg_radius
                body["rbs_base_radius"] = eff_radius
                body["rbs_base_mass"] = eff_mass
                body["rbs_length_scale"] = eff_length_scale
                body["rbs_follow_strength"] = eff_follow
                body["rbs_spring_stiffness_ui"] = eff_spring_stiff
                body["rbs_spring_damping_ui"] = eff_spring_damp
                body["rbs_angular_spring_scale"] = ang_spring_scale
                body["rbs_use_angle_limit"] = use_angle_limit
                body["rbs_base_swing_rad"] = base_swing
                body["rbs_base_twist_rad"] = base_twist
                body["rbs_use_pose_angle_clamp"] = use_pose_clamp
                body["rbs_taper_radius_tip"] = taper_radius_tip
                body["rbs_taper_mass_tip"] = taper_mass_tip
                body["rbs_taper_stiffness_tip"] = taper_stiff_tip
                body["rbs_taper_swing_tip"] = taper_swing_tip
                updated_bodies += 1

                pb = arm.pose.bones.get(str(body.get("rbs_bone", "")))
                if pb is not None:
                    head_name = str(body.get("rbs_head_target_name", "") or f"{PREFIX}DRIVER_{arm.name}_{pb.name}_HEAD")
                    head_target = bpy.data.objects.get(head_name)
                    _apply_pose_angle_clamp(
                        arm,
                        pb,
                        use_pose_clamp,
                        seg_swing,
                        seg_twist,
                        keep_connected=True,
                        head_target=head_target,
                    )

            for joint in chain_joints:
                con = joint.rigid_body_constraint
                child = con.object2
                idx = index_by_body_name.get(child.name, int(joint.get("rbs_chain_index", 0))) if child else 0
                seg_stiff_ui, seg_swing, seg_twist = seg_params.get(idx, (eff_spring_stiff, base_swing, base_twist))
                is_root = _is_root_joint_object(joint)
                if is_root:
                    lin_stiff = seg_stiff_ui * SPRING_PARAMETER_SCALE * follow
                    lin_damp = eff_spring_damp * SPRING_PARAMETER_SCALE * damp_factor
                else:
                    lin_stiff = seg_stiff_ui * SPRING_PARAMETER_SCALE
                    lin_damp = eff_spring_damp * SPRING_PARAMETER_SCALE
                ang_stiff = lin_stiff * ang_spring_scale
                ang_damp = lin_damp * ang_spring_scale
                use_ang_spring = ang_stiff > 1e-6 or ang_damp > 1e-6
                for axis in "xyz":
                    setattr(con, f"spring_stiffness_{axis}", lin_stiff)
                    setattr(con, f"spring_damping_{axis}", lin_damp)
                    setattr(con, f"use_spring_ang_{axis}", use_ang_spring)
                    setattr(con, f"spring_stiffness_ang_{axis}", ang_stiff)
                    setattr(con, f"spring_damping_ang_{axis}", ang_damp)
                # Values above are a fresh preset, independent of prior calibration.
                if _BULLET_ORIGINAL_ANGLES in joint:
                    del joint[_BULLET_ORIGINAL_ANGLES]
                _set_bullet_drape(joint, settings.solver_backend == "BULLET_CPU" and settings.bullet_natural_drape)
                # Align legacy unaligned joints to their child bone axis when enabling limits.
                if use_angle_limit and not joint.get("rbs_joint_aligned") and child is not None:
                    child_pb = arm.pose.bones.get(str(child.get("rbs_bone", "")))
                    if child_pb is not None:
                        world = _bone_world_rotation(arm, child_pb).to_matrix().to_4x4()
                        world.translation = joint.matrix_world.translation.copy()
                        joint.matrix_world = world
                        joint["rbs_joint_aligned"] = True
                _apply_constraint_angle_limits(joint, use_angle_limit, seg_swing, seg_twist)
                updated_joints += 1

            # Update root damped-follow influence for this chain specifically.
            for pb in arm.pose.bones:
                for con in pb.constraints:
                    if con.type == "DAMPED_TRACK" and con.name.startswith(DAMPED_FOLLOW_PREFIX):
                        target = getattr(con, "target", None)
                        if target is None:
                            continue
                        t_cid = str(target.get("rbs_chain_id", "") or "")
                        if not t_cid:
                            src_body = bpy.data.objects.get(str(target.get("rbs_source_body", "") or ""))
                            if src_body is not None:
                                t_cid = str(src_body.get("rbs_chain_id", "") or "")
                        if t_cid == cid:
                            con.influence = max(0.0, min(eff_follow, 1.0))

        bpy.context.view_layer.update()
        _invalidate_ui_cache()
        from .gpu_solver import hot_reload_active_gpu_params
        hot_reload_active_gpu_params(context, armature=arm)
        mark_selection_synced(context)
        self.report(
            {"INFO"},
            f"已更新 {len(chain_ids)} 条刚体链：{updated_bodies} 个刚体代理、{updated_joints} 个关节（若有旧缓存请重新烘焙）",
        )
        return {"FINISHED"}


class AYARBS_OT_toggle_physics_mute(bpy.types.Operator):
    """Temporarily mute or restore RBS bone-driver constraints on the active armature."""

    bl_idname = "rbs.toggle_physics_mute"
    bl_label = "启用/静音物理驱动"
    bl_description = "可逆地临时静音或恢复当前骨架的刚体模拟约束，便于 K 帧调整姿态（不删除代理与缓存）"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = getattr(context, "object", None)
        return obj is not None and obj.type == "ARMATURE"

    def execute(self, context):
        arm = context.object
        currently_muted = bool(arm.get("rbs_physics_muted", False))
        # Avoid fighting constraints already muted by Bake to Frames.
        from . import segments
        baked_muted = set() if segments.missing_action(context.scene, arm) else {
            (str(item[0]), str(item[1]), str(item[2]))
            for item in _read_scene_json_list(context.scene, "rbs_frames_muted_constraints")
            if isinstance(item, (list, tuple)) and len(item) >= 3
        }
        changed = 0
        if not currently_muted:
            saved = []
            for pb in arm.pose.bones:
                for con in pb.constraints:
                    if not con.name.startswith((f"{PREFIX}SIMULATION", DAMPED_FOLLOW_PREFIX)):
                        continue
                    if con.mute:
                        continue
                    if (arm.name, pb.name, con.name) in baked_muted:
                        continue
                    con.mute = True
                    saved.append([pb.name, con.name])
                    changed += 1
            if not changed:
                self.report({"WARNING"}, "当前骨架没有可静音的活跃物理驱动约束")
                return {"CANCELLED"}
            arm["rbs_physics_muted"] = True
            arm["rbs_physics_muted_list"] = saved
            _invalidate_ui_cache()
            bpy.context.view_layer.update()
            self.report({"INFO"}, f"已临时静音 {changed} 个物理驱动约束（可随时恢复）")
            return {"FINISHED"}

        saved = list(arm.get("rbs_physics_muted_list") or [])
        for entry in saved:
            if len(entry) < 2:
                continue
            pb = arm.pose.bones.get(str(entry[0]))
            con = pb.constraints.get(str(entry[1])) if pb is not None else None
            if con is not None and (arm.name, pb.name, con.name) not in baked_muted:
                con.mute = False
                changed += 1
        arm["rbs_physics_muted"] = False
        if "rbs_physics_muted_list" in arm:
            del arm["rbs_physics_muted_list"]
        _invalidate_ui_cache()
        bpy.context.view_layer.update()
        self.report({"INFO"}, f"已恢复 {changed} 个物理驱动约束")
        return {"FINISHED"}


class AYARBS_OT_export_chain_presets(bpy.types.Operator, _ExportHelper):
    """Export custom chain presets to a cross-project JSON file."""

    bl_idname = "rbs.export_chain_presets"
    bl_label = "导出预设 JSON"
    bl_description = "将当前场景的自定义刚体链预设导出为 JSON 文件以便跨工程复用"
    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    def execute(self, context):
        settings = getattr(context.scene, "rbs_settings", None)
        if settings is None:
            self.report({"ERROR"}, "缺少插件设置")
            return {"CANCELLED"}
        payload = _serialize_presets_payload(settings)
        if not payload["presets"]:
            self.report({"WARNING"}, "当前场景没有可导出的自定义预设")
            return {"CANCELLED"}
        path = Path(self.filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self.report({"INFO"}, f"已导出 {len(payload['presets'])} 个预设到 {path.name}")
        return {"FINISHED"}


class AYARBS_OT_import_chain_presets(bpy.types.Operator, _ImportHelper):
    """Import custom chain presets from a JSON file."""

    bl_idname = "rbs.import_chain_presets"
    bl_label = "导入预设 JSON"
    bl_description = "从 JSON 文件导入刚体链预设到当前场景（同名覆盖，缺失字段回退默认值）"
    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = getattr(context.scene, "rbs_settings", None)
        if settings is None:
            self.report({"ERROR"}, "缺少插件设置")
            return {"CANCELLED"}
        path = Path(self.filepath)
        if not path.is_file():
            self.report({"ERROR"}, f"找不到预设文件：{path}")
            return {"CANCELLED"}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            added, updated = _import_presets_payload(settings, payload)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            self.report({"ERROR"}, f"导入预设失败：{exc}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"预设导入完成：新增 {added} 个，更新 {updated} 个")
        return {"FINISHED"}


class AYARBS_OT_remove_chain(bpy.types.Operator):
    bl_idname = "rbs.remove_chain"
    bl_label = "删除刚体链"
    bl_options = {"REGISTER", "UNDO"}

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        arm = context.object if context.object and context.object.type == "ARMATURE" else None
        if arm is None:
            self.report({"WARNING"}, "请先选择一个骨架")
            return {"CANCELLED"}
        with _preserve_object_mode(context, arm):
            chain_ids = {
                str(obj.get("rbs_chain_id", ""))
                for obj in bpy.data.objects
                if obj.get("rbs_generated")
                and obj.get("rbs_armature") == arm.name
                and obj.get("rbs_kind") == "ANCHOR"
                and obj.get("rbs_chain_id")
            }
            for chain_id in chain_ids:
                _remove_chain_damped_follow(arm, chain_id)
            _remove_generated(
                arm.name,
                object_kinds=CHAIN_OBJECT_KINDS | DISTANCE_OBJECT_KINDS,
                constraint_prefixes=(f"{PREFIX}SIMULATION",),
            )
            _restore_colliders_on_unsimulated_bones(arm)
            _sync_collider_layers(arm.name)
            _rebuild_follow_object_cache()
        if "rbs_physics_muted" in arm:
            del arm["rbs_physics_muted"]
        if "rbs_physics_muted_list" in arm:
            del arm["rbs_physics_muted_list"]
        _invalidate_ui_cache()
        from .gpu_solver import refresh_active_gpu_session
        refresh_active_gpu_session(context, armature=arm)
        self.report({"INFO"}, "已删除当前骨架的刚体链")
        return {"FINISHED"}

class AYARBS_OT_remove_chain_selected(bpy.types.Operator):
    bl_idname = "rbs.remove_chain_selected"
    bl_label = "删除选中骨骼刚体"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = context.object if context.object and context.object.type == "ARMATURE" else None
        if arm is None:
            self.report({"WARNING"}, "请先选择一个骨架")
            return {"CANCELLED"}
        bone_names = _selected_bone_names(context, arm)
        if not bone_names:
            self.report({"WARNING"}, "请在姿态模式下选择需要删除刚体的骨骼")
            return {"CANCELLED"}
        removed = 0
        removed_bones = 0
        with _preserve_object_mode(context, arm):
            for bone_name in bone_names:
                count = _remove_selected_chain_generated(arm, bone_name)
                if count:
                    removed += count
                    removed_bones += 1
            _remove_chain_damped_follow(arm, bone_names=set(bone_names))
            _sync_collider_layers(arm.name)
            _rebuild_follow_object_cache()
        _invalidate_ui_cache()
        if not removed:
            self.report({"WARNING"}, "选中的骨骼没有找到刚体链生成内容")
            return {"CANCELLED"}
        from .gpu_solver import refresh_active_gpu_session
        refresh_active_gpu_session(context, armature=arm)
        self.report({"INFO"}, f"已删除 {removed_bones} 根选中骨骼的刚体绑定（共移除 {removed} 个生成对象）")
        return {"FINISHED"}
