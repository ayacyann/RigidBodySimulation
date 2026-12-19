"""v1.1.3 feature module; class bodies are kept behavior-compatible."""
from .core import *

class AYARBS_OT_add_colliders(bpy.types.Operator):
    bl_idname = "rbs.add_colliders"
    bl_label = "为选中骨骼添加碰撞体"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == "ARMATURE" and context.object.mode == "POSE"

    def execute(self, context):
        arm = context.object
        selected = list(context.selected_pose_bones or [])
        if not selected:
            self.report({"WARNING"}, "请在姿态模式下选择需要作为碰撞体的骨骼")
            return {"CANCELLED"}
        settings = context.scene.rbs_settings
        _ensure_world()
        # Tag proxies from older releases, but never re-layer the chain here: the
        # panel selection decides how proxies collide with each other, and adding
        # an obstacle must not change that.  A collider is an obstacle, so it
        # covers every layer the proxies actually use.
        _normalize_body_collision_masks(arm.name)
        collider_layers = _proxy_layer_union(arm.name)
        from .selection_sync import is_field_mixed, mark_selection_synced
        shape_mixed = is_field_mixed("collider_shape")
        radius_mixed = is_field_mixed("collider_radius")
        _root, _bodies, collider_coll = physics_collections()
        bpy.ops.object.mode_set(mode="OBJECT")
        try:
            with _suspend_follow_handlers():
                _remove_constraint_rigid_bodies()
                count = 0
                created = []
                # Index the existing colliders once.  Scanning every object inside the
                # per-bone loop made adding colliders O(bones x scene), so the more
                # proxies a scene already had, the slower every add became.
                existing_colliders = {}
                for old in list(bpy.data.objects):
                    if old.get("rbs_kind") == "COLLIDER" and old.get("rbs_armature") == arm.name:
                        existing_colliders.setdefault(old.get("rbs_bone"), []).append(old)
                for pb in selected:
                    olds = existing_colliders.pop(pb.name, ())
                    bone_shape = str(settings.collider_shape)
                    bone_radius = float(settings.collider_radius)
                    if olds:
                        first_old = olds[0]
                        if shape_mixed:
                            old_shape = str(first_old.get("rbs_collision_shape", "") or "")
                            if not old_shape and first_old.rigid_body is not None:
                                old_shape = str(first_old.rigid_body.collision_shape)
                            if old_shape in {"BOX", "CAPSULE", "SPHERE"}:
                                bone_shape = old_shape
                        if radius_mixed:
                            if "rbs_collider_radius" in first_old:
                                bone_radius = max(0.001, float(first_old["rbs_collider_radius"]))
                            else:
                                try:
                                    bone_radius = max(0.001, float(_proxy_collision_profile(first_old)[2]))
                                except (AttributeError, RuntimeError, TypeError, ValueError):
                                    pass
                    for old in olds:
                        _remove_object_and_orphan_data(old)
                    head, tail, delta, length = _bone_points(arm, pb)
                    name = f"{PREFIX}COLLIDER_{arm.name}_{pb.name}"
                    if bone_shape == "SPHERE":
                        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=bone_radius, location=(head + tail) * 0.5)
                        obj = context.object
                        obj.name = name
                        if obj.data is not None:
                            obj.data.name = name + "_Mesh"
                            obj.data["rbs_generated"] = True
                    elif bone_shape == "CAPSULE":
                        capsule_cylinder_length = max(
                            length - 2.0 * bone_radius, 0.001
                        )
                        mesh = _make_capsule_mesh(
                            name,
                            bone_radius,
                            capsule_cylinder_length,
                            start_y=-capsule_cylinder_length * 0.5,
                        )
                        obj = bpy.data.objects.new(name, mesh)
                        collider_coll.objects.link(obj)
                        obj.rotation_mode = "QUATERNION"
                        bone_rotation = _bone_world_rotation(arm, pb)
                        obj.rotation_quaternion = bone_rotation @ Quaternion(
                            (1.0, 0.0, 0.0), -pi * 0.5
                        )
                        obj.location = (head + tail) * 0.5
                    else:
                        mesh = _make_box_mesh(
                            name, bone_radius, length, -length * 0.5
                        )
                        obj = bpy.data.objects.new(name, mesh)
                        collider_coll.objects.link(obj)
                        obj.rotation_mode = "QUATERNION"
                        obj.rotation_quaternion = _bone_world_rotation(arm, pb)
                        obj.location = (head + tail) * 0.5
                    if obj.name not in collider_coll.objects:
                        collider_coll.objects.link(obj)
                    for coll in list(obj.users_collection):
                        if coll not in {collider_coll, bpy.data.collections.get(ROOT_COLLECTION)}:
                            coll.objects.unlink(obj)
                    _link_to_physics_root(obj)
                    bpy.context.view_layer.update()
                    world_matrix = obj.matrix_world.copy()
                    obj["rbs_initial_world_matrix"] = [value for row in world_matrix for value in row]
                    rb = _add_rigidbody(obj, "PASSIVE")
                    if _bone_has_simulation_driver(pb):
                        obj.parent = None
                        obj.matrix_world = world_matrix
                        obj["rbs_follow_mode"] = "STATIC_SIMULATED_BONE"
                    else:
                        _parent_to_pose_bone_preserve_world(obj, arm, pb, world_matrix)
                        obj["rbs_follow_mode"] = "BONE"
                    _refresh_rigidbody_collision_shape(
                        obj, bone_shape, update=False
                    )
                    created.append(obj)
                    obj["rbs_collision_shape"] = bone_shape
                    obj["rbs_collider_radius"] = float(bone_radius)
                    _configure_collision_contact(rb, bone_radius)
                    rb.kinematic = True
                    rb.friction = 0.7
                    rb.restitution = 0.0
                    _set_mask(rb, collider_layers)
                    obj["rbs_generated"] = True
                    obj["rbs_kind"] = "COLLIDER"
                    obj["rbs_collision_bit"] = RBS_COLLISION_BIT
                    obj["rbs_armature"] = arm.name
                    obj["rbs_bone"] = pb.name
                    obj.hide_viewport = not settings.colliders_visible
                    obj.hide_render = not settings.colliders_visible
                    count += 1
                if created:
                    bpy.context.view_layer.update()
                    for obj in created:
                        obj["rbs_collision_dimensions"] = [float(value) for value in obj.dimensions]
                _sync_collider_layers(arm.name)
                _stabilize_body_collider_overlaps(arm.name)
        finally:
            if arm.name in bpy.context.view_layer.objects:
                bpy.context.view_layer.objects.active = arm
                arm.select_set(True)
                try:
                    if arm.mode != "POSE":
                        bpy.ops.object.mode_set(mode="POSE")
                except (RuntimeError, TypeError):
                    pass
        _normalize_rigid_body_animation(arm.name)
        _invalidate_ui_cache()
        from .gpu_solver import refresh_active_gpu_session
        refresh_active_gpu_session(context, armature=arm)
        mark_selection_synced(context)
        self.report({"INFO"}, f"已添加 {count} 个被动碰撞体")
        return {"FINISHED"}

class AYARBS_OT_toggle_colliders(bpy.types.Operator):
    bl_idname = "rbs.toggle_colliders"
    bl_label = "快速隐藏/显示碰撞体"
    bl_description = "Toggle Bone Colliders"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.rbs_settings
        arm = context.object if context.object and context.object.type == "ARMATURE" else None
        settings.colliders_visible = not settings.colliders_visible
        visible = settings.colliders_visible
        for obj in bpy.data.objects:
            if not obj.get("rbs_generated") or obj.get("rbs_kind") != "COLLIDER":
                continue
            if arm is not None and obj.get("rbs_armature") != arm.name:
                continue
            _set_display_visibility(obj, visible)
        self.report({"INFO"}, "当前骨架的碰撞体已显示" if visible else "当前骨架的碰撞体已隐藏（物理仍然生效）")
        return {"FINISHED"}

class AYARBS_OT_remove_colliders(bpy.types.Operator):
    bl_idname = "rbs.remove_colliders"
    bl_label = "删除骨骼碰撞体"
    bl_options = {"REGISTER", "UNDO"}

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        arm = context.object if context.object and context.object.type == "ARMATURE" else None
        if arm is None:
            self.report({"WARNING"}, "请先选择一个骨架")
            return {"CANCELLED"}
        with _preserve_object_mode(context, arm):
            _remove_generated(arm.name, object_kinds=frozenset({"COLLIDER"}))
        self.report({"INFO"}, "已删除当前骨架的骨骼碰撞体")
        return {"FINISHED"}

class AYARBS_OT_remove_colliders_selected(bpy.types.Operator):
    bl_idname = "rbs.remove_colliders_selected"
    bl_label = "删除当前骨骼碰撞体"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = context.object if context.object and context.object.type == "ARMATURE" else None
        if arm is None:
            self.report({"WARNING"}, "请先选择一个骨架")
            return {"CANCELLED"}
        bone_names = _selected_bone_names(context, arm)
        if not bone_names:
            self.report({"WARNING"}, "请在姿态模式下选择需要删除碰撞体的骨骼（可多选）")
            return {"CANCELLED"}
        removed = 0
        missing = []
        with _preserve_object_mode(context, arm):
            for bone_name in bone_names:
                count = _remove_selected_colliders(arm, bone_name)
                removed += count
                if not count:
                    missing.append(bone_name)
        if not removed:
            self.report({"WARNING"}, "选中的骨骼都没有碰撞体")
            return {"CANCELLED"}
        message = f"已删除 {removed} 个碰撞体（选中 {len(bone_names)} 根骨骼）"
        if missing:
            message += f"；{len(missing)} 根骨骼没有碰撞体"
        self.report({"INFO"}, message)
        return {"FINISHED"}
