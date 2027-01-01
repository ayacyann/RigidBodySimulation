"""v1.1.3 feature module; class bodies are kept behavior-compatible."""
from .core import *


def _collider_mesh(name, shape, radius, length):
    if shape == "BOX":
        return _make_box_mesh(name, radius, length, -length * 0.5)
    if shape == "CAPSULE":
        cylinder = max(length - 2.0 * radius, 0.001)
        return _make_capsule_mesh(name, radius, cylinder, start_y=-cylinder * 0.5)

    # Build spheres without changing the active object or the user's collection.
    import bmesh
    bm = bmesh.new()
    try:
        bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=radius)
        mesh = bpy.data.meshes.new(name + "_Mesh")
        bm.to_mesh(mesh)
        mesh["rbs_generated"] = True
        return mesh
    finally:
        bm.free()


class AYARBS_OT_add_colliders(bpy.types.Operator):
    bl_idname = "rbs.add_colliders"
    bl_label = "为选中骨骼添加碰撞体"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.object is not None and context.object.type == "ARMATURE" and context.object.mode == "POSE"

    def execute(self, context):
        arm = context.object
        selected = [pb for pb in context.selected_pose_bones or () if pb.id_data == arm]
        if not selected:
            self.report({"WARNING"}, "请在姿态模式下选择需要作为碰撞体的骨骼")
            return {"CANCELLED"}
        settings = context.scene.rbs_settings
        collider_layers = _proxy_layer_union(arm.name)
        from .selection_sync import is_field_mixed, mark_selection_synced
        shape_mixed = is_field_mixed("collider_shape")
        radius_mixed = is_field_mixed("collider_radius")
        created = []
        replacements = []
        with _suspend_follow_handlers(), _preserve_object_mode(context, arm):
            try:
                root = _collection(ROOT_COLLECTION)
                collider_coll = _collection(COLLIDERS_COLLECTION, root)
                # _ensure_world also migrates existing chains across the file.
                # Only initialize missing world data for this scene.
                world = context.scene.rigidbody_world
                if world is None:
                    bpy.ops.rigidbody.world_add()
                    world = context.scene.rigidbody_world
                    if world is None:
                        raise RuntimeError("无法创建刚体世界")
                    world.collection = root
                    _configure_rigidbody_world_contact()
                elif world.collection is None:
                    world.collection = root

                selected_names = {pb.name for pb in selected}
                existing_colliders = {}
                for old in bpy.data.objects:
                    if (old.get("rbs_kind") == "COLLIDER"
                            and old.get("rbs_armature") == arm.name
                            and old.get("rbs_bone") in selected_names):
                        existing_colliders.setdefault(old["rbs_bone"], []).append(old)
                for pb in selected:
                    olds = existing_colliders.pop(pb.name, ())
                    bone_shape = str(settings.collider_shape)
                    bone_radius = float(settings.collider_radius)
                    manual_layers = None
                    if olds:
                        first_old = olds[0]
                        # Rebuilding a collider's shape replaces the object and its custom properties.
                        if first_old.rigid_body is not None and _has_manual_collider_layers(first_old):
                            manual_layers = tuple(first_old.rigid_body.collision_collections)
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
                    head, tail, _, length = _bone_points(arm, pb)
                    name = f"{PREFIX}COLLIDER_{arm.name}_{pb.name}"
                    mesh = _collider_mesh(name, bone_shape, bone_radius, length)
                    obj = bpy.data.objects.new(name, mesh)
                    created.append(obj)
                    if bone_shape != "SPHERE":
                        obj.rotation_mode = "QUATERNION"
                        rotation = _bone_world_rotation(arm, pb)
                        if bone_shape == "CAPSULE":
                            rotation = rotation @ Quaternion((1.0, 0.0, 0.0), -pi * 0.5)
                        obj.rotation_quaternion = rotation
                    obj.location = (head + tail) * 0.5
                    collider_coll.objects.link(obj)
                    root.objects.link(obj)
                    if world.collection not in {root, collider_coll}:
                        world.collection.objects.link(obj)
                    context.view_layer.update()
                    # Evaluate only the new collider if the physics hierarchy is
                    # excluded. Never unexclude it or activate its other objects.
                    if obj.name not in context.view_layer.objects:
                        context.scene.collection.objects.link(obj)
                        context.view_layer.update()
                    world_matrix = obj.matrix_world.copy()
                    obj["rbs_initial_world_matrix"] = [value for row in world_matrix for value in row]
                    # Linking to the world usually provides the component directly.
                    if obj.rigid_body is None:
                        with context.temp_override(active_object=obj, object=obj,
                                                   selected_objects=[obj], selected_editable_objects=[obj]):
                            bpy.ops.rigidbody.object_add(type="PASSIVE")
                    rb = obj.rigid_body
                    if rb is None:
                        raise RuntimeError(f"无法为骨骼 {pb.name} 创建被动刚体")
                    rb.type = "PASSIVE"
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
                    obj["rbs_collision_shape"] = bone_shape
                    obj["rbs_collider_radius"] = float(bone_radius)
                    _configure_collision_contact(rb, bone_radius)
                    rb.kinematic = True
                    rb.friction = 0.7
                    rb.restitution = 0.0
                    obj["rbs_generated"] = True
                    obj["rbs_kind"] = "COLLIDER"
                    if manual_layers is None:
                        _set_mask(rb, collider_layers)
                        obj["rbs_collision_bit"] = RBS_COLLISION_BIT
                        obj["rbs_collision_layers"] = list(collider_layers)
                        obj["rbs_collision_layers_manual"] = False
                    else:
                        _apply_layers_to_objects((obj,), manual_layers)
                    obj["rbs_armature"] = arm.name
                    obj["rbs_bone"] = pb.name
                    replacements.append((obj, name, olds))
                context.view_layer.update()
                for obj in created:
                    obj["rbs_collision_dimensions"] = [float(value) for value in obj.dimensions]
                    if obj.name in context.scene.collection.objects and world.collection != context.scene.collection:
                        context.scene.collection.objects.unlink(obj)
                    obj.hide_viewport = not settings.colliders_visible
                    obj.hide_render = not settings.colliders_visible
            except (RuntimeError, TypeError, ValueError) as exc:
                for obj in created:
                    _remove_object_and_orphan_data(obj)
                self.report({"WARNING"}, f"无法添加碰撞体：{exc}")
                return {"CANCELLED"}

            for obj, name, olds in replacements:
                for old in olds:
                    _remove_object_and_orphan_data(old)
                obj.name = name
                obj.data.name = name + "_Mesh"
        _invalidate_ui_cache()
        from .gpu_solver import refresh_active_gpu_colliders
        refresh_active_gpu_colliders(context, arm, {obj.name for obj in created})
        mark_selection_synced(context)
        self.report({"INFO"}, f"已添加 {len(created)} 个被动碰撞体")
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
        from .gpu_solver import refresh_active_gpu_session
        refresh_active_gpu_session(context, armature=arm)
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
        from .gpu_solver import refresh_active_gpu_session
        refresh_active_gpu_session(context, armature=arm)
        message = f"已删除 {removed} 个碰撞体（选中 {len(bone_names)} 根骨骼）"
        if missing:
            message += f"；{len(missing)} 根骨骼没有碰撞体"
        self.report({"INFO"}, message)
        return {"FINISHED"}
