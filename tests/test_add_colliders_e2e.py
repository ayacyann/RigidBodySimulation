"""Exercise selected-bone collider creation and replacement in background Blender.

Run from the add-on checkout:
    blender --background --factory-startup --python-exit-code 1 --python tests/test_add_colliders_e2e.py
"""

import importlib
import sys
import traceback
from pathlib import Path
from unittest.mock import patch

import bpy


sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_blender_e2e import _create_chain_armature, _select_pose_bones


def freeze(value):
    if isinstance(value, bpy.types.ID):
        return value.name, value.as_pointer()
    if hasattr(value, "to_list"):
        return tuple(value.to_list())
    if hasattr(value, "items"):
        return {key: freeze(item) for key, item in value.items()}
    if not isinstance(value, (str, bytes)) and hasattr(value, "__iter__"):
        return tuple(map(freeze, value))
    return value


def physics_properties(component):
    if component is None:
        return None
    return {
        prop.identifier: freeze(getattr(component, prop.identifier))
        for prop in component.bl_rna.properties
        if prop.identifier != "rna_type" and not prop.is_readonly
    }


def object_state(obj):
    return {
        "identity": freeze(obj),
        "mesh": freeze(obj.data),
        "collections": sorted(freeze(coll) for coll in obj.users_collection),
        "custom properties": {key: freeze(value) for key, value in obj.items()},
        "parent": (freeze(obj.parent), obj.parent_type, obj.parent_bone),
        "transform": freeze(obj.matrix_basis),
        "visibility": (obj.hide_viewport, obj.hide_render),
        "rigid body": physics_properties(obj.rigid_body),
        "joint": physics_properties(obj.rigid_body_constraint),
    }


def colliders(arm, bone):
    return [
        obj for obj in bpy.data.objects
        if obj.get("rbs_kind") == "COLLIDER"
        and obj.get("rbs_armature") == arm.name
        and obj.get("rbs_bone") == bone
    ]


def exercise(addon, core, excluded, root_excluded):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    addon.register()
    context = bpy.context
    arm, (hair, legs) = _create_chain_armature(
        "RegressionRig", [("Hair", 3, -3.0, 0.25), ("Leg", 2, 3.0, 0.5)]
    )
    _select_pose_bones(arm, hair, hair[0])
    assert bpy.ops.rbs.build_chain() == {"FINISHED"}
    chain_objects = [
        obj for obj in bpy.data.objects if obj.get("rbs_armature") == arm.name
    ]
    joint = next(obj for obj in chain_objects if obj.get("rbs_kind") == "CONSTRAINT")
    assert joint.rigid_body_constraint.object1 and joint.rigid_body_constraint.object2

    # Create an existing collider on the other leg before introducing the
    # accidental component, so the setup works with the unfixed operator.
    _select_pose_bones(arm, [legs[1]], legs[1])
    assert bpy.ops.rbs.add_colliders() == {"FINISHED"}
    untouched, = colliders(arm, legs[1])

    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    context.view_layer.objects.active = joint
    joint.hide_viewport = False
    joint.hide_set(False)
    joint.select_set(True)
    assert bpy.ops.rigidbody.object_add() == {"FINISHED"}
    assert joint.rigid_body is not None
    joint.rigid_body.mass = 2.75

    # A direct link to any included collection keeps an object in the view
    # layer. Keep the joint only in the world's constraint collection.
    constraints = context.scene.rigidbody_world.constraints
    if context.scene.collection.children.get(constraints.name) is None:
        context.scene.collection.children.link(constraints)
    for collection in tuple(joint.users_collection):
        if collection != constraints:
            collection.objects.unlink(joint)
    layer = context.view_layer.layer_collection.children[constraints.name]
    layer.exclude = excluded
    target = bpy.data.collections[core.COLLIDERS_COLLECTION]
    root_layer = context.view_layer.layer_collection.children[core.ROOT_COLLECTION]
    root_layer.exclude = root_excluded
    context.view_layer.update()
    assert (context.view_layer.objects.get(joint.name) is None) == excluded

    _select_pose_bones(arm, [legs[0]], legs[0])
    settings = context.scene.rbs_settings
    protected = [*chain_objects, untouched]
    watched_collections = set(bpy.data.collections) - {target, context.scene.rigidbody_world.collection}
    collection_state = {
        coll.name: (freeze(coll), sorted(obj.name for obj in coll.objects))
        for coll in watched_collections
    }
    before = {obj.name: object_state(obj) for obj in protected}
    hair_constraints = {
        name: {con.name: physics_properties(con) for con in arm.pose.bones[name].constraints}
        for name in hair
    }

    changes = []
    for shape in ("BOX", "CAPSULE", "SPHERE"):
        settings.collider_shape = shape
        assert context.object == arm and arm.mode == "POSE"
        assert {bone.name for bone in context.selected_pose_bones} == {legs[0]}
        assert bpy.ops.rbs.add_colliders() == {"FINISHED"}
        collider, = colliders(arm, legs[0])
        assert collider.name in target.objects
        assert collider.rigid_body.type == "PASSIVE"
        assert collider.rigid_body.kinematic
        assert collider.rigid_body.collision_shape == shape
        assert (collider.parent, collider.parent_bone) == (arm, legs[0])
        assert collider.get("rbs_collision_shape") == shape
        assert min(collider["rbs_collision_dimensions"]) > 0
        assert set(collider.users_collection) == {target, context.scene.rigidbody_world.collection}
        assert (context.view_layer.objects.get(collider.name) is None) == root_excluded

        assert context.object == arm and arm.mode == "POSE"
        assert {bone.name for bone in context.selected_pose_bones} == {legs[0]}
        assert layer.exclude == excluded and root_layer.exclude == root_excluded
        assert (context.view_layer.objects.get(joint.name) is None) == excluded
        for name, expected in before.items():
            obj = bpy.data.objects.get(name)
            assert obj is not None, f"Unrelated object removed: {name}"
            actual = object_state(obj)
            for field, value in expected.items():
                if actual[field] != value:
                    changes.append(f"{shape}: {name}: unrelated {field} changed")
        assert {
            name: {con.name: physics_properties(con) for con in arm.pose.bones[name].constraints}
            for name in hair
        } == hair_constraints
        for name, expected in collection_state.items():
            coll = bpy.data.collections[name]
            assert (freeze(coll), sorted(obj.name for obj in coll.objects)) == expected, name
        print(f"[OK] joint excluded={excluded}, root excluded={root_excluded}, shape={shape}", flush=True)
    assert not changes, "\n".join(changes)


def exercise_batch(addon):
    """Keep same-named bones on another rig and a custom world untouched."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    addon.register()
    context = bpy.context
    bpy.ops.mesh.primitive_cube_add()
    cube = context.object
    bpy.ops.rigidbody.object_add()
    world = context.scene.rigidbody_world
    custom = world.collection
    world.solver_iterations = 6
    world.substeps_per_frame = 3
    arm, (legs,) = _create_chain_armature("Actor_A", [("Leg", 3, 0, 0.4)])
    other, (other_legs,) = _create_chain_armature("Actor_B", [("Leg", 3, 0, 0.4)])
    _select_pose_bones(other, other_legs[1:], other_legs[1])
    assert bpy.ops.rbs.add_colliders() == {"FINISHED"}
    before = [object_state(colliders(other, bone)[0]) for bone in other_legs[1:]]
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    other.select_set(True)
    _select_pose_bones(arm, legs[1:], legs[1])
    assert bpy.ops.rbs.add_colliders() == {"FINISHED"}
    assert [object_state(colliders(other, bone)[0]) for bone in other_legs[1:]] == before
    created = [obj for obj in bpy.data.objects if obj.get("rbs_armature") == arm.name]
    assert sorted(obj["rbs_bone"] for obj in created) == sorted(legs[1:])
    assert all(obj.name in custom.objects for obj in created)
    assert (world.collection, world.substeps_per_frame, world.solver_iterations) == (custom, 3, 6)
    assert cube.rigid_body and cube.name in custom.objects

    # Fail the second replacement after its mesh and rigid body have been made.
    objects = {obj.as_pointer() for obj in bpy.data.objects}
    meshes = {mesh.as_pointer() for mesh in bpy.data.meshes}
    module = importlib.import_module(f"{addon.__name__}.modules.colliders")
    with patch.object(module, "_configure_collision_contact", side_effect=[None, RuntimeError("test failure")]):
        assert bpy.ops.rbs.add_colliders() == {"CANCELLED"}
    assert context.object == arm and context.mode == "POSE"
    assert objects == {obj.as_pointer() for obj in bpy.data.objects}
    assert meshes == {mesh.as_pointer() for mesh in bpy.data.meshes}
    print("[OK] multiple rigs, custom world and failed batch rollback", flush=True)


def main():
    addon_dir = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(addon_dir.parent))
    addon = importlib.import_module(addon_dir.name)
    core = importlib.import_module(f"{addon.__name__}.modules.core")
    failed = []
    for excluded, root_excluded in ((True, False), (False, False), (True, True)):
        try:
            exercise(addon, core, excluded, root_excluded)
        except Exception:
            failed.append((excluded, root_excluded))
            print(f"[FAIL] joint excluded={excluded}, root excluded={root_excluded}", flush=True)
            traceback.print_exc()
    if failed:
        raise AssertionError(f"Collider scenarios failed (excluded={failed})")
    exercise_batch(addon)


if __name__ == "__main__":
    main()
