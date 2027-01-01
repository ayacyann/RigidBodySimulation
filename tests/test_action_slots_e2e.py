# Blender 5.2 Action slots must isolate shared animation while querying physics.
import sys
from pathlib import Path
import bpy
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_unity_bridge_e2e import _load_addon


def test_slots():
    from RigidBodySimulation.modules import frames, gpu_solver
    bpy.ops.object.armature_add()
    first = bpy.context.object
    first.pose.bones[0].keyframe_insert("location", frame=1)
    action = first.animation_data.action
    slot1 = first.animation_data.action_slot
    bpy.ops.object.armature_add()
    second = bpy.context.object
    animation = second.animation_data_create()
    animation.action = action
    animation.action_slot = action.slots.new(id_type="OBJECT", name=second.name)
    second.pose.bones[0].keyframe_insert("scale", frame=1)
    for arm, path in [(first, ".location"), (second, ".scale")]:
        curves = frames._frames_curve_collections(arm)
        assert len(curves) == 3 and all(fc.data_path.endswith(path) for _, fc in curves)
        gpu_curves = gpu_solver._get_action_fcurves(action, arm, ensure=False)
        assert len(gpu_curves) == 3 and all(fc.data_path.endswith(path) for fc in gpu_curves)
    animation.action_slot = None
    assert not frames._frames_curve_collections(second)
    assert not gpu_solver._collect_keyed_bone_names(second)
    assert animation.action_slot is None and len(action.slots) == 2
    assert first.animation_data.action_slot == slot1
    assert all(not fc.mute for _, fc in frames._frames_curve_collections(first))
    print("ACTION_SLOTS_OK", bpy.app.version_string, flush=True)


if __name__ == "__main__":
    addon = _load_addon()
    try:
        test_slots()
    finally:
        addon.unregister()
