"""Blender 5.2 smoke checks for extracted rigs, no physics baking or file writes."""
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))


def camera_cuts(scene, starts):
    cameras = []
    for frame in starts:
        camera = bpy.data.objects.new("Shot", bpy.data.cameras.new("Shot"))
        scene.collection.objects.link(camera)
        scene.timeline_markers.new(camera.name, frame=frame).camera = camera
        cameras.append(camera)
    scene.camera = cameras[0]
    return cameras


def check():
    from test_unity_bridge_e2e import _build_test_rig
    from RigidBodySimulation.modules import segments, frames, gpu_solver

    arm, _ = _build_test_rig()
    scene = bpy.context.scene
    settings = scene.rbs_settings
    scene.frame_start, scene.frame_end = 1, 250
    settings.bake_frame_start, settings.bake_frame_end = 5, 180
    scene["RBS分段烘焙"] = "[[1,80],[81,250],[251,500]]"
    scene.timeline_markers.new("Note", frame=90)
    camera = camera_cuts(scene, [1])[0]
    scene.timeline_markers.new("Same camera", frame=40).camera = camera
    assert segments.navigation(scene, arm) == ((5, 180),)
    assert segments.navigate(scene, arm, "NEXT") is None
    assert gpu_solver._segment_starts(scene) == ()
    camera_cuts(scene, [81, 120])
    assert segments.shot_ranges(scene) == ((1, 80), (81, 250))
    scene["RBS分段烘焙"] = "[[1,99],[100,250]]"
    assert segments.shot_ranges(scene) == ((1, 80), (81, 119), (120, 250))
    scene.timeline_markers.clear()
    assert segments.navigation(scene, arm) == ((5, 180),)

    # A real manually written segment is protected with or without camera markers.
    bone = arm.pose.bones["Hair_01"]
    bone.keyframe_insert("rotation_quaternion", frame=1)
    bone.keyframe_insert("rotation_quaternion", frame=80)
    ad = arm.animation_data
    action, slot = ad.action, ad.action_slot
    frames._flush_baked_metadata(scene, [[arm.name, bone.name, 1, 80, "rotation_quaternion", True]],
                                [[arm.name, bone.name, "RBS_SIMULATION_ROTATION"]])
    frames._remember_written_actions(scene, {"targets": [(arm.name, [bone.name])], "gpu": True})
    assert segments.written_ranges(scene, arm) == ((1, 80),)
    assert segments.append_error(scene, arm, (1, 80))
    ad.action = action.copy()
    other = ad.action
    segments.detach_missing_actions(scene)
    assert not segments.binding_matches(scene, arm)
    assert segments.append_error(scene, arm, (81, 180))
    assert not settings.get("_rbs_detached_1")
    ad.action, ad.action_slot = action, slot
    assert segments.binding_matches(scene, arm)
    assert not segments.append_error(scene, arm, (81, 180))

    # Removing the original Action must not assign its ownership to the new one.
    ad.action = other
    bpy.data.actions.remove(action)
    assert segments.written_ranges(scene, arm) == ()
    assert not frames._window_records(scene, arm, (1, 80))
    assert not segments.append_error(scene, arm, (5, 180))
    segments.detach_missing_actions(scene)
    segments.detach_missing_actions(scene)
    assert settings.get("_rbs_detached_1") and not settings.get("_rbs_detached_2")
    assert segments.navigation(scene, arm) == ((5, 180),)
    assert not scene.get(segments.BONES) and not scene.get(segments.MUTED)
    assert ad.action == other and tuple(other.frame_range) == (1, 80)
    print("SEGMENT_DETECTION_OK", bpy.app.version_string)


if __name__ == "__main__":
    from test_unity_bridge_e2e import _load_addon

    addon = _load_addon()
    try:
        check()
    finally:
        addon.unregister()
