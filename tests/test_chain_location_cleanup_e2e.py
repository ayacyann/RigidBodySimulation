"""Test the reviewed legacy position-key cleanup in a disposable Blender scene."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_gpu_bake_cache_e2e import CHAIN, _curves, _keys, bridge  # noqa: E402


def main():
    addon = bridge._load_addon()
    from RigidBodySimulation.modules import frames

    arm, _ = bridge._build_test_rig()
    scene = bpy.context.scene
    settings = scene.rbs_settings
    settings.bake_frame_start, settings.bake_frame_end = 0, 8
    bridge._select_pose_bones(arm, CHAIN)
    assert bpy.ops.rbs.build_chain() == {"FINISHED"}
    for name in (*CHAIN, "Head"):
        bone = arm.pose.bones[name]
        for frame in range(9):
            bone.location = (1e-7, 0.0, -1e-7)
            for prop in ("location", "rotation_quaternion", "scale"):
                bone.keyframe_insert(prop, frame=frame)
        if name != CHAIN[0]:
            bone.location = (1, 0, 0)
            for frame in (9, 30):
                bone.keyframe_insert("location", frame=frame)
    for curve in _curves(arm):
        if curve.data_path.endswith(".location"):
            curve.mute = True
        for point in curve.keyframe_points:
            point.interpolation = "LINEAR" if point.co.x < 8 else "CONSTANT"

    def tip_x():
        return _curves(arm).find(arm.pose.bones[CHAIN[2]].path_from_id("location"), index=0)

    def candidates():
        return set(frames._chain_location_runs(scene, arm, 0, 8))

    assert candidates() == set(CHAIN)
    tip_x().lock = True
    assert candidates() == set(CHAIN[:2])
    tip_x().lock = False
    tip_x().keyframe_points[2].interpolation = "BEZIER"
    assert candidates() == set(CHAIN[:2])
    tip_x().keyframe_points[2].interpolation = "LINEAR"
    tip_x().keyframe_points[2].co.y = 0.04  # Keep the entire XYZ triplet.
    assert candidates() == set(CHAIN[:2])
    bridge._select_pose_bones(arm, ["Head"])
    before = _keys(arm)
    assert bpy.ops.rbs.cleanup_chain_location_keys() == {"CANCELLED"}
    assert _keys(arm) == before

    # Exercise the dialog in background mode, substituting only the window.
    operator = frames.AYARBS_OT_cleanup_chain_location_keys
    preview = SimpleNamespace(report=Mock(), layout=Mock())
    preview._review = lambda ctx: operator._review(preview, ctx)
    context = SimpleNamespace(scene=scene, object=arm, window_manager=Mock())
    context.window_manager.invoke_props_dialog.return_value = {"RUNNING_MODAL"}
    assert operator.invoke(preview, context, None) == {"RUNNING_MODAL"}
    operator.draw(preview, context)
    assert preview.layout.label.called and _keys(arm) == before
    settings.bake_frame_end = 7
    assert operator.execute(preview, context) == {"CANCELLED"}
    assert _keys(arm) == before
    settings.bake_frame_end = 8
    assert operator.invoke(preview, context, None) == {"RUNNING_MODAL"}
    assert operator.execute(preview, context) == {"FINISHED"}
    assert not candidates()
    after = _keys(arm)
    paths = {arm.pose.bones[name].path_from_id("location") for name in CHAIN[:2]}
    expected = {}
    for key, points in before.items():
        if key[0] in paths:
            points = tuple(p for p in points if p[0][0] > 8)
        if points:
            expected[key] = points
    assert after == expected
    assert operator.invoke(preview, context, None) == {"CANCELLED"}
    assert bpy.ops.rbs.delete_rigid_chain_frames() == {"CANCELLED"}
    print("CHAIN_LOCATION_CLEANUP_OK", bpy.app.version_string)
    addon.unregister()


if __name__ == "__main__":
    main()
