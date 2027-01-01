"""Blender background smoke test. Only synthetic keys and records, no simulation bake."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_chain_recovery_e2e import OTHER, _driver_list, _rig
from test_gpu_bake_cache_e2e import CHAIN, _curves, _keys, bridge
from test_bake_panel_e2e import inspect_panel

CHANNELS = ("location", "rotation_euler", "rotation_quaternion", "rotation_axis_angle")


def _expected(original, arm, names, start, end):
    paths = {arm.pose.bones[name].path_from_id(prop) for name in names for prop in CHANNELS}
    expect = {}
    for key, points in original.items():
        if key[0] in paths:
            points = tuple(p for p in points if not start <= p[0][0] <= end)
        if points:
            expect[key] = points
    return expect


def check():
    from RigidBodySimulation.modules import chain, frames, segments, panel

    scene, arm, settings = _rig(two=True)
    assert settings.frames_delete_scope == "SELECTED_CHAINS"
    assert settings.frames_bake_scope == "ALL_CHAINS"
    settings.bake_frame_start, settings.bake_frame_end = 289, 653
    settings.bake_preroll_frames = 24
    scene["RBS分段烘焙"] = "[[0,288],[289,653],[654,695]]"
    for pb in arm.pose.bones:
        pb["custom"] = 1.25
        for t in (0, 265, 288, 288.75, 289, 322.5, 653, 653.25, 654):
            pb.location.x = t * 0.001
            pb.rotation_euler.y = t * 0.0005
            for prop in (*CHANNELS, "scale", '["custom"]'):
                pb.keyframe_insert(prop, frame=t)
    arm.keyframe_insert("location", frame=321)
    _curves(arm).find(arm.pose.bones[CHAIN[0]].path_from_id("location"), index=1).mute = True
    original = _keys(arm)
    records = [[arm.name, name, a, b, "rotation_quaternion", True]
               for name in CHAIN + OTHER for a, b in ((0, 288), (289, 653))]
    bodies, roots, _ = chain._chain_pose_targets(scene, arm)
    mutes = []
    for name, con in chain._chain_simulation_drivers(arm, bodies + roots):
        con.mute = True
        mutes.append([arm.name, name, con.name])
    frames._flush_baked_metadata(scene, records, mutes)
    frames._remember_written_actions(scene, {"targets": [(arm.name, CHAIN + OTHER)], "gpu": False})
    settings.show_frames_bake_options = False
    errors = []
    inspect_panel(panel, bpy.context, expanded=False, source=None, keys=True, errors=errors)
    assert not errors, errors
    op = bpy.ops.rbs.delete_segment_chain_frames
    bridge._select_pose_bones(arm, ["Head"])
    assert op() == {"CANCELLED"} and original == _keys(arm)
    bridge._select_pose_bones(arm, [CHAIN[-1]])
    scene.frame_set(289)
    dialog = frames.AYARBS_OT_delete_segment_chain_frames
    preview = SimpleNamespace(report=Mock(), layout=Mock())
    ctx = SimpleNamespace(scene=scene, object=arm, window_manager=Mock(),
                          selected_pose_bones=bpy.context.selected_pose_bones)
    ctx.window_manager.invoke_props_dialog.return_value = {"RUNNING_MODAL"}
    assert dialog.invoke(preview, ctx, None) == {"RUNNING_MODAL"}
    dialog.draw(preview, ctx)
    assert preview._reviewed.locations == 27 and preview._reviewed.rotations == 99
    assert original == _keys(arm)
    settings.frames_delete_scope = "ALL_CHAINS"
    assert dialog.execute(preview, ctx) == {"CANCELLED"} and _keys(arm) == original
    settings.frames_delete_scope = "SELECTED_CHAINS"
    assert op() == {"FINISHED"}
    assert _keys(arm) == _expected(original, arm, CHAIN, 289, 653)
    assert set(frames._window_records(scene, arm, (289, 653))) == set(OTHER)
    assert all(c.mute for c in _driver_list(arm, OTHER))
    assert not any(c.mute for c in _driver_list(arm))
    assert op() == {"CANCELLED"}
    settings.frames_delete_scope = "ALL_CHAINS"
    bridge._select_pose_bones(arm, ["Head"])
    assert op() == {"FINISHED"}
    assert _keys(arm) == _expected(original, arm, CHAIN + OTHER, 289, 653)
    assert segments.written_ranges(scene, arm) == ((0, 288),)
    assert set(frames._window_records(scene, arm, (0, 288))) == set(CHAIN + OTHER)
    assert not any(c.mute for c in _driver_list(arm, CHAIN + OTHER))
    scene.frame_set(288)
    assert all(c.mute for c in _driver_list(arm, CHAIN + OTHER))
    settings.bake_frame_start, settings.bake_frame_end = 654, 695
    settings.frames_delete_scope = "SELECTED_CHAINS"
    bridge._select_pose_bones(arm, [OTHER[0]])
    bpy.ops.object.mode_set(mode="OBJECT")
    before = _keys(arm)
    assert op() == {"FINISHED"}
    assert _keys(arm) == _expected(before, arm, OTHER, 654, 695)
    print("SEGMENT_CHAIN_DELETE_OK", bpy.app.version_string)


if __name__ == "__main__":
    addon = bridge._load_addon()
    try:
        check()
    finally:
        addon.unregister()
