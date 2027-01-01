"""Scene-owned XPBD pose caches. No Actions, F-Curves or live solver are used for playback."""

import json
from dataclasses import dataclass

import bpy
from bpy.app.handlers import persistent
from mathutils import Quaternion
import numpy as np

from .core import (
    _on_main_thread, _restore_bake_time,
    _rigid_body_cache_is_baked, _set_body_proxy_visibility,
)
from .frames import _bone_key_channel, _proxy_driven_constraints
from . import segments


@dataclass
class GpuBake:
    frame_start: int
    frame_end: int
    backend: str
    # One row per frame: local WXYZ and, only for translated bones, XYZ.
    samples: dict


# One scene, one result. A Bullet bake stays in Blender's point cache. Only
# XPBD needs custom storage. The device selected for the next bake is unrelated.
_BAKE = "_xpbd_bake"
_PLAYING = {}


def is_detached(scene, record):
    """Only a previously written cache whose owning Action was removed is stale."""
    if record is None or "restore" in record or is_playing(scene):
        return False
    arm = record.get("armature")
    if arm is None or scene.objects.get(arm.name) != arm:
        return False
    binding = scene.rbs_settings.get(segments.WRITTEN, {}).get(arm.name)
    return bool(binding and binding.get("gpu") and binding.get("action") is None
                and (record.get("frame_start"), record.get("frame_end"))
                in segments._recorded_ranges(scene, arm))


def _active_record(scene):
    record = getattr(scene, "rbs_settings", {}).get(_BAKE)
    return None if is_detached(scene, record) else record


def has_bake(scene):
    return _active_record(scene) is not None


def is_playing(scene):
    return scene.session_uid in _PLAYING


def cache_info(scene):
    record = _active_record(scene)
    if record is None:
        return None
    return {
        "frame_start": record["frame_start"],
        "frame_end": record["frame_end"],
        "backend": record["backend"],
        "armature": record.get("armature"),
        "bones": tuple(record["samples"].keys()),
        "playing": is_playing(scene),
        "is_gpu": True,
    }


def _decode(record):
    start, end = record["frame_start"], record["frame_end"]
    count = end - start + 1
    samples = {}
    for name, blob in record["samples"].items():
        if count <= 0 or len(blob) not in (count * 16, count * 28):
            raise ValueError("GPU 缓存数据不完整，请重新烘焙")
        samples[name] = np.frombuffer(blob, dtype="<f4").reshape(count, -1)
    return GpuBake(start, end, record["backend"], samples)


def get_bake(scene, armature):
    record = _active_record(scene)
    if record is None or armature is None or record.get("armature") != armature:
        return None
    active = _PLAYING.get(scene.session_uid)
    return active[0] if active else _decode(record)


def store_bake(scene, armature, bake):
    if has_bake(scene) or _rigid_body_cache_is_baked(scene):
        raise ValueError("场景已有缓存，请先删除烘焙")
    if not bake.samples or not all(np.isfinite(rows).all() for rows in bake.samples.values()):
        raise ValueError("GPU 未生成有效的骨骼姿态，请检查刚体链和解算设置")
    if _BAKE in scene.rbs_settings:
        segments.detach_missing_actions(scene)
        if _BAKE in scene.rbs_settings:
            raise ValueError("旧缓存仍在使用，请先检查场景")
    # Binary ID properties survive save/load and keep the armature reference
    # valid across renames. No Actions or external cache files are created.
    scene.rbs_settings[_BAKE] = {
        "armature": armature,
        "frame_start": bake.frame_start,
        "frame_end": bake.frame_end,
        "backend": bake.backend,
        "samples": {name: rows.astype("<f4", copy=False).tobytes() for name, rows in bake.samples.items()},
    }


def delete_bake(scene):
    suspend(scene)
    del scene.rbs_settings[_BAKE]


def _capture(arm, bake, settings):
    poses = {}
    muted = []
    for name, rows in bake.samples.items():
        pb = arm.pose.bones[name]
        channel = _bone_key_channel(pb)
        poses[name] = (channel, tuple(getattr(pb, channel)), tuple(pb.location) if rows.shape[1] == 7 else None)
        muted.extend((name, con.name) for con in _proxy_driven_constraints(pb) if not con.mute)
    return poses, muted, bool(settings.gpu_auto_hide_proxies and settings.bodies_visible)


def _restore_pose(arm, poses):
    for name, (channel, rotation, location) in poses.items():
        pb = arm.pose.bones.get(name)
        if pb is None:
            continue
        setattr(pb, channel, rotation)
        if location is not None:
            pb.location = location


def _apply(arm, bake, frame):
    if not bake.frame_start <= frame <= bake.frame_end:
        return
    index = frame - bake.frame_start
    bones = arm.pose.bones
    for name, samples in bake.samples.items():
        pb = bones.get(name)
        if pb is None:
            continue
        row = samples[index]
        if pb.rotation_mode == "QUATERNION":
            pb.rotation_quaternion = row[:4]
        elif pb.rotation_mode == "AXIS_ANGLE":
            axis, angle = Quaternion(row[:4]).to_axis_angle()
            pb.rotation_axis_angle = (angle, *axis)
        else:
            pb.rotation_euler = Quaternion(row[:4]).to_euler(pb.rotation_mode)
        if len(row) == 7:
            pb.location = row[4:]


def _set_muted(arm, muted, value):
    for name, con_name in muted:
        pb = arm.pose.bones.get(name)
        con = pb.constraints.get(con_name) if pb else None
        if con is not None:
            con.mute = value


def playback_mutes(scene, arm):
    """Return only the active constraints temporarily paused for cached playback."""
    if not is_playing(scene):
        return set()
    record = scene.rbs_settings.get(_BAKE)
    if record is None or record.get("armature") != arm or "restore" not in record:
        return set()
    _poses, muted, _hidden, _enabled = json.loads(record["restore"])
    return {tuple(entry) for entry in muted}


def suspend(scene):
    """Release temporary pose and Bullet overrides before saving, writing or deleting."""
    settings = scene.rbs_settings
    record = settings.get(_BAKE)
    _PLAYING.pop(scene.session_uid, None)
    if record is None or "restore" not in record:
        return
    arm = record.get("armature")
    poses, muted, hidden, enabled = json.loads(record["restore"])
    if arm is not None and arm.pose is not None:
        _restore_pose(arm, poses)
        _set_muted(arm, muted, False)
        if hidden:
            _set_body_proxy_visibility(arm.name, settings.bodies_visible)
    if enabled is not None and scene.rigidbody_world is not None:
        scene.rigidbody_world.enabled = enabled
    del record["restore"]
    # Re-evaluate keyed components at the parked frame. Unkeyed components
    # come from the original pose, never from the last displayed sample.
    _restore_bake_time(scene, scene.frame_current, scene.frame_subframe)


def resume(scene):
    """The cached result drives the rig regardless of the selected solver."""
    settings = getattr(scene, "rbs_settings", None)
    if settings is None or not has_bake(scene) or is_playing(scene):
        return
    if settings.frames_bake_running or settings.gpu_preview_active:
        return
    record = settings[_BAKE]
    arm = record.get("armature")
    if arm is None or arm.name not in scene.objects or arm.get("rbs_physics_muted"):
        return
    if segments.append_error(scene, arm, (record["frame_start"], record["frame_end"])):
        return
    try:
        bake = _decode(record)
    except (KeyError, ValueError, TypeError) as exc:
        print(f"RBS GPU cache: {exc}")
        return
    if not all(name in arm.pose.bones for name in bake.samples):
        return
    world = scene.rigidbody_world
    # Keep the original channels alongside Blender's undo state. Normal file
    # saves suspend playback first, so the file contains a clean rig.
    if "restore" not in record:
        enabled = bool(world.enabled) if world is not None else None
        record["restore"] = json.dumps((*_capture(arm, bake, settings), enabled), ensure_ascii=False)
    poses, muted, hidden, _ = json.loads(record["restore"])
    _PLAYING[scene.session_uid] = (bake, poses)
    if world is not None:
        world.enabled = False
    _set_muted(arm, muted, True)
    if hidden:
        _set_body_proxy_visibility(arm.name, False)
    _apply(arm, bake, scene.frame_current)


@persistent
def _cache_frame_pre(scene, _depsgraph=None):
    """Restore unkeyed channels before evaluating animation outside the bake."""
    if not is_playing(scene) or not _on_main_thread():
        return
    bake, poses = _PLAYING[scene.session_uid]
    if not bake.frame_start <= scene.frame_current <= bake.frame_end:
        arm = scene.rbs_settings.get(_BAKE, {}).get("armature")
        if arm is not None:
            _restore_pose(arm, poses)


@persistent
def _cache_frame_post(scene, _depsgraph=None):
    if not is_playing(scene) or not _on_main_thread():
        return
    arm = scene.rbs_settings.get(_BAKE, {}).get("armature")
    if arm is not None:
        _apply(arm, _PLAYING[scene.session_uid][0], scene.frame_current)


@persistent
def suspend_all(_dummy=None):
    for scene in getattr(bpy.data, "scenes", ()):
        segments.sync_bullet_preview(scene, suspend=True)
        if is_playing(scene) and hasattr(scene, "rbs_settings"):
            suspend(scene)
    _PLAYING.clear()


@persistent
def _resume_all(_dummy=None):
    _PLAYING.clear()
    for scene in getattr(bpy.data, "scenes", ()):
        segments.sync_bullet_preview(scene)
        resume(scene)


def register_handlers():
    handlers = bpy.app.handlers
    for collection, callback in (
        (handlers.frame_change_pre, segments.sync_bullet_preview),
        (handlers.frame_change_pre, _cache_frame_pre),
        (handlers.frame_change_post, _cache_frame_post),
        (handlers.save_pre, suspend_all),
        (handlers.save_post, _resume_all),
        (handlers.save_post_fail, _resume_all),
        (handlers.load_post, _resume_all),
        (handlers.undo_post, _resume_all),
        (handlers.redo_post, _resume_all),
    ):
        if callback not in collection:
            collection.append(callback)
    _resume_all()
