"""Headless Blender 4.2 / 5.2 E2E test for RBS v1.3.0 Unity GPU Bridge export.

Run via:
    blender --background --factory-startup --python tests/test_unity_bridge_e2e.py
"""

from __future__ import annotations

import json
import math
import struct
import sys
import tempfile
from pathlib import Path

import bpy
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.parent))


def _load_addon():
    import importlib.util

    init_file = REPO_ROOT / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        "RigidBodySimulation",
        init_file,
        submodule_search_locations=[str(REPO_ROOT)],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["RigidBodySimulation"] = mod
    spec.loader.exec_module(mod)
    mod.register()
    return mod


def _build_test_rig():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    arm_data = bpy.data.armatures.new("TestArm")
    arm = bpy.data.objects.new("TestArm", arm_data)
    bpy.context.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)

    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones
    head = eb.new("Head")
    head.head = Vector((0.0, 0.0, 1.5))
    head.tail = Vector((0.0, 0.0, 1.72))

    h1 = eb.new("Hair_01")
    h1.parent = head
    h1.use_connect = False
    h1.head = Vector((0.0, 0.14, 1.66))
    h1.tail = Vector((0.0, 0.14, 1.54))

    h2 = eb.new("Hair_02")
    h2.parent = h1
    h2.use_connect = True
    h2.head = h1.tail.copy()
    h2.tail = Vector((0.0, 0.14, 1.42))

    h3 = eb.new("Hair_03")
    h3.parent = h2
    h3.use_connect = True
    h3.head = h2.tail.copy()
    h3.tail = Vector((0.0, 0.14, 1.30))

    bpy.ops.object.mode_set(mode="OBJECT")

    # Simple visible character mesh parented to armature
    mesh_data = bpy.data.meshes.new("CharacterMesh")
    mesh_data.from_pydata(
        [(-0.1, -0.1, 1.4), (0.1, -0.1, 1.4), (0.1, 0.1, 1.7), (-0.1, 0.1, 1.7)],
        [],
        [(0, 1, 2, 3)],
    )
    mesh_obj = bpy.data.objects.new("CharacterMesh", mesh_data)
    bpy.context.collection.objects.link(mesh_obj)
    mesh_obj.parent = arm
    mod = mesh_obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm

    return arm, mesh_obj


def _select_pose_bones(arm, names):
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")
    for pb in arm.pose.bones:
        b = pb.bone
        if hasattr(pb, "select"):
            pb.select = pb.name in names
        if hasattr(b, "select"):
            b.select = pb.name in names
        if hasattr(b, "select_head"):
            b.select_head = pb.name in names
        if hasattr(b, "select_tail"):
            b.select_tail = pb.name in names
    arm.data.bones.active = arm.data.bones[names[0]]


def _read_glb_node_names(glb_path: Path) -> set[str]:
    raw = glb_path.read_bytes()
    assert raw[:4] == b"glTF", "Exported GLB missing glTF magic"
    chunk_len, chunk_type = struct.unpack_from("<II", raw, 12)
    assert chunk_type == 0x4E4F534A, "First GLB chunk is not JSON"
    doc = json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))
    return {str(n.get("name", "")) for n in doc.get("nodes", [])}


def main():
    _load_addon()
    arm, _mesh = _build_test_rig()
    settings = bpy.context.scene.rbs_settings

    # 1. Create RBS hair chain
    settings.chain_radius = 0.015
    settings.mass = 0.4
    settings.spring_stiffness = 15.0
    settings.spring_damping = 8.0
    settings.use_angle_limit = True
    settings.max_swing_angle = math.radians(40.0)
    settings.max_twist_angle = math.radians(12.0)
    _select_pose_bones(arm, ["Hair_01", "Hair_02", "Hair_03"])
    res = bpy.ops.rbs.build_chain()
    assert res == {"FINISHED"}, f"build_chain failed: {res}"

    # 2. Create CAPSULE collider on Head
    settings.collider_shape = "CAPSULE"
    settings.collider_radius = 0.09
    _select_pose_bones(arm, ["Head"])
    res = bpy.ops.rbs.add_colliders()
    assert res == {"FINISHED"}, f"add_colliders failed: {res}"

    # Move timeline away from start frame to verify snapshot restores frame & mode
    bpy.context.scene.frame_set(15)
    orig_frame = bpy.context.scene.frame_current

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        settings.unity_export_dir = str(out_dir)
        settings.unity_base_name = "HeroRig"
        settings.unity_model_format = "GLB"
        settings.unity_convention = "GLTF_FRONT_MINUS_Y"
        settings.unity_binary_threshold = 1  # force .rbsb.bin creation to test both

        # 3. Validate operator
        res = bpy.ops.rbs.validate_unity_bridge()
        assert res == {"FINISHED"}
        assert settings.unity_last_report_errors == 0, f"Unexpected errors: {settings.unity_last_report_summary}"

        # 4. Full export (GLB + .rbsb + .rbsb.bin)
        res = bpy.ops.rbs.export_unity_bridge(export_model=True)
        assert res == {"FINISHED"}
        assert bpy.context.scene.frame_current == orig_frame, "Snapshot did not restore frame_current"

        rbsb_path = out_dir / "HeroRig.rbsb"
        bin_path = out_dir / "HeroRig.rbsb.bin"
        glb_path = out_dir / "HeroRig.glb"
        assert rbsb_path.exists(), "Missing HeroRig.rbsb"
        assert bin_path.exists(), "Missing HeroRig.rbsb.bin"
        assert glb_path.exists(), "Missing HeroRig.glb"

        doc = json.loads(rbsb_path.read_text(encoding="utf-8"))
        assert doc["schemaVersion"] == "1.0.0"
        assert doc["exporter"]["pluginVersion"] == "2.0.0"
        assert doc["space"]["alreadyConvertedToUnity"] is False
        assert doc["linkedModel"]["relativePath"] == "HeroRig.glb"
        assert doc["linkedModel"]["format"] == "GLTF"
        assert len(doc["linkedModel"]["contentHashSha256"]) == 64
        # Raw Blender Z-down gravity preserved (not double-converted)
        assert doc["worldSettings"]["gravity"][2] < -9.0

        assert len(doc["skeleton"]["bones"]) == 4
        assert len(doc["chains"]) == 1
        assert doc["chains"][0]["groupTag"] == "Hair"
        dyn_bodies = [b for b in doc["bodies"] if b["motionType"] == "DYNAMIC"]
        kin_bodies = [b for b in doc["bodies"] if b["motionType"] == "KINEMATIC"]
        assert len(dyn_bodies) == 2, f"Expected 2 dynamic bodies (root Hair_01 stays kinematic), got {len(dyn_bodies)}"
        assert len(kin_bodies) >= 1, f"Expected >=1 kinematic anchor, got {len(kin_bodies)}"
        assert len(doc["colliders"]) == 1
        cap = doc["colliders"][0]
        assert cap["shape"]["type"] == "CAPSULE"
        assert cap["shape"]["capsuleAxis"] == "Y"
        assert cap["shape"]["sourceAxisWasZ"] is True
        # Canonical capsule local +Y must align with vertical Head bone (+Z_B)
        w, x, y, z = cap["initialRotWorld"]
        from mathutils import Quaternion
        y_world = Quaternion((w, x, y, z)) @ Vector((0.0, 1.0, 0.0))
        assert abs(abs(y_world.z) - 1.0) < 1e-3, f"Capsule +Y axis misaligned: {y_world}"

        assert len(doc["joints"]) >= 2, f"Expected >=2 joints, got {len(doc['joints'])}"
        assert len(doc["boneDrivers"]) >= 2, f"Expected >=2 boneDrivers, got {len(doc['boneDrivers'])}"
        bone_names_by_idx = {i: b["name"] for i, b in enumerate(doc["skeleton"]["bones"])}
        root_drv = next(
            (d for d in doc["boneDrivers"] if bone_names_by_idx.get(d["boneIndex"]) == "Hair_01"),
            None,
        )
        assert root_drv is not None, "Expected DAMPED_TRACK_ONLY driver exported for chain root Hair_01"
        assert root_drv["mode"] == "DAMPED_TRACK_ONLY", f"Unexpected Hair_01 driver mode: {root_drv['mode']}"
        assert root_drv["dampedFollowBodyId"] >= 0, f"Invalid dampedFollowBodyId: {root_drv}"
        assert root_drv["dampedFollowInfluence"] > 0.0, f"Expected positive dampedFollowInfluence: {root_drv}"
        assert len(doc["collisionIgnorePairs"]) >= 2, f"Expected >=2 ignore pairs, got {len(doc['collisionIgnorePairs'])}"
        assert all("a" in p and "b" in p for p in doc["collisionIgnorePairs"])
        assert doc["binaryPayload"]["enabled"] is True
        assert bin_path.read_bytes()[:4] == b"RBSB"

        # Verify zero RBS proxy objects leaked into exported GLB!
        glb_nodes = _read_glb_node_names(glb_path)
        leaked = [n for n in glb_nodes if n.startswith("RBS_")]
        assert not leaked, f"Proxy nodes leaked into GLB: {leaked}"
        assert "CharacterMesh" in glb_nodes, f"CharacterMesh missing from GLB: {glb_nodes}"

        # 5. Physics-only re-export (no binary)
        settings.unity_binary_threshold = 2000
        res = bpy.ops.rbs.export_unity_physics_only()
        assert res == {"FINISHED"}
        doc2 = json.loads(rbsb_path.read_text(encoding="utf-8"))
        assert doc2["binaryPayload"]["enabled"] is False
        assert doc2["linkedModel"]["format"] == "NONE"

    print(f"UNITY_BRIDGE_E2E_OK Blender={bpy.app.version_string} bodies={len(doc['bodies'])} colliders={len(doc['colliders'])} joints={len(doc['joints'])}")


if __name__ == "__main__":
    main()
