"""Run with blender -b --factory-startup --python-exit-code 1 -P tests/test_gpu_collision_e2e.py."""

import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_unity_bridge_e2e as bridge  # noqa: E402


def _layer(number):
    return tuple(i == number - 1 for i in range(20))


def _build_rig():
    arm, _ = bridge._build_test_rig()
    # An independent bone allows editing just its collider, without also
    # changing the chain's layers via the Apply operator's descendant rule.
    bpy.ops.object.mode_set(mode="EDIT")
    guard = arm.data.edit_bones.new("Guard")
    guard.head = (0.09, 0.14, 1.43)
    guard.tail = (0.09, 0.14, 1.53)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Head has two ordinary rigid bodies on the chain layer, but no RBS collider.
    for kind in ("PASSIVE", "ACTIVE"):
        bpy.ops.mesh.primitive_cube_add(size=0.1, location=(0.03, 0.14, 1.48))
        obj = bpy.context.object
        obj.name = "Native_" + kind
        world = obj.matrix_world.copy()
        obj.parent = arm
        obj.parent_type = "BONE"
        obj.parent_bone = "Head"
        obj.matrix_world = world
        assert bpy.ops.rigidbody.object_add() == {"FINISHED"}
        obj.rigid_body.type = kind
        obj.rigid_body.collision_shape = "BOX"
        obj.rigid_body.collision_collections = _layer(20)
        obj.select_set(False)
    arm.select_set(True)
    settings = bpy.context.scene.rbs_settings
    settings.chain_radius = 0.015
    settings.chain_collision_layers = _layer(20)
    bridge._select_pose_bones(arm, ["Hair_01", "Hair_02", "Hair_03"])
    assert bpy.ops.rbs.build_chain() == {"FINISHED"}
    return arm


def _check_preview(gs, expected_layer=None):
    session = gs._ACTIVE_SESSION
    assert session and bpy.context.scene.rbs_settings.gpu_preview_active
    if gs._ensure_gpu_context():
        assert isinstance(session.solver, gs.BlenderGpuXpbdSolver), "Unexpected GPU fallback"
    bodies = session.payload["bodies"]
    kinds = [b["kind"] for b in bodies]
    assert kinds == ["ANCHOR", "BODY", "BODY"], kinds
    assert all(b["collisionLayerMask"] == 1 << 19 for b in bodies if b["kind"] == "BODY")
    assert not session.problem.has_body_collisions, "A single chain must not collide with itself"
    colliders = session.payload["colliders"]
    assert len(colliders) == session.problem.collider_count == int(expected_layer is not None), [
        c["name"] for c in colliders
    ]
    if expected_layer is not None:
        collider = colliders[0]
        bones = session.payload["skeleton"]["bones"]
        assert collider["kind"] == "COLLIDER"
        assert bones[collider["boneIndex"]]["name"] == "Guard"
        bit = 1 << (expected_layer - 1)
        assert collider["collisionLayerMask"] == bit
        assert int(session.cols[5, 2]) == bit, "Live solver still uses stale collider layers"
    return session


def _check_export(gs, ub, arm):
    default, _ = ub.collect_armature_rbsb(bpy.context, arm)
    assert not default["colliders"] and len(default["bodies"]) == 3
    extra, _ = ub.collect_armature_rbsb(bpy.context, arm, include_vanilla=True)
    assert [c["kind"] for c in extra["colliders"]] == ["VANILLA_PASSIVE"]
    assert any(b["kind"] == "VANILLA_DYNAMIC" for b in extra["bodies"])
    # Explicitly exporting the two overlapping native objects must not turn
    # them into chain contacts when XPBD consumes that same payload.
    problem = gs.build_problem_from_rbsb(extra)
    assert not problem.has_body_collisions
    solver = gs.create_xpbd_solver(problem, prefer_gpu=True)
    try:
        if gs._ensure_gpu_context():
            assert isinstance(solver, gs.BlenderGpuXpbdSolver)
        solver.step(1.0 / 60.0, substeps=10)
        pos, _ = solver.read_poses()
        for body in extra["bodies"]:
            if body["kind"] == "BODY":
                np.testing.assert_allclose(pos[body["id"]], body["initialPosWorld"], atol=1e-4)
    finally:
        solver.dispose()


def _check_concurrent_pairs(gs):
    # Keep a valid pair active so the contact kernel must reject every other
    # overlapping pair itself. A global "has contacts" early out cannot mask a bug.
    bodies = []
    for i in range(12):
        bodies.append(dict(
            id=i, kind="BODY", motionType="DYNAMIC", boneIndex=i, chainIndex=i,
            shape={"type": "SPHERE", "radius": .02}, mass=1,
            collisionLayerMask=1, collisionCollideMask=3,
            initialPosWorld=[.03 * (i % 2), (i // 2) * .20, 0],
        ))
    bodies[0]["collisionLayerMask"] = 3
    bodies[1]["collisionLayerMask"] = 2
    bodies[3]["collisionLayerMask"] = 2
    bodies[5]["chainIndex"] = 4
    bodies[7]["kind"] = "VANILLA_DYNAMIC"
    bodies[9]["boneIndex"] = 8
    problem = gs.build_problem_from_rbsb(dict(
        bodies=bodies, collisionIgnorePairs=[{"a": 10, "b": 11}],
        worldSettings={"gravity": [0, 0, 0]},
    ))
    assert problem.has_body_collisions
    solver = gs.create_xpbd_solver(problem, prefer_gpu=True)
    try:
        if gs._ensure_gpu_context():
            assert isinstance(solver, gs.BlenderGpuXpbdSolver)
        for _ in range(6):
            solver.step(1 / 60, substeps=10)
        pos, _ = solver.read_poses()
        np.testing.assert_allclose(pos[2:], problem.body_state[12::6, :3], atol=1e-6)
        np.testing.assert_allclose(pos[1, 0] - pos[0, 0], .04, atol=1e-5)
        np.testing.assert_allclose(solver.read_state()[4::6, :3], 0, atol=1e-5)
    finally:
        solver.dispose()


def _check_contact_grid(gs):
    # The direct scan is an independent oracle for the broad phase. Exercise
    # negative cells, three shape bounds, long hash chains and hot reload.
    import unittest.mock as mock

    gpu = gs._ensure_gpu_context()
    count = 1031 if gpu else 48
    shapes = [
        dict(type="SPHERE", radius=.02),
        dict(type="BOX", halfExtents=[.013, .026, .018], margin=.002),
        dict(type="CAPSULE", radius=.01, cylinderHeight=.04, margin=.001),
    ]
    bodies = []
    for i in range(count):
        pair = i // 2
        x = ((pair + 16) % 32 - 16) * .21
        z = (pair // 32) * .18
        mask = (1, 1 << 19, 1 | (1 << 19))[i % 3]
        bodies.append(dict(
            kind="BODY", motionType="DYNAMIC", id=i, chainIndex=i, boneIndex=i, mass=1,
            collisionLayerMask=mask, collisionCollideMask=mask,
            shape=shapes[pair % 3], initialPosWorld=[x + (.009 if i % 2 else -.009), 0, z],
        ))
    bodies[0]["collisionLayerMask"] = bodies[0]["collisionCollideMask"] = 1 << 19
    # All of these overlap in one cell. Truncating a linked list would cause
    # asymmetric corrections. Use a short row with near-coincident centers.
    if gpu:
        for i, b in enumerate(bodies[-96:]):
            b["initialPosWorld"] = [.001 + (i % 4) * .0001, .001, 4.01 + i * .0001]
            b["shape"] = shapes[0]

    payload = dict(bodies=bodies, collisionIgnorePairs=[dict(a=2, b=3)],
                   worldSettings=dict(gravity=[0, 0, 0]))
    problem = gs.build_problem_from_rbsb(payload)
    solver_type = gs.BlenderGpuXpbdSolver if gpu else gs.NumpyXpbdSolver
    fast, direct = solver_type(problem), solver_type(problem)
    try:
        for resize in (False, True):
            if resize:
                # The only possible contact between these two bodies now spans
                # several of the original cells. Reload must recompute the scale.
                for b in bodies[:2]:
                    b["shape"] = dict(type="SPHERE", radius=.20)
                bodies[0]["initialPosWorld"] = [-.18, -.1, -1]
                bodies[1]["initialPosWorld"] = [.18, -.1, -1]
                problem = gs.build_problem_from_rbsb(payload)
                for solver in (fast, direct):
                    solver.reset_state(problem.body_state)
                    solver.update_static_and_joints(problem.body_static, problem.joints, [])
            fast.step(1 / 60, substeps=2)
            if gpu:
                assert fast.tex_grid is not None, "Expected the GPU contact grid"
            threshold = "_GPU_GRID_MIN_BODIES" if gpu else "_CPU_GRID_MIN_BODIES"
            with mock.patch.object(gs, threshold, count + 1):
                direct.step(1 / 60, substeps=2)
            actual = fast.read_state()
            expected = direct.read_state()
            assert expected[0, 0] < problem.body_state[0, 0] - 1e-4, (resize, expected[0])
            np.testing.assert_allclose(actual[::6, :3], expected[::6, :3], atol=2e-6)
            np.testing.assert_allclose(actual[1::6], expected[1::6], atol=2e-6)
            np.testing.assert_allclose(actual[4::6, :3], expected[4::6, :3], atol=1e-4)
    finally:
        fast.dispose()
        direct.dispose()


def main():
    bridge._load_addon()
    from RigidBodySimulation.modules import gpu_solver as gs
    from RigidBodySimulation.modules import unity_bridge as ub

    _check_concurrent_pairs(gs)
    _check_contact_grid(gs)
    arm = _build_rig()
    scene = bpy.context.scene
    scene.gravity = (0.0, 0.0, 0.0)
    settings = scene.rbs_settings
    _check_export(gs, ub, arm)
    # An export preference must never add native rigid bodies to XPBD preview.
    settings.unity_include_vanilla = True
    settings.solver_backend = "XPBD_GPU"
    try:
        session = _check_preview(gs)
        backend = session.solver.backend_name
        bridge._select_pose_bones(arm, ["Guard"])
        settings.collider_shape = "SPHERE"
        settings.collider_radius = 0.04
        session.step_once(scene, 1.0 / 60.0)
        hair_state = session.solver.read_state().copy()
        assert bpy.ops.rbs.add_colliders() == {"FINISHED"}
        assert _check_preview(gs, 20) is session
        np.testing.assert_array_equal(session.solver.read_state(), hair_state)

        # Move the sphere into Hair_02 while their layers are disjoint.
        settings.chain_collision_layers = _layer(19)
        assert bpy.ops.rbs.apply_collision_layers() == {"FINISHED"}
        session = _check_preview(gs, 19)
        from RigidBodySimulation.modules import core
        core._sync_collider_layers()  # Same pass as file load, must preserve manual selection.
        hair_state = session.solver.read_state().copy()
        assert bpy.ops.rbs.add_colliders() == {"FINISHED"}  # Rebuild shape without losing layer.
        assert _check_preview(gs, 19) is session
        np.testing.assert_array_equal(session.solver.read_state(), hair_state)
        arm.pose.bones["Guard"].location.x = -0.06
        bpy.context.view_layer.update()
        session.step_once(scene, 1.0 / 60.0)
        pos, _ = session.solver.read_poses()
        assert np.max(np.abs(pos[:, 0])) < 1e-4, "Disjoint layers produced a contact"

        # Restoring the shared layer must immediately restore real separation.
        settings.chain_collision_layers = _layer(20)
        assert bpy.ops.rbs.apply_collision_layers() == {"FINISHED"}
        session = _check_preview(gs, 20)
        session.step_once(scene, 1.0 / 60.0)
        pos, _ = session.solver.read_poses()
        assert np.isfinite(pos).all() and pos[:, 0].min() < -0.001, pos

        assert bpy.ops.rbs.remove_colliders_selected() == {"FINISHED"}
        _check_preview(gs)
        assert bpy.ops.rbs.add_colliders() == {"FINISHED"}
        session = _check_preview(gs, 20)
        arm.pose.bones["Guard"].location.x += 0.02
        bpy.context.view_layer.update()
        session.step_once(scene, 1.0 / 60.0)
        previous_guard = session.cols.copy()
        hair_state = session.solver.read_state().copy()
        bridge._select_pose_bones(arm, ["Head"])
        assert bpy.ops.rbs.add_colliders() == {"FINISHED"}
        assert gs._ACTIVE_SESSION is session and session.problem.collider_count == 2
        np.testing.assert_array_equal(session.solver.read_state(), hair_state)
        guard_index = next(i for i, c in enumerate(session.payload["colliders"])
                           if session.payload["skeleton"]["bones"][c["boneIndex"]]["name"] == "Guard")
        np.testing.assert_array_equal(session.cols[guard_index * 6:guard_index * 6 + 6], previous_guard)
        session.step_once(scene, 1.0 / 60.0)
        assert bpy.ops.rbs.remove_colliders() == {"FINISHED"}
        _check_preview(gs)
        for kind in ("PASSIVE", "ACTIVE"):
            assert bpy.data.objects["Native_" + kind].rigid_body.type == kind
        print(f"GPU_COLLISION_E2E_OK Blender={bpy.app.version_string} backend={backend}")
    finally:
        settings.solver_backend = "BULLET_CPU"


if __name__ == "__main__":
    main()
