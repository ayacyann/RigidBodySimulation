"""Contact benchmarks for Blender with GPU compute support.

blender -b --factory-startup --python-exit-code 1 -P tests/benchmark_gpu_collision.py
Append -- path/to/baseline_gpu_solver.py for an alternating A/B comparison.
Add --extended after the baseline path to include small and large rigs.
Use --cpu to measure one NumPy fallback substep on a 200-body workload.
"""

import importlib.util
import statistics
import sys
import time
from pathlib import Path

import gpu
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_unity_bridge_e2e as bridge  # noqa: E402


def _payload(layers, count=1000):
    bodies = []
    for i in range(count):
        mask = 1 << ((i // 10) % layers)
        bodies.append(dict(
            kind="BODY", chainIndex=i // 10, boneIndex=i, id=i, motionType="DYNAMIC",
            mass=0.25, collisionLayerMask=mask, collisionCollideMask=mask,
            shape={"type": "SPHERE", "radius": 0.01},
            initialPosWorld=[(i % 20) * 0.08, (i // 20) * 0.08, 1],
        ))
    return dict(bodies=bodies, worldSettings={"gravity": [0, 0, 0]})


def _touching_chains(count):
    """Pinned chain pairs, each starting with nine 4 mm capsule overlaps."""
    bodies, joints = [], []
    for i in range(count):
        chain, segment = divmod(i, 10)
        pair, side = divmod(chain, 2)
        x, z = (pair % 10 - 5) * .12 + side * .016, (pair // 10 - 2) * .12
        bodies.append(dict(
            kind="BODY" if segment else "ANCHOR", motionType="DYNAMIC" if segment else "KINEMATIC",
            chainIndex=chain, boneIndex=i, id=i, mass=.25, collisionLayerMask=1, collisionCollideMask=1,
            shape={"type": "CAPSULE", "radius": .01, "cylinderHeight": .024},
            initialPosWorld=[x, -segment * .044, z], linearDamping=.25, angularDamping=.25,
        ))
        if segment:
            joints.append(dict(
                bodyAId=i-1, bodyBId=i, chainIndex=chain, disableCollision=True, isRootJoint=segment == 1,
                pivotWorld=[x, (.5 - segment) * .044, z], linearLimit={"enabled": [True]*3},
            ))
    return dict(bodies=bodies, joints=joints, worldSettings={"gravity": [0, 0, 0]})


def _sample(solver, frames, substeps):
    # Repeat exactly the same sequence of active contacts in each timing batch.
    solver.reset_state(solver.p.body_state)
    solver.read_poses()
    start = time.perf_counter()
    for _ in range(frames):
        solver.step(substeps / 600, substeps=substeps)
    positions, _ = solver.read_poses()  # One synchronization for the whole sample.
    elapsed = (time.perf_counter() - start) * 1000 / frames
    assert np.isfinite(positions).all()
    return elapsed, positions


def _measure(modules, name, payload, cpu):
    initial = np.array([b["initialPosWorld"] for b in payload["bodies"]])
    expected = None if payload.get("joints") else initial
    frames = 1 if cpu else (10 if len(initial) <= 1000 else 4)
    substeps = 1 if cpu else 10
    max_error = 0.0
    solvers = []
    results = {label: [] for label in modules}
    try:
        for label, module in modules.items():
            problem = module.build_problem_from_rbsb(payload)
            assert problem.has_body_collisions, "The contact pass must be active"
            solver_type = module.NumpyXpbdSolver if cpu else module.BlenderGpuXpbdSolver
            solvers.append((label, solver_type(problem)))
        for _, solver in solvers:
            _sample(solver, frames, substeps)
        for repeat in range(9):
            for label, solver in (reversed(solvers) if repeat % 2 else solvers):
                elapsed, positions = _sample(solver, frames, substeps)
                results[label].append(elapsed)
                if expected is None:
                    assert np.max(np.abs(positions[:, 0] - initial[:, 0])) > .0005
                    expected = positions
                max_error = max(max_error, float(np.max(np.abs(positions - expected))))
                np.testing.assert_allclose(positions, expected, atol=1e-5)
        print(name, len(initial), "bodies", len(payload.get("joints", [])), "joints",
              f"max error {max_error:.3g} m", "GPU grid", getattr(solvers[-1][1], "tex_grid", None) is not None)
        for label, samples in results.items():
            unit = "substep" if cpu else "frame"
            print(f"{label} median {statistics.median(samples):.3f} ms/{unit}",
                  [round(x, 3) for x in samples], flush=True)
    finally:
        for _, solver in solvers:
            solver.dispose()


def main():
    addon = bridge._load_addon()
    from RigidBodySimulation.modules import gpu_solver

    modules = {}
    try:
        args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
        if args and not args[0].startswith("--"):
            path = Path(args[0]).resolve(strict=True)
            name = "RigidBodySimulation.modules.baseline_gpu_solver"
            spec = importlib.util.spec_from_file_location(name, path)
            baseline = importlib.util.module_from_spec(spec)
            sys.modules[name] = baseline
            spec.loader.exec_module(baseline)
            modules["baseline"] = baseline
        modules["current"] = gpu_solver
        cpu = "--cpu" in args
        if not cpu and not gpu_solver._ensure_gpu_context():
            raise RuntimeError("This benchmark requires Blender GPU compute support")
        print("Device", "NumPy CPU" if cpu else gpu.platform.renderer_get())
        counts = [200, 260, 500, 1000, 2000] if "--extended" in args else [1000]
        for count in ([200] if cpu else counts):
            _measure(modules, "sparse (one layer)", _payload(1, count), cpu)
            _measure(modules, "sparse (ten layers)", _payload(10, count), cpu)
            _measure(modules, "touching capsule chains", _touching_chains(count), cpu)
    finally:
        for module in modules.values():
            module.dispose_gpu_caches()
        addon.unregister()


if __name__ == "__main__":
    main()
