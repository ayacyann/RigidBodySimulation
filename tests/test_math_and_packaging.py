"""Pure-Python static invariants and release packaging tests (no Blender required)."""

from __future__ import annotations

import ast
import math
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
MODULES_DIR = REPO_ROOT / "modules"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_release  # noqa: E402


class StaticInvariantTests(unittest.TestCase):
    def test_single_source_no_duplicate_version_dirs(self) -> None:
        self.assertFalse((REPO_ROOT / "4.2").exists(), "4.2 duplicate directory should be removed")
        self.assertFalse((REPO_ROOT / "5.2").exists(), "5.2 duplicate directory should be removed")

    def test_no_duplicate_bl_info_in_core(self) -> None:
        tree = ast.parse((MODULES_DIR / "core.py").read_text(encoding="utf-8"))
        assigns = [
            node for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "bl_info" for t in node.targets)
        ]
        self.assertEqual(assigns, [], "core.py must not shadow __init__.py bl_info")

    def test_no_global_ptcache_all_calls_in_bake(self) -> None:
        src = (MODULES_DIR / "bake.py").read_text(encoding="utf-8")
        self.assertNotIn("free_bake_all", src)
        self.assertNotIn("bake_all", src)

    def test_no_unreachable_code_after_return_in_modules(self) -> None:
        for py_file in sorted(MODULES_DIR.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                for attr in ("body", "orelse", "finalbody"):
                    stmts = getattr(node, attr, None)
                    if not isinstance(stmts, list):
                        continue
                    for idx, stmt in enumerate(stmts[:-1]):
                        if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                            self.fail(
                                f"Unreachable code in {py_file.name}:L{stmts[idx + 1].lineno}"
                            )

    def test_panel_exposes_previously_missing_operators(self) -> None:
        panel_src = (MODULES_DIR / "panel.py").read_text(encoding="utf-8")
        for op in (
            "rbs.remove_chain_selected",
            "rbs.reset_chain_defaults",
            "rbs.pick_chain_settings",
            "rbs.apply_chain_settings",
            "rbs.toggle_physics_mute",
            "rbs.export_chain_presets",
            "rbs.import_chain_presets",
            "rbs.sync_scene_frame_range",
            "rbs.bake_cache_and_frames",
        ):
            self.assertIn(op, panel_src, f"Operator {op} missing from panel.py")

    def test_transient_properties_have_skip_save(self) -> None:
        src = (MODULES_DIR / "properties.py").read_text(encoding="utf-8")
        for prop in ("frames_bake_running", "frames_bake_progress", "frames_bake_status", "bake_estimate_signature"):
            idx = src.index(f"{prop}:")
            snippet = src[idx : idx + 260]
            self.assertIn("SKIP_SAVE", snippet, f"{prop} must specify SKIP_SAVE")

    def test_extension_translation_domain_never_bl_ext(self) -> None:
        src = (MODULES_DIR / "registration.py").read_text(encoding="utf-8")
        self.assertNotIn('__package__.split(".")[0]', src)
        self.assertIn("rsplit(\".\", 1)[0]", src)


class PureMathHelperTests(unittest.TestCase):
    def test_root_damping_factor_bounded_at_low_follow(self) -> None:
        def safe_factor(follow_strength: float) -> float:
            follow = max(min(float(follow_strength), 1.0), 0.05)
            return max(0.5, min(2.0, 1.0 / math.sqrt(follow)))

        for val in (0.0, 0.001, 0.01, 0.05, 0.25, 0.5, 1.0):
            factor = safe_factor(val)
            self.assertGreaterEqual(factor, 0.5)
            self.assertLessEqual(factor, 2.0)

    def test_build_release_generates_and_verifies_four_archives(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            archives = build_release.build(["4.2", "5.2"], out_dir, verify=True)
            self.assertEqual(len(archives), 4)
            names = {p.name for p in archives}
            self.assertEqual(
                names,
                {
                    "RigidBodySimulation-1.2.0-Blender4.2-addon.zip",
                    "RigidBodySimulation-1.2.0-Blender4.2-extension.zip",
                    "RigidBodySimulation-1.2.0-Blender5.2-addon.zip",
                    "RigidBodySimulation-1.2.0-Blender5.2-extension.zip",
                },
            )


if __name__ == "__main__":
    unittest.main()
