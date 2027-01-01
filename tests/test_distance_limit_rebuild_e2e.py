"""Background Blender regression for rebuilding an existing two-bone distance limit."""

import importlib
import math
from pathlib import Path
import sys
import unittest

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_blender_e2e import _create_chain_armature, _select_pose_bones


class DistanceLimitRebuildTest(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        addon_dir = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(addon_dir.parent))
        self.addCleanup(sys.path.pop, 0)
        addon = importlib.import_module(addon_dir.name)
        addon.register()
        self.addCleanup(addon.unregister)
        self.arm, chains = _create_chain_armature(
            "DistanceRegression", [("Short", 2, -1.0, 0.4), ("Long", 2, 1.0, 1.0)]
        )
        roots = [chain[0] for chain in chains]
        _select_pose_bones(self.arm, roots, roots[0])
        self.assertEqual(bpy.ops.rbs.build_chain(), {"FINISHED"})
        self.bones = [chain[1] for chain in chains]
        self.settings = bpy.context.scene.rbs_settings
        self.settings.distance_limit_match_mode = "SELECTED_PAIR"
        self.settings.distance_limit_tail_guard = False
        self.settings.distance_limit_min_multiplier = 0.5
        self.settings.distance_limit_multiplier = 1.25

    def add_limit(self):
        _select_pose_bones(self.arm, self.bones, self.bones[0])
        self.assertEqual(bpy.ops.rbs.add_distance_limit(), {"FINISHED"})
        return self.group()

    def group(self):
        helpers = [
            obj for obj in bpy.context.scene.objects
            if obj.get("rbs_armature") == self.arm.name and obj.get("rbs_dist_id")
        ]
        self.assertEqual(len(helpers), 3)
        slider, = [obj for obj in helpers if obj.get("rbs_dist_role") == "SLIDER_LIMIT"]
        point, = [obj for obj in helpers if obj.get("rbs_dist_role") == "ANCHOR_POINT"]
        link, = [obj for obj in helpers if obj.get("rbs_kind") == "DISTANCE_LINK"]
        endpoint_a = bpy.data.objects[slider["rbs_endpoint_a"]]
        endpoint_b = bpy.data.objects[slider["rbs_endpoint_b"]]
        self.assertEqual({endpoint_a["rbs_bone"], endpoint_b["rbs_bone"]}, set(self.bones))
        self.assertEqual(point.rigid_body_constraint.type, "POINT")
        self.assertEqual(slider.rigid_body_constraint.type, "GENERIC")
        self.assertEqual(point.rigid_body_constraint.object1, endpoint_a)
        self.assertEqual(point.rigid_body_constraint.object2, link)
        self.assertEqual(slider.rigid_body_constraint.object1, link)
        self.assertEqual(slider.rigid_body_constraint.object2, endpoint_b)
        return slider, point, (endpoint_a, endpoint_b)

    def distance(self, endpoints, tail=False):
        positions = [
            obj.matrix_world @ Vector((0, 0.5 * obj["rbs_full_length"] if tail else 0, 0))
            for obj in endpoints
        ]
        return (positions[1] - positions[0]).length

    def check_limits(self, slider, mode, initial, bullet_initial, current):
        self.assertEqual(slider["rbs_dist_anchor_mode"], mode)
        mult = self.settings.distance_limit_multiplier
        minimum = self.settings.distance_limit_min_multiplier
        for key, expected in (
            ("rbs_initial_distance", initial),
            ("rbs_bullet_initial_distance", bullet_initial),
            ("rbs_max_distance", initial * mult),
            ("rbs_min_distance", initial * minimum),
            ("rbs_bullet_max_distance", bullet_initial * mult),
            ("rbs_bullet_min_distance", bullet_initial * minimum),
        ):
            self.assertAlmostEqual(slider[key], expected, places=5, msg=key)
        constraint = slider.rigid_body_constraint
        self.assertTrue(constraint.use_limit_lin_x)
        self.assertAlmostEqual(constraint.limit_lin_x_lower, bullet_initial * minimum - current, places=5)
        self.assertAlmostEqual(constraint.limit_lin_x_upper, bullet_initial * mult - current, places=5)

    def test_create_update_and_rebuild_missing_point(self):
        slider, _, endpoints = self.add_limit()
        initial = self.distance(endpoints)
        self.check_limits(slider, "MID", initial, initial, initial)
        original_uid = slider.session_uid

        endpoints[1].location.x += 0.5
        bpy.context.view_layer.update()
        current = self.distance(endpoints)
        self.assertFalse(math.isclose(initial, current, abs_tol=0.01))

        self.settings.distance_limit_multiplier = 1.75
        slider, point, _ = self.add_limit()
        self.assertEqual(slider.session_uid, original_uid)
        self.check_limits(slider, "MID", initial, initial, current)

        bpy.data.objects.remove(point, do_unlink=True)
        slider, _, _ = self.add_limit()
        self.assertNotEqual(slider.session_uid, original_uid)
        self.check_limits(slider, "MID", initial, initial, current)

    def test_anchor_switch_recalculates_bullet_initial(self):
        slider, _, endpoints = self.add_limit()
        initial = self.distance(endpoints)
        self.check_limits(slider, "MID", initial, initial, initial)
        original_uid = slider.session_uid
        tail_distance = self.distance(endpoints, tail=True)
        self.assertFalse(math.isclose(initial, tail_distance, abs_tol=0.01))

        self.settings.distance_limit_tail_guard = True
        slider, _, _ = self.add_limit()
        self.assertNotEqual(slider.session_uid, original_uid)
        self.check_limits(slider, "TAIL", initial, tail_distance, tail_distance)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DistanceLimitRebuildTest)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise AssertionError("Distance-limit rebuild regression failed")
