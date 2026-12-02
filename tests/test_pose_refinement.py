import copy
import json
from pathlib import Path
import tempfile
import unittest

from language_affordance_grasp.pose.refinement import (
    load_profile,
    refinement_kwargs,
    validate_parameters,
)


class RefinementProfileTests(unittest.TestCase):
    def test_default_optimizes_both_directions_with_soft_support_tiebreak(self):
        profile = load_profile()
        for obj in ("wide_mouth_bottle", "beaker", "dropper"):
            options = refinement_kwargs(profile, obj)["refinement_options"]
            self.assertEqual(options["direction_search"], "optimize_both")
            self.assertEqual(options["forced_axis_sign"], 0)
            self.assertEqual(options["direction_choice"], "support_tiebreak")
            self.assertEqual(options["axis_direction_policy"], "audit_geometry")

    def test_legacy_is_unchanged_when_selected_file_is_supplied(self):
        profile = load_profile("/nonexistent/profile.json", mode="legacy")
        params = refinement_kwargs(profile, "beaker")
        self.assertEqual(params["optimize_steps"], 120)
        self.assertEqual(params["max_tangent_shift"], 0.005)
        self.assertEqual(params["scale_search_steps"], 19)
        self.assertNotIn("refinement_options", params)

    def test_object_options_merge_without_mutating_shared_profile(self):
        profile = {
            "parameters": {
                "optimize_steps": 80,
                "refinement_options": {"summary_only": True, "max_lift_m": 0.005},
            },
            "object_overrides": {
                "beaker": {"refinement_options": {"max_lift_m": 0.002}}
            },
        }
        original = copy.deepcopy(profile)
        beaker = refinement_kwargs(profile, "beaker")
        dropper = refinement_kwargs(profile, "dropper")
        self.assertTrue(beaker["refinement_options"]["summary_only"])
        self.assertEqual(beaker["refinement_options"]["max_lift_m"], 0.002)
        self.assertEqual(dropper["refinement_options"]["max_lift_m"], 0.005)
        self.assertEqual(profile, original)

    def test_bad_parameter_names_and_units_fail_before_gpu_loading(self):
        for params in (
            {"max_shift_cm": 2},
            {"lr_scale": float("nan")},
            {"refinement_options": {"max_lift_m": 5}},
            {"refinement_options": {"max_tilt_deg": 60}},
            {"refinement_options": {"summary_only": "false"}},
            {"optimize_steps": 0},
        ):
            with self.subTest(params=params), self.assertRaises(ValueError):
                validate_parameters(params)

    def test_selected_profile_records_source_and_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "profile.json"
            p.write_text(
                json.dumps({"name": "test", "parameters": {"optimize_steps": 80}})
            )
            profile = load_profile(p)
            self.assertEqual(profile["source"], str(p.resolve()))
            self.assertEqual(len(profile["sha256"]), 64)
            self.assertEqual(refinement_kwargs(profile)["optimize_steps"], 80)

    def test_axis_method_cannot_be_selected_by_object_name(self):
        profile = {
            "parameters": {"refinement_options": {"axis_method": "slice_centerline"}},
            "object_overrides": {
                "beaker": {"refinement_options": {"axis_method": "support_plane"}}
            },
        }
        with self.assertRaises(ValueError):
            refinement_kwargs(profile, "beaker")


if __name__ == "__main__":
    unittest.main()
