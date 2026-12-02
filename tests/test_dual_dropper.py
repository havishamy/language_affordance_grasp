"""Physical ranking and complete single/dual request-to-ZIP regressions."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import trimesh

from language_affordance_grasp.api.app import (
    _manual_affordance_ui_html,
    _normalize_manual_affordance_points,
)
from language_affordance_grasp.api.contracts import (
    validate_complex_result,
    required_artifacts,
)
from language_affordance_grasp.dropper_size import (
    pca_obb_size,
    rank_dropper_points,
    rank_exported_droppers,
)
from language_affordance_grasp.instances import (
    SINGLE_OBJECTS,
    DUAL_OBJECTS,
    affordances_for,
    region_pairs,
)
from language_affordance_grasp.pipeline.perception import (
    object_grounding_prompt,
    distinct_instances,
)
from language_affordance_grasp.pose.refinement import refinement_kwargs
from language_affordance_grasp.validation import (
    ContractError,
    validate_request_shape,
    validate_minimum_dropper_size_ratio,
)
from scripts.verify_dual_dropper import FixtureScene, simulate


class SizeRankingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.points = rng.uniform(-1, 1, (4000, 3)) * [0.01, 0.02, 0.07]

    def test_exact_client_algorithm_rotation_translation_and_cube_scaling(self):
        points = self.points.astype(np.float64)
        centered = points - points.mean(0)
        values, axes = np.linalg.eigh(centered.T @ centered / len(points))
        projected = centered @ axes[:, np.argsort(values)[::-1]]
        bounds = np.quantile(projected, [0.01, 0.99], axis=0)
        size = pca_obb_size(points)
        np.testing.assert_array_equal(size["dimensions_m"], bounds[1] - bounds[0])
        self.assertEqual(size["volume_m3"], float(np.prod(bounds[1] - bounds[0])))
        rotation = trimesh.transformations.euler_matrix(0.4, 0.7, 1.1)[:3, :3]
        moved = pca_obb_size(points @ rotation.T + [1, 2, 3])
        np.testing.assert_allclose(
            moved["dimensions_m"], size["dimensions_m"], rtol=1e-11
        )
        self.assertAlmostEqual(
            pca_obb_size(points * 2)["volume_m3"] / size["volume_m3"], 8.0
        )

    def test_both_role_assignments_and_dictionary_order(self):
        for small in ("dropper_a", "dropper_b"):
            large = next(name for name in ("dropper_a", "dropper_b") if name != small)
            result = rank_dropper_points(
                {large: self.points * 2 + [1, 0, 0], small: self.points}
            )
            self.assertEqual(result["small_id"], small)
            self.assertAlmostEqual(result["large_to_small_ratio"], 8.0)

    def test_missing_duplicate_degenerate_nonfinite_and_near_equal_fail(self):
        cases = [
            ({"dropper_a": self.points}, "MISSING_DROPPER_INSTANCE"),
            (
                {"dropper_a": self.points, "dropper_b": self.points.copy()},
                "DUPLICATE_DROPPER_INSTANCES",
            ),
            (
                {"dropper_a": self.points, "dropper_b": self.points + [1, 0, 0]},
                "DROPPER_SIZE_AMBIGUOUS",
            ),
            (
                {"dropper_a": self.points, "dropper_b": np.zeros((20, 3))},
                "INVALID_DROPPER_MODEL",
            ),
            (
                {"dropper_a": self.points, "dropper_b": self.points[:9]},
                "INVALID_DROPPER_MODEL",
            ),
            (
                {"dropper_a": self.points, "dropper_b": self.points * np.nan},
                "INVALID_DROPPER_MODEL",
            ),
        ]
        for points, code in cases:
            with self.subTest(code=code), self.assertRaises(ContractError) as exc:
                rank_dropper_points(points)
            self.assertEqual(exc.exception.payload["code"], code)

    def test_invalid_and_requested_minimum_ratio(self):
        for value in (1, 0, -2, float("nan"), float("inf"), True, "bad"):
            with self.subTest(value=value), self.assertRaises(ContractError):
                validate_minimum_dropper_size_ratio(value)
        points = {"dropper_a": self.points, "dropper_b": self.points * 1.1 + [1, 0, 0]}
        result = rank_dropper_points(points, 1.2)
        self.assertEqual(result["minimum_ratio"], 1.2)
        with self.assertRaises(ContractError):
            rank_dropper_points(points, 1.5)

    def test_instance_class_and_legacy_request_are_preserved(self):
        for objects in (SINGLE_OBJECTS, DUAL_OBJECTS):
            validate_request_shape(objects, affordances_for(objects))
        with self.assertRaises(ContractError):
            validate_request_shape(DUAL_OBJECTS, affordances_for(SINGLE_OBJECTS))
        profile = dict(
            parameters={}, object_overrides={"dropper": {"max_tangent_shift": 0.007}}
        )
        self.assertEqual(
            refinement_kwargs(profile, "dropper_a"),
            refinement_kwargs(profile, "dropper"),
        )
        self.assertEqual(
            refinement_kwargs(profile, "dropper_b"),
            refinement_kwargs(profile, "dropper"),
        )
        descriptions = {name: "完整器皿" for name in DUAL_OBJECTS}
        prompt = object_grounding_prompt(descriptions, DUAL_OBJECTS)
        self.assertIn("两个不同的完整胶头滴瓶", prompt)
        self.assertNotIn("红色", prompt)

    def test_four_masks_reject_contained_duplicate(self):
        masks = {name: np.zeros((100, 160), bool) for name in DUAL_OBJECTS}
        for i, name in enumerate(DUAL_OBJECTS):
            masks[name][10:90, 5 + i * 40 : 30 + i * 40] = True
        self.assertTrue(distinct_instances(masks)["valid"])
        masks["dropper_b"] = masks["dropper_a"].copy()
        self.assertFalse(distinct_instances(masks)["valid"])

    def test_dual_manual_points_and_ui_keep_independent_instances(self):
        points = {
            name: {part: [20.0, 30.0] for part in parts}
            for name, parts in affordances_for(DUAL_OBJECTS).items()
        }
        normalized = _normalize_manual_affordance_points(points, 100, 100, DUAL_OBJECTS)
        self.assertEqual(normalized, points)
        self.assertEqual(len(region_pairs(DUAL_OBJECTS)), 5)
        html = _manual_affordance_ui_html("test", DUAL_OBJECTS)
        self.assertIn('["dropper_a", "bulb"', html)
        self.assertIn('["dropper_b", "bulb"', html)
        self.assertNotIn('value="dropper"', html)


class EndToEndContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.dual = simulate(cls.root / "dual", FixtureScene())

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def require_completed(self, record):
        self.assertEqual(record["state"], "completed", record.get("error"))
        self.assertEqual(record["upload_status"], 202)
        self.assertEqual(record["result_status"], 200)
        self.assertEqual(record["bundle_status"], 200)
        return record["result"]

    def test_complete_four_objects_zip_npz_geometry_and_scale_order(self):
        result = self.require_completed(self.dual)
        self.assertEqual(list(result["objects"]), DUAL_OBJECTS)
        self.assertEqual(result["dropper_size_ranking"]["small_id"], "dropper_a")
        self.assertGreater(
            result["objects"]["dropper_a"]["scale"][0],
            result["objects"]["dropper_b"]["scale"][0],
        )
        self.assertEqual(
            self.dual["calls"],
            [
                ("wide_mouth_bottle", 44),
                ("beaker", 43),
                ("dropper_a", 42),
                ("dropper_b", 41),
            ],
        )
        out = Path(self.dual["job_dir"]) / "output"
        with zipfile.ZipFile(self.root / "dual/all_bundle.zip") as archive:
            self.assertTrue(
                set(required_artifacts(DUAL_OBJECTS)).issubset(archive.namelist())
            )
            self.assertIn("inputs/T_world_ee.json", archive.namelist())
            self.assertIn(
                "00_segmentation/qwen_objects/attempt_1.json", archive.namelist()
            )
            for name in ("dropper_a", "dropper_b"):
                item = result["objects"][name]
                self.assertEqual(item["object_class"], "dropper")
                bulb = item["affordance_regions"]["bulb"]
                with np.load(out / bulb["points_world_npz_artifact"]) as pack:
                    np.testing.assert_array_equal(
                        pack["points_world"], bulb["points_world"]
                    )
                    np.testing.assert_array_equal(pack["scores"], bulb["scores"])
                canonical = trimesh.load(
                    out / item["model_canonical_artifact"], process=False
                ).vertices
                world = trimesh.load(
                    out / item["model_mesh_world_artifact"], process=False
                ).vertices
                T = np.array(item["T_world_object"])
                np.testing.assert_allclose(
                    (canonical * np.array(item["scale"])) @ T[:3, :3].T + T[:3, 3],
                    world,
                    atol=1e-4,
                )

    def test_reverse_sizes_positions_and_perspective(self):
        scene = FixtureScene(
            small_id="dropper_b", swap_positions=True, perspective=True
        )
        small = scene.boxes["dropper_b"]
        large = scene.boxes["dropper_a"]
        self.assertGreater(
            (small[2] - small[0]) * (small[3] - small[1]),
            (large[2] - large[0]) * (large[3] - large[1]),
        )
        result = self.require_completed(
            simulate(self.root / "reversed", scene, minimum_ratio=1.3)
        )
        self.assertEqual(result["dropper_size_ranking"]["small_id"], "dropper_b")
        self.assertEqual(result["dropper_size_ranking"]["minimum_ratio"], 1.3)

    def test_legacy_explicit_and_omitted_request_fields(self):
        for defaults in (False, True):
            record = simulate(
                self.root / f"single_{defaults}",
                FixtureScene(dual=False),
                legacy_defaults=defaults,
            )
            result = self.require_completed(record)
            self.assertEqual(list(result["objects"]), SINGLE_OBJECTS)
            self.assertNotIn("dropper_size_ranking", result)
            self.assertIn("three_object_scene_world_glb", result["artifacts"])
            self.assertEqual(len(record["calls"]), 3)

    def test_missing_duplicate_and_equal_sizes_are_failed_with_debug_zip(self):
        for name, scene, code in [
            ("missing", FixtureScene(missing=True), "QWEN_SAM_INVALID_INSTANCES"),
            ("duplicate", FixtureScene(duplicate=True), "QWEN_SAM_INVALID_INSTANCES"),
            ("equal", FixtureScene(equal_sizes=True), "DROPPER_SIZE_AMBIGUOUS"),
            (
                "reference",
                FixtureScene(corrupt_reference=True),
                "RESULT_CONTRACT_INVALID",
            ),
        ]:
            with self.subTest(name=name):
                record = simulate(self.root / name, scene)
                self.assertEqual(record["state"], "failed")
                self.assertEqual(record["result_status"], 409)
                self.assertEqual(record["error"]["code"], code)
                with zipfile.ZipFile(self.root / name / "all_bundle.zip") as archive:
                    self.assertIn("failure.json", archive.namelist())
                    self.assertIn("inputs/rgb.png", archive.namelist())
                    if name == "equal":
                        self.assertIn("dropper_size_ranking.json", archive.namelist())

    def test_bad_reference_and_false_ranking_cannot_pass_validation(self):
        self.require_completed(self.dual)
        out = Path(self.dual["job_dir"]) / "output"
        metadata = json.loads((Path(self.dual["job_dir"]) / "status.json").read_text())[
            "metadata"
        ]
        for kind in ("reference", "role", "units", "transform"):
            result = copy.deepcopy(self.dual["result"])
            if kind == "reference":
                result["objects"]["dropper_b"]["model_points_world_artifact"] = (
                    "models/dropper_a_world.ply"
                )
            elif kind == "role":
                result["dropper_size_ranking"]["small_id"] = "dropper_b"
            elif kind == "units":
                result["units"] = "millimeters"
            else:
                result["objects"]["dropper_a"]["T_world_object"][0][3] += 0.01
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                validate_complex_result(out, result, result["job_id"], metadata)

    def test_duplicate_serialized_world_models_are_rejected(self):
        self.require_completed(self.dual)
        out = Path(self.dual["job_dir"]) / "output"
        first = out / "models/dropper_a_world.ply"
        second = out / "models/dropper_b_world.ply"
        saved = second.read_bytes()
        try:
            second.write_bytes(first.read_bytes())
            with self.assertRaises(ContractError) as exc:
                rank_exported_droppers(out, self.dual["result"]["objects"])
            self.assertEqual(
                exc.exception.payload["code"], "DUPLICATE_DROPPER_INSTANCES"
            )
        finally:
            second.write_bytes(saved)

    def test_misaligned_npz_scores_cannot_pass_validation(self):
        self.require_completed(self.dual)
        result = self.dual["result"]
        job = Path(self.dual["job_dir"])
        out = job / "output"
        metadata = json.loads((job / "status.json").read_text())["metadata"]
        path = (
            out
            / result["objects"]["dropper_b"]["affordance_regions"]["bulb"][
                "points_world_npz_artifact"
            ]
        )
        saved = path.read_bytes()
        try:
            with np.load(path) as pack:
                points = pack["points_world"].copy()
            np.savez_compressed(
                path,
                points_world=points,
                scores=np.arange(len(points), dtype=np.float32),
            )
            with self.assertRaisesRegex(ValueError, "scores differ"):
                validate_complex_result(out, result, result["job_id"], metadata)
        finally:
            path.write_bytes(saved)
