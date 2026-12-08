"""Regressions from real Qwen outputs and complex-demo backend routing."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from language_affordance_grasp.instances import DUAL_OBJECTS, SINGLE_OBJECTS
from language_affordance_grasp.pipeline.perception import (
    DESCRIPTIONS,
    OBJECTS,
    Perception,
    coordinates,
    distinct_instances,
    object_grounding_prompt,
    parse_json,
    validate_saved_instances,
)
from language_affordance_grasp.validation import ContractError

ROOT = Path(__file__).resolve().parents[1]


class QwenResponseTests(unittest.TestCase):
    def test_object_prompt_keeps_custom_appearance_assigned_to_its_class(self):
        descriptions = {
            **{obj: DESCRIPTIONS[obj] for obj in OBJECTS},
            "wide_mouth_bottle": "顶部带黑色圆盖的矮玻璃瓶。",
        }
        prompt = object_grounding_prompt(descriptions)
        self.assertIn("wide_mouth_bottle：顶部带黑色圆盖的矮玻璃瓶。", prompt)
        self.assertNotIn("白色", prompt)
        self.assertIn("dropper：" + DESCRIPTIONS["dropper"], prompt)
        self.assertIn("bbox必须包含从顶部附件到底部的完整器皿", prompt)

    def test_object_grounding_uses_the_same_bottle_description_in_both_workflows(self):
        default_description = DESCRIPTIONS["wide_mouth_bottle"]
        self.assertIn("白色橡胶塞", default_description)
        for objects in (SINGLE_OBJECTS, DUAL_OBJECTS):
            for description in (
                default_description,
                "顶部带黑色橡胶塞的玻璃广口瓶。",
            ):
                with self.subTest(objects=objects, description=description):
                    runner = Perception.__new__(Perception)
                    runner.instance_ids = objects
                    runner.dual = objects == DUAL_OBJECTS
                    runner.args = SimpleNamespace(
                        wide_mouth_bottle_description=description,
                        beaker_description=DESCRIPTIONS["beaker"],
                        dropper_description=DESCRIPTIONS["dropper"],
                    )
                    runner.rgb = Image.new("RGB", (64, 64))
                    runner.root = Path("unused")
                    runner.query = Mock(
                        side_effect=RuntimeError("stop before inference")
                    )

                    with self.assertRaisesRegex(RuntimeError, "stop before inference"):
                        runner.objects()

                    prompt = runner.query.call_args.args[1]
                    bottle_line = next(
                        line
                        for line in prompt.splitlines()
                        if line.startswith("wide_mouth_bottle")
                    )
                    self.assertEqual(bottle_line.split("：", 1)[1], description)
                    if runner.dual:
                        for dropper in ("dropper_a", "dropper_b"):
                            self.assertIn(
                                f"{dropper}（类别dropper）：顶部有红色橡胶胶头",
                                prompt,
                            )

    def test_observed_missing_outer_list_keeps_coordinates(self):
        raw = '{"found":true,"bbox_2d":[410,93,875,445],"point_2d":[638,238],"negative_points_2d":[410,410],[783,410]}'
        result, repaired = parse_json(raw)
        self.assertTrue(repaired)
        self.assertEqual(result["negative_points_2d"], [[410, 410], [783, 410]])
        converted = coordinates(result, (640, 480))
        np.testing.assert_allclose(converted["point_uv"], [408.32, 114.24])

    def test_observed_extra_list_and_image_boundary(self):
        data = {
            "found": True,
            "bbox_2d": [0, 0, 1000, 1000],
            "point_2d": [1000, 1000],
            "negative_points_2d": [[[300, 200], [400, 300]]],
        }
        result = coordinates(data, (640, 480))
        self.assertEqual(result["point_uv"], [639, 479])
        self.assertTrue(result["coordinate_schema_normalized"])
        self.assertEqual(len(result["negative_points_uv"]), 2)

    def test_missing_and_nonfinite_results_are_not_fabricated(self):
        with self.assertRaises(ValueError):
            coordinates({"found": False}, (640, 480))
        with self.assertRaises(ValueError):
            coordinates(
                {
                    "found": True,
                    "bbox_2d": [0, 0, 1000, 1000],
                    "point_2d": [float("nan"), 20],
                },
                (640, 480),
            )

    def test_contained_duplicate_instances_are_rejected(self):
        small = np.zeros((30, 30), bool)
        small[1:8, 1:8] = True
        large = np.zeros_like(small)
        large[1:15, 1:15] = True
        beaker = np.zeros_like(small)
        beaker[20:28, 20:28] = True
        result = distinct_instances(
            {"wide_mouth_bottle": small, "beaker": beaker, "dropper": large}
        )
        self.assertFalse(result["valid"])
        pair = result["pairs"][1]
        self.assertLess(pair["iou"], 0.85)
        self.assertEqual(pair["intersection_over_smaller"], 1.0)

    def test_manual_saved_masks_cannot_bypass_duplicate_check(self):
        with tempfile.TemporaryDirectory(
            dir=ROOT / "runs", prefix="qwen-manual-"
        ) as tmp:
            root = Path(tmp)
            image = root / "rgb.png"
            Image.new("RGB", (64, 64)).save(image)
            masks = {
                name: np.zeros((64, 64), np.uint8)
                for name in ("wide_mouth_bottle", "beaker", "dropper")
            }
            masks["wide_mouth_bottle"][1:21, 1:21] = 255
            masks["dropper"][1:31, 1:31] = 255
            masks["beaker"][40:60, 40:60] = 255
            for obj, mask in masks.items():
                p = root / "00_segmentation" / obj / "mask.png"
                p.parent.mkdir(parents=True)
                Image.fromarray(mask).save(p)
            with self.assertRaises(ContractError) as error:
                validate_saved_instances(root, image)
            self.assertEqual(
                error.exception.payload["code"], "QWEN_SAM_INVALID_INSTANCES"
            )
            self.assertFalse(
                json.loads(
                    (root / "00_segmentation/instance_validation.json").read_text()
                )["valid"]
            )


class TargetedBulbRecoveryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.runner = Perception.__new__(Perception)
        self.runner.root = self.root
        self.runner.rgb = Image.new("RGB", (150, 110))
        self.runner.array = np.asarray(self.runner.rgb)
        self.runner.dual = True
        self.runner.part_ids = (
            ("wide_mouth_bottle", "stopper"),
            ("wide_mouth_bottle", "body_grasp"),
            ("beaker", "mouth"),
            ("dropper_a", "bulb"),
            ("dropper_b", "bulb"),
        )
        self.masks = {
            "wide_mouth_bottle": self.mask(33, 80, 8, 26),
            "beaker": self.mask(32, 80, 35, 61),
            "dropper_a": self.mask(50, 90, 73, 88),
            "dropper_b": self.mask(45, 88, 108, 129),
        }
        self.cap = self.mask(31, 50, 77, 83)
        self.initial = self.masks["dropper_a"].copy()
        self.candidate = self.initial | self.cap
        self.original_qwen = {
            "bbox_xyxy": [72, 49, 89, 91],
            "point_uv": [80, 75],
            "negative_points_uv": [[117, 75]],
        }
        self.detection_path = self.root / "00_segmentation/dropper_a/detections.json"
        self.detection_path.parent.mkdir(parents=True)
        self.detection_path.write_text(
            json.dumps(
                {
                    "qwen": self.original_qwen,
                    "detections": [{"bbox_xyxy": [73, 50, 88, 90], "confidence": 0.9}],
                }
            )
        )
        self.runner.save_object_mask(
            self.detection_path.parent, "dropper_a", self.initial
        )
        self.runner.segment = Mock(return_value=(self.candidate, 0.92))
        self.failing = ("dropper_a", "bulb")
        self.runner.predict_part = Mock(side_effect=self.predict_part)

    @staticmethod
    def mask(y1, y2, x1, x2):
        mask = np.zeros((110, 150), dtype=bool)
        mask[y1:y2, x1:x2] = True
        return mask

    def predict_part(self, obj, region, mask, directory):
        directory.mkdir(parents=True, exist_ok=True)
        if (obj, region) == self.failing and directory.name != "recovery":
            raise ContractError(
                "affordance_validation",
                "QWEN_SAM_PART_NOT_FOUND",
                "Part mask is empty or outside its object instance",
                obj,
                region,
            )
        if obj == "dropper_a" and directory.name == "recovery":
            return mask & self.cap, {}
        if region == "stopper":
            return mask & self.mask(33, 39, 8, 26), {}
        if region == "body_grasp":
            return mask & self.mask(57, 65, 8, 26), {}
        return mask.copy(), {}

    def test_recovers_only_failed_dropper_and_updates_the_exported_instance(self):
        self.runner.parts(self.masks)
        self.runner.segment.assert_called_once()
        _, expanded = self.runner.segment.call_args.args
        self.assertEqual(expanded["bbox_xyxy"], [67, 30, 94, 93])
        self.assertEqual(expanded["point_uv"], self.original_qwen["point_uv"])
        self.assertEqual(
            expanded["negative_points_uv"], self.original_qwen["negative_points_uv"]
        )
        np.testing.assert_array_equal(self.masks["dropper_a"], self.candidate)
        artifact = np.asarray(Image.open(self.detection_path.parent / "mask.png")) > 0
        np.testing.assert_array_equal(artifact, self.candidate)
        detections = json.loads(self.detection_path.read_text())
        self.assertEqual(detections["qwen"], self.original_qwen)
        self.assertEqual(detections["detections"][0]["bbox_xyxy"], [73, 31, 88, 90])
        self.assertEqual(
            [call.args[:2] for call in self.runner.predict_part.call_args_list],
            [
                *self.runner.part_ids[:-1],
                ("dropper_a", "bulb"),
                ("dropper_b", "bulb"),
            ],
        )
        part_dir = self.root / "01_affordance/dropper_a/bulb"
        np.testing.assert_array_equal(
            np.load(part_dir / "affordance_heatmap.npy") > 0, self.cap
        )
        self.assertTrue(
            json.loads((part_dir / "recovery/verification.json").read_text())[
                "accepted"
            ]
        )

    def test_rejects_expansion_into_a_neighbor(self):
        self.candidate |= self.mask(45, 54, 108, 118)
        with self.assertRaises(ContractError) as exc:
            self.runner.parts(self.masks)
        self.assertEqual(exc.exception.payload["object"], "dropper_a")
        self.assertEqual(exc.exception.payload["code"], "QWEN_SAM_PART_NOT_FOUND")
        np.testing.assert_array_equal(self.masks["dropper_a"], self.initial)
        report = self.root / "01_affordance/dropper_a/bulb/recovery/verification.json"
        data = json.loads(report.read_text())
        self.assertFalse(data["accepted"])
        self.assertGreater(data["added_peer_overlap_fraction"], 0.025)

    def test_successful_predictions_and_other_part_failures_do_not_expand(self):
        self.failing = None
        self.runner.parts(self.masks)
        self.runner.segment.assert_not_called()
        self.failing = ("beaker", "mouth")
        with self.assertRaises(ContractError) as exc:
            self.runner.parts(self.masks)
        self.assertEqual(exc.exception.payload["object"], "beaker")
        self.runner.segment.assert_not_called()

    def test_rejects_two_bulbs_that_overlap_after_recovery(self):
        shared = self.cap & self.mask(31, 33, 77, 83)
        self.masks["dropper_b"] |= shared

        def duplicate(obj, region, mask, directory):
            if (obj, region) == ("dropper_b", "bulb"):
                directory.mkdir(parents=True, exist_ok=True)
                return shared, {}
            return self.predict_part(obj, region, mask, directory)

        self.runner.predict_part.side_effect = duplicate
        with self.assertRaises(ContractError) as exc:
            self.runner.parts(self.masks)
        self.assertEqual(exc.exception.payload["code"], "DUPLICATE_DROPPER_BULB_MASKS")
