"""Known base plane, strict request wiring, and genuine Z-only init audits."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import trimesh
from fastapi.testclient import TestClient

from language_affordance_grasp.api.app import create_app
from language_affordance_grasp.api.jobs import JobManager, PipelineJobError
from language_affordance_grasp.api.settings import ApiSettings
from language_affordance_grasp.config import PROJECT_ROOT
from language_affordance_grasp.geometry import SAM3D_TO_OPENCV
from language_affordance_grasp.instances import SINGLE_OBJECTS, DUAL_OBJECTS
from language_affordance_grasp.table_reference import (
    BASE_TABLE_REFERENCE,
    parse_reference,
    initialize_pose_z_only,
    initialize_camera_pose_z_only,
    plane_in_camera,
    validate_confirmation,
    result_confirmation,
)
from language_affordance_grasp.utils import write_json
from scripts.verify_dual_dropper import FixtureScene, simulate


class BaseTableMathTests(unittest.TestCase):
    def test_legacy_branch_still_uses_depth_fit_and_depth_anchor(self):
        from language_affordance_grasp.pose import recovery

        mask = np.zeros((64, 64), bool)
        mask[10:40, 20:44] = True
        K = np.array([[80, 0, 32], [0, 80, 32], [0, 0, 1]], dtype=np.float32)
        mesh = trimesh.creation.cylinder(radius=0.1, height=0.4, sections=16)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                recovery, "estimate_table_plane", wraps=recovery.estimate_table_plane
            ) as fit,
            patch.object(
                recovery,
                "estimate_bottom_table_depth_anchor",
                wraps=recovery.estimate_bottom_table_depth_anchor,
            ) as anchor,
            patch.object(
                recovery,
                "make_silhouette_renderer",
                side_effect=RuntimeError("stop before optimizer"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "stop before optimizer"):
                recovery.recover_glass_pose_depth_anchor(
                    rgb_image=np.zeros((64, 64, 3), np.uint8),
                    depth_image=np.full((64, 64), 0.65, np.float32),
                    object_mask=mask,
                    intrinsics=K,
                    sam3d_output={"glb": mesh},
                    output_dir=tmp,
                    device="cpu",
                    refinement_options={
                        "axis_method": "vertex_pca",
                        "direction_search": "initial_only",
                        "axis_direction_policy": "silhouette",
                    },
                )
            fit.assert_called_once()
            anchor.assert_called_once()

    def test_reference_is_strict_and_preserves_all_requested_values(self):
        self.assertIsNone(parse_reference(None))
        value = json.dumps(BASE_TABLE_REFERENCE)
        self.assertEqual(parse_reference(value), BASE_TABLE_REFERENCE)
        cases = [
            "",
            "null",
            "{}",
            "base",
            {**BASE_TABLE_REFERENCE, "frame": "world"},
            {**BASE_TABLE_REFERENCE, "normal": [False, 0, 1]},
            {**BASE_TABLE_REFERENCE, "offset_m": 0.01},
            {**BASE_TABLE_REFERENCE, "units": "millimeters"},
            {**BASE_TABLE_REFERENCE, "allowed_adjustment": "xyz"},
            {**BASE_TABLE_REFERENCE, "preserve_object_rotation": False},
            {**BASE_TABLE_REFERENCE, "postsolve_scene_transform": True},
            {**BASE_TABLE_REFERENCE, "extra": 1},
        ]
        for value in cases:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_reference(value)

    def test_plane_is_same_world_z_in_both_camera_bases(self):
        camera = trimesh.transformations.euler_matrix(0.7, -0.3, 1.1)
        camera[:3, 3] = [0.1, -0.4, 0.62]
        points = np.random.default_rng(7).normal(size=(100, 3))
        for transform in (camera, camera @ SAM3D_TO_OPENCV):
            n, d = plane_in_camera(transform, BASE_TABLE_REFERENCE)
            expected = (points @ transform[:3, :3].T + transform[:3, 3])[:, 2]
            np.testing.assert_allclose(points @ n + d, expected, rtol=0, atol=1e-14)

    def test_world_initialization_changes_only_z_and_leaves_inputs_untouched(self):
        vertices = trimesh.creation.icosphere(subdivisions=1).vertices
        T = trimesh.transformations.euler_matrix(0.4, 0.2, -0.6)
        T[:3, 3] = [0.2, -0.1, 0.19]
        saved = T.copy()
        points = vertices.copy()
        scale = np.array([0.03, 0.02, 0.09])
        original_scale = scale.copy()
        after, audit = initialize_pose_z_only(vertices, T, scale, BASE_TABLE_REFERENCE)
        delta = after - T
        delta[2, 3] = 0
        np.testing.assert_array_equal(delta, np.zeros((4, 4)))
        self.assertLess(abs(audit["support_min_z_after_m"]), 1e-12)
        np.testing.assert_array_equal(T, saved)
        np.testing.assert_array_equal(vertices, points)
        np.testing.assert_array_equal(scale, original_scale)
        self.assertEqual(audit["scale_before"], audit["scale_after"])

    def test_camera_translation_can_change_xyz_but_world_xy_rotation_are_fixed(self):
        camera = trimesh.transformations.euler_matrix(0.5, 0.8, -0.4)
        camera[:3, 3] = [0.1, 0.2, 0.7]
        pose = trimesh.transformations.euler_matrix(0.2, -0.1, 0.4)
        pose[:3, 3] = [0.03, -0.02, 0.35]
        vertices = trimesh.creation.box().vertices
        initialized, audit = initialize_camera_pose_z_only(
            vertices, pose, 0.08, camera, BASE_TABLE_REFERENCE
        )
        before = camera @ pose
        after = camera @ initialized
        np.testing.assert_allclose(after[:2], before[:2], rtol=0, atol=1e-14)
        np.testing.assert_allclose(after[:3, :3], before[:3, :3], rtol=0, atol=1e-14)
        self.assertTrue(np.all(np.abs(initialized[:3, 3] - pose[:3, 3]) > 1e-5))
        self.assertLess(abs(audit["support_min_z_after_m"]), 1e-12)

    def test_confirmation_rejects_missing_audits_and_forged_support_or_pose(self):
        vertices = trimesh.creation.box().vertices
        T = np.eye(4)
        T[2, 3] = 0.2
        _, audit = initialize_pose_z_only(vertices, T, 0.05, BASE_TABLE_REFERENCE)
        good = result_confirmation(BASE_TABLE_REFERENCE, {"beaker": audit})
        for kind in ("applied", "missing", "xy", "rotation", "scale", "support"):
            value = copy.deepcopy(good)
            if kind == "applied":
                value["applied"] = False
            elif kind == "missing":
                value["objects"] = {}
            elif kind == "xy":
                value["objects"]["beaker"]["T_world_object_after"][0][3] += 0.001
            elif kind == "rotation":
                value["objects"]["beaker"]["T_world_object_after"][0][1] += 0.001
            elif kind == "scale":
                value["objects"]["beaker"]["scale_after"][0] *= 2
            else:
                value["objects"]["beaker"]["support_min_z_before_m"] += 0.01
                value["objects"]["beaker"]["T_world_object_after"][2][3] -= 0.01
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                validate_confirmation(value, BASE_TABLE_REFERENCE, {"beaker": vertices})

    def test_recovery_base_branch_never_fits_or_samples_a_depth_table(self):
        from language_affordance_grasp.pose import recovery

        mask = np.zeros((64, 64), bool)
        mask[10:40, 20:44] = True
        camera = np.eye(4)
        camera[:3, :3] = np.diag([-1, 1, -1])
        camera[2, 3] = 0.65
        K = np.array([[80, 0, 32], [0, 80, 32], [0, 0, 1]], dtype=np.float32)
        mesh = trimesh.creation.cylinder(radius=0.1, height=0.4, sections=16)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                recovery,
                "estimate_table_plane",
                side_effect=AssertionError("depth fitting forbidden"),
            ) as fit,
            patch.object(
                recovery,
                "estimate_bottom_table_depth_anchor",
                side_effect=AssertionError("depth anchoring forbidden"),
            ) as anchor,
            patch.object(
                recovery,
                "make_silhouette_renderer",
                side_effect=RuntimeError("stop before optimizer"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "stop before optimizer"):
                recovery.recover_glass_pose_depth_anchor(
                    rgb_image=np.zeros((64, 64, 3), np.uint8),
                    depth_image=np.zeros((64, 64), np.float32),
                    object_mask=mask,
                    intrinsics=K,
                    sam3d_output={"glb": mesh},
                    output_dir=tmp,
                    device="cpu",
                    table_plane_reference=BASE_TABLE_REFERENCE,
                    world_from_camera=camera,
                    refinement_options={
                        "axis_method": "vertex_pca",
                        "direction_search": "initial_only",
                        "axis_direction_policy": "silhouette",
                    },
                )
            fit.assert_not_called()
            anchor.assert_not_called()


class BaseTableApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        calibration = self.root / "calibration.json"
        write_json(calibration, dict(status="confirmed", T_ee_cam=np.eye(4).tolist()))
        self.settings = ApiSettings(
            self.root / "jobs",
            PROJECT_ROOT / "scripts/run_demo.sh",
            calibration,
            "table-test-token",
        )
        self.headers = {"Authorization": "Bearer table-test-token"}

    def tearDown(self):
        self.temp.cleanup()

    def test_openapi_declares_optional_multipart_field_and_bad_request_is_rejected(
        self,
    ):
        with TestClient(create_app(self.settings)) as client:
            schema = client.get("/openapi.json", headers=self.headers).json()
            ref = schema["paths"]["/v1/complex-demo/jobs"]["post"]["requestBody"][
                "content"
            ]["multipart/form-data"]["schema"]["$ref"].split("/")[-1]
            body = schema["components"]["schemas"][ref]
            self.assertIn("table_plane_reference", body["properties"])
            self.assertNotIn("table_plane_reference", body.get("required", []))
            for value in (
                "",
                "base",
                "null",
                "{}",
                json.dumps({**BASE_TABLE_REFERENCE, "preserve_object_xy": False}),
            ):
                response = client.post(
                    "/v1/complex-demo/jobs",
                    headers=self.headers,
                    files=FixtureScene(dual=False).uploads(),
                    data=dict(capture_id="invalid", table_plane_reference=value),
                )
                self.assertEqual(response.status_code, 400, response.text)
            self.assertFalse(list(self.settings.complex_run_root.glob("*/status.json")))

    def test_request_file_metadata_survive_worker_restart_and_no_reference_leaks(self):
        manager = JobManager(self.settings)
        metadata = dict(
            capture_id="restart",
            depth_scale=0.001,
            requested_objects=SINGLE_OBJECTS,
            requested_affordance_regions={
                "wide_mouth_bottle": ["stopper", "body_grasp"],
                "beaker": ["mouth"],
                "dropper": ["bulb"],
            },
            table_plane_reference=copy.deepcopy(BASE_TABLE_REFERENCE),
        )
        try:
            job = manager.create_job("complex_demo", metadata)
            job_id = job["job_id"]
            folder = manager.job_dir("complex_demo", job_id)
            write_json(
                folder / "inputs/table_plane_reference.json", BASE_TABLE_REFERENCE
            )
            manager.update("complex_demo", job_id, state="failed")
        finally:
            manager.close()
        restarted = JobManager(self.settings)
        try:
            self.assertEqual(
                restarted.get("complex_demo", job_id)["metadata"][
                    "table_plane_reference"
                ],
                BASE_TABLE_REFERENCE,
            )
            with patch.object(restarted, "_run_subprocess") as run:
                with self.assertRaises(PipelineJobError):
                    restarted._run_complex_demo(job_id)
                command = run.call_args.args[2]
                self.assertEqual(
                    command[command.index("--table-plane-reference") + 1],
                    str(folder / "inputs/table_plane_reference.json"),
                )
            (folder / "inputs/table_plane_reference.json").unlink()
            with patch.object(restarted, "_run_subprocess") as run:
                with self.assertRaises(PipelineJobError) as exc:
                    restarted._run_complex_demo(job_id)
                self.assertEqual(
                    exc.exception.error["code"], "INVALID_TABLE_PLANE_REFERENCE"
                )
                run.assert_not_called()
            metadata.pop("table_plane_reference")
            other = restarted.create_job("complex_demo", metadata)
            with patch.object(restarted, "_run_subprocess") as run:
                with self.assertRaises(PipelineJobError):
                    restarted._run_complex_demo(other["job_id"])
                self.assertNotIn("--table-plane-reference", run.call_args.args[2])
        finally:
            restarted.close()

    def test_three_and_four_objects_have_genuine_matching_api_zip_audits(self):
        for dual in (False, True):
            with self.subTest(dual=dual):
                record = simulate(
                    self.root / str(dual),
                    FixtureScene(dual=dual),
                    table_plane_reference=BASE_TABLE_REFERENCE,
                )
                self.assertEqual(record["state"], "completed", record.get("error"))
                result = record["result"]
                confirmation = result["table_plane_reference"]
                expected = DUAL_OBJECTS if dual else SINGLE_OBJECTS
                self.assertEqual(list(confirmation["objects"]), expected)
                self.assertEqual(set(record["initializations"]), set(expected))
                with zipfile.ZipFile(
                    self.root / str(dual) / "all_bundle.zip"
                ) as archive:
                    self.assertEqual(
                        json.loads(archive.read("result.json"))[
                            "table_plane_reference"
                        ],
                        confirmation,
                    )
                    self.assertEqual(
                        json.loads(archive.read("inputs/table_plane_reference.json")),
                        BASE_TABLE_REFERENCE,
                    )
                for name in expected:
                    audit = confirmation["objects"][name]
                    self.assertEqual(audit["scale_before"], audit["scale_after"])
                    self.assertLess(abs(audit["support_min_z_after_m"]), 1e-6)
                    self.assertNotEqual(
                        audit["T_world_object_after"],
                        result["objects"][name]["T_world_object"],
                    )

    def test_cached_mesh_still_initializes_each_request_without_reference_leak(self):
        for reference in (BASE_TABLE_REFERENCE, None):
            with self.subTest(reference=reference):
                record = simulate(
                    self.root / f"cached_{reference is not None}",
                    FixtureScene(dual=False),
                    table_plane_reference=reference,
                    cached_mesh=True,
                )
                self.assertEqual(record["state"], "completed", record.get("error"))
                self.assertEqual(record["calls"], [])
                if reference is not None:
                    self.assertEqual(
                        set(record["initializations"]), set(SINGLE_OBJECTS)
                    )
                    self.assertTrue(
                        record["result"]["table_plane_reference"]["applied"]
                    )
                else:
                    self.assertEqual(record["initializations"], {})
                    self.assertNotIn("table_plane_reference", record["result"])


if __name__ == "__main__":
    unittest.main()
