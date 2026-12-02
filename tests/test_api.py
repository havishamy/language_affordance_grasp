import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from language_affordance_grasp.api.app import create_app
from language_affordance_grasp.api.settings import ApiSettings
from language_affordance_grasp.api.jobs import JobManager, PipelineJobError
from language_affordance_grasp.utils import write_json
from language_affordance_grasp.instances import DUAL_OBJECTS, affordances_for


def png(array):
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, format="PNG")
    return stream.getvalue()


class ApiContractTests(unittest.TestCase):
    def test_shutdown_releases_idle_worker(self):
        before = {
            t.ident for t in threading.enumerate() if t.name == "qwen-sam3d-worker"
        }
        with TestClient(create_app(self.settings)):
            running = {
                t.ident for t in threading.enumerate() if t.name == "qwen-sam3d-worker"
            }
            self.assertEqual(len(running - before), 1)
        after = {
            t.ident for t in threading.enumerate() if t.name == "qwen-sam3d-worker"
        }
        self.assertEqual(after, before)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        calibration = self.root / "calibration.json"
        write_json(calibration, {"status": "confirmed", "T_ee_cam": np.eye(4).tolist()})
        self.settings = ApiSettings(
            self.root / "jobs",
            Path(__file__).resolve().parents[1] / "scripts/run_demo.sh",
            calibration,
            "test-only-token",
        )
        self.headers = {"Authorization": "Bearer test-only-token"}

    def tearDown(self):
        self.temp.cleanup()

    def files(self):
        camera = dict(width=32, height=24, fx=30, fy=30, cx=16, cy=12)
        return {
            "rgb": ("rgb.png", png(np.zeros((24, 32, 3), np.uint8))),
            "depth": ("depth.png", png(np.full((24, 32), 1000, np.uint16))),
            "camera": ("camera.json", json.dumps(camera)),
            "world_ee": (
                "T_world_ee.json",
                json.dumps({"T_world_ee": np.eye(4).tolist()}),
            ),
        }

    def test_only_supported_routes_and_authorization(self):
        with TestClient(create_app(self.settings)) as client:
            self.assertEqual(client.get("/health").status_code, 401)
            self.assertEqual(
                client.get("/health", headers=self.headers).status_code, 200
            )
            paths = client.get("/openapi.json").json()["paths"]
            self.assertFalse(
                any("stirring" in path or "titration" in path for path in paths)
            )

    def test_bad_request_rejected_before_queueing(self):
        with TestClient(create_app(self.settings)) as client:
            response = client.post(
                "/v1/complex-demo/jobs",
                headers=self.headers,
                files=self.files(),
                data={"capture_id": "test", "requested_objects": "[]"},
            )
            self.assertEqual(response.status_code, 400)
            self.assertFalse(list(self.settings.complex_run_root.glob("*/status.json")))

    def test_dual_invalid_ratio_or_incomplete_regions_rejected_before_queueing(self):
        base = dict(
            capture_id="test",
            requested_objects=json.dumps(DUAL_OBJECTS),
            requested_affordance_regions=json.dumps(affordances_for(DUAL_OBJECTS)),
        )
        cases = [
            {**base, "minimum_dropper_size_ratio": value}
            for value in ("1", "0", "nan", "inf")
        ]
        cases.append(
            {
                **base,
                "requested_affordance_regions": json.dumps(
                    {
                        "wide_mouth_bottle": ["stopper", "body_grasp"],
                        "beaker": ["mouth"],
                        "dropper": ["bulb"],
                    }
                ),
            }
        )
        with TestClient(create_app(self.settings)) as client:
            for data in cases:
                with self.subTest(data=data):
                    response = client.post(
                        "/v1/complex-demo/jobs",
                        headers=self.headers,
                        files=self.files(),
                        data=data,
                    )
                    self.assertEqual(response.status_code, 400, response.text)
                    self.assertFalse(
                        list(self.settings.complex_run_root.glob("*/status.json"))
                    )

    def test_worker_failure_is_queryable_and_result_not_published(self):
        def fail(manager, job_id):
            manager.update("complex_demo", job_id, state="running")
            raise PipelineJobError(
                {
                    "stage": "sam3d_inference",
                    "code": "TEST_FAILURE",
                    "message": "controlled failure",
                }
            )

        with (
            patch.object(JobManager, "_run_complex_demo", fail),
            TestClient(create_app(self.settings)) as client,
        ):
            response = client.post(
                "/v1/complex-demo/jobs",
                headers=self.headers,
                files=self.files(),
                data={"capture_id": "test"},
            )
            self.assertEqual(response.status_code, 202, response.text)
            job_id = response.json()["job_id"]
            for _ in range(100):
                state = client.get(
                    f"/v1/complex-demo/jobs/{job_id}", headers=self.headers
                ).json()
                if state["state"] == "failed":
                    break
                time.sleep(0.01)
            self.assertEqual(state["error"]["code"], "TEST_FAILURE")
            self.assertEqual(
                client.get(
                    f"/v1/complex-demo/jobs/{job_id}/result", headers=self.headers
                ).status_code,
                409,
            )
            self.assertEqual(
                client.get(
                    f"/v1/complex-demo/jobs/{job_id}/bundle", headers=self.headers
                ).status_code,
                409,
            )

    def test_unconfirmed_calibration_still_rejected(self):
        write_json(
            self.settings.calibration_path,
            {"status": "direction_assumed_pending_confirmation"},
        )
        with self.assertRaisesRegex(RuntimeError, "pending"):
            self.settings.validate()
