"""Settings for the three-object API only."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from language_affordance_grasp.config import project_path


@dataclass(frozen=True)
class ApiSettings:
    complex_run_root: Path
    complex_pipeline_script: Path
    calibration_path: Path
    api_token: str
    max_image_bytes: int = 64 * 1024 * 1024
    max_json_bytes: int = 2 * 1024 * 1024

    @classmethod
    def from_env(cls):
        return cls(
            complex_run_root=project_path(
                os.environ.get("LAG_COMPLEX_DEMO_RUN_ROOT", "runs/complex_demo_jobs")
            ),
            complex_pipeline_script=project_path(
                os.environ.get("LAG_COMPLEX_DEMO_PIPELINE", "scripts/run_demo.sh")
            ),
            calibration_path=project_path(
                os.environ.get(
                    "LAG_EYE_IN_HAND_CALIBRATION", "configs/calibration.local.json"
                )
            ),
            api_token=os.environ.get("LAG_API_TOKEN", ""),
            max_image_bytes=int(
                os.environ.get("LAG_API_MAX_IMAGE_BYTES", 64 * 1024 * 1024)
            ),
            max_json_bytes=int(
                os.environ.get("LAG_API_MAX_JSON_BYTES", 2 * 1024 * 1024)
            ),
        )

    def validate(self):
        if not self.api_token:
            raise RuntimeError(
                "LAG_API_TOKEN must be configured before starting the API"
            )
        if not self.calibration_path.is_file():
            raise RuntimeError(f"Calibration file not found: {self.calibration_path}")
        if self.calibration_path.suffix.lower() == ".json":
            payload = json.loads(self.calibration_path.read_text())
            status = (
                str(payload.get("status", "")).lower()
                if isinstance(payload, dict)
                else ""
            )
            if (
                "pending" in status
                and os.environ.get("LAG_ALLOW_UNCONFIRMED_CALIBRATION") != "1"
            ):
                raise RuntimeError(
                    "Calibration direction is marked pending; use a confirmed calibration"
                )
        if not self.complex_pipeline_script.is_file():
            raise RuntimeError(
                f"Pipeline script not found: {self.complex_pipeline_script}"
            )
