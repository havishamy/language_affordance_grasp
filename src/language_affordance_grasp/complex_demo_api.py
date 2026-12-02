from __future__ import annotations

import hmac
import hashlib
import json
import math
import os
import queue
import re
import shutil
import subprocess
import threading
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image as PILImage

from language_affordance_grasp.complex_demo_export import (
    ContractError,
    SUPPORTED_AFFORDANCES,
    SUPPORTED_OBJECTS,
    validate_inputs,
    validate_request_shape,
    write_json,
)
from language_affordance_grasp.titration_api import (
    ApiSettings as TitrationApiSettings,
    build_bundle as build_titration_bundle,
    save_upload,
    tail_text,
    utc_now,
)


Workflow = Literal["titration", "complex_demo", "stirring"]

MANUAL_AFFORDANCE_POINT_PATHS = (
    ("wide_mouth_bottle", "stopper"),
    ("wide_mouth_bottle", "body_grasp"),
    ("beaker", "mouth"),
    ("dropper", "bulb"),
)


@dataclass(frozen=True)
class ApiSettings:
    titration_run_root: Path
    complex_run_root: Path
    stirring_run_root: Path
    titration_pipeline_script: Path
    complex_pipeline_script: Path
    stirring_pipeline_script: Path
    calibration_path: Path
    api_token: str
    max_image_bytes: int = 64 * 1024 * 1024
    max_json_bytes: int = 2 * 1024 * 1024

    @classmethod
    def from_env(cls) -> "ApiSettings":
        repo = Path(os.environ.get("LAG_REPO", "/home/dsj/code/language_affordance_grasp"))
        calibration = os.environ.get("LAG_EYE_IN_HAND_CALIBRATION", "")
        return cls(
            titration_run_root=Path(
                os.environ.get("LAG_TITRATION_RUN_ROOT", os.environ.get("LAG_API_RUN_ROOT", str(repo / "runs" / "api_jobs")))
            ),
            complex_run_root=Path(os.environ.get("LAG_COMPLEX_DEMO_RUN_ROOT", str(repo / "runs" / "complex_demo_jobs"))),
            stirring_run_root=Path(os.environ.get("LAG_STIRRING_RUN_ROOT", str(repo / "runs" / "stirring_jobs"))),
            titration_pipeline_script=Path(
                os.environ.get("LAG_TITRATION_PIPELINE", str(repo / "scripts" / "run_titration_two_object.sh"))
            ),
            complex_pipeline_script=Path(
                os.environ.get("LAG_COMPLEX_DEMO_PIPELINE", str(repo / "scripts" / "run_complex_demo_three_object.sh"))
            ),
            stirring_pipeline_script=Path(
                os.environ.get("LAG_STIRRING_PIPELINE", str(repo / "scripts" / "run_glass_rod_stirring.sh"))
            ),
            calibration_path=Path(calibration) if calibration else Path(""),
            api_token=os.environ.get("LAG_API_TOKEN", ""),
            max_image_bytes=int(os.environ.get("LAG_API_MAX_IMAGE_BYTES", str(64 * 1024 * 1024))),
            max_json_bytes=int(os.environ.get("LAG_API_MAX_JSON_BYTES", str(2 * 1024 * 1024))),
        )

    def validate(self) -> None:
        TitrationApiSettings(
            run_root=self.titration_run_root,
            pipeline_script=self.titration_pipeline_script,
            calibration_path=self.calibration_path,
            api_token=self.api_token,
            max_image_bytes=self.max_image_bytes,
            max_json_bytes=self.max_json_bytes,
        ).validate()
        if not self.complex_pipeline_script.is_file():
            raise RuntimeError(f"Complex-demo pipeline script not found: {self.complex_pipeline_script}")
        if not self.stirring_pipeline_script.is_file():
            raise RuntimeError(f"Stirring pipeline script not found: {self.stirring_pipeline_script}")
        roots = {self.titration_run_root.resolve(), self.complex_run_root.resolve(), self.stirring_run_root.resolve()}
        if len(roots) != 3:
            raise RuntimeError("Titration, complex-demo, and stirring run roots must be different")


class PipelineJobError(RuntimeError):
    def __init__(self, error: dict[str, Any]) -> None:
        super().__init__(str(error.get("message", "Pipeline job failed")))
        self.error = error


class UnifiedJobManager:
    """One worker queue for both endpoint families, so GPU jobs never overlap."""

    def __init__(self, settings: ApiSettings):
        self.settings = settings
        self._roots = {
            "titration": settings.titration_run_root,
            "complex_demo": settings.complex_run_root,
            "stirring": settings.stirring_run_root,
        }
        for root in self._roots.values():
            root.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[Workflow, dict[str, dict[str, Any]]] = {
            "titration": {},
            "complex_demo": {},
            "stirring": {},
        }
        self._lock = threading.RLock()
        self._queue: queue.Queue[tuple[Workflow, str]] = queue.Queue()
        self._load_existing_jobs()
        self._worker = threading.Thread(target=self._worker_loop, name="unified-gpu-worker", daemon=True)
        self._worker.start()

    def job_dir(self, workflow: Workflow, job_id: str) -> Path:
        try:
            normalized = str(uuid.UUID(job_id))
        except ValueError as exc:
            raise KeyError(job_id) from exc
        return self._roots[workflow] / normalized

    def _status_path(self, workflow: Workflow, job_id: str) -> Path:
        return self.job_dir(workflow, job_id) / "status.json"

    def _load_existing_jobs(self) -> None:
        for workflow, root in self._roots.items():
            for status_path in root.glob("*/status.json"):
                try:
                    payload = json.loads(status_path.read_text(encoding="utf-8"))
                    job_id = str(uuid.UUID(str(payload["job_id"])))
                except Exception:
                    continue
                if payload.get("state") in {"queued", "running", "uploading"}:
                    payload.update(
                        state="interrupted",
                        updated_at=utc_now(),
                        error={
                            "stage": "queue",
                            "object": None,
                            "region": None,
                            "code": "SERVER_RESTARTED",
                            "message": "API server restarted while this job was pending or running; resubmit the capture.",
                        }
                        if workflow in {"complex_demo", "stirring"}
                        else "API server restarted while this job was pending or running; resubmit the capture.",
                    )
                    write_json(status_path, payload)
                self._jobs[workflow][job_id] = payload

    def create_job(self, workflow: Workflow, metadata: dict[str, Any]) -> dict[str, Any]:
        job_id = str(uuid.uuid4())
        job_dir = self.job_dir(workflow, job_id)
        (job_dir / "inputs").mkdir(parents=True)
        payload = {
            "job_id": job_id,
            "workflow": workflow,
            "state": "uploading",
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "metadata": metadata,
            "error": None,
            "result": None,
        }
        with self._lock:
            self._jobs[workflow][job_id] = payload
            self._persist(workflow, payload)
        return json.loads(json.dumps(payload))

    def enqueue(self, workflow: Workflow, job_id: str) -> dict[str, Any]:
        payload = self.update(workflow, job_id, state="queued")
        self._queue.put((workflow, job_id))
        return payload

    def resume_complex_with_manual_affordances(
        self, job_id: str, points: dict[str, dict[str, list[float]]]
    ) -> dict[str, Any]:
        with self._lock:
            if job_id not in self._jobs["complex_demo"]:
                raise KeyError(job_id)
            current = self._jobs["complex_demo"][job_id]
            if current.get("state") not in {"failed", "interrupted"}:
                raise ValueError(f"Job state is {current.get('state')}; only failed/interrupted jobs can resume")
            history = list(current.get("attempt_history", []))
            history.append(
                {
                    "state": current.get("state"),
                    "started_at": current.get("started_at"),
                    "failed_at": current.get("failed_at"),
                    "updated_at": current.get("updated_at"),
                    "error": current.get("error"),
                    "command": current.get("command"),
                }
            )
            metadata = dict(current.get("metadata", {}))
            metadata.update(
                affordance_source="manual",
                manual_affordance_points=points,
                manual_affordance_submitted_at=utc_now(),
            )
            current.update(
                state="queued",
                updated_at=utc_now(),
                metadata=metadata,
                attempt_history=history,
                error=None,
                result=None,
                resumed_at=utc_now(),
            )
            self._persist("complex_demo", current)
            payload = json.loads(json.dumps(current))
        self._queue.put(("complex_demo", job_id))
        return payload

    def get(self, workflow: Workflow, job_id: str) -> dict[str, Any]:
        with self._lock:
            if job_id not in self._jobs[workflow]:
                raise KeyError(job_id)
            return json.loads(json.dumps(self._jobs[workflow][job_id]))

    def update(self, workflow: Workflow, job_id: str, **changes: Any) -> dict[str, Any]:
        with self._lock:
            if job_id not in self._jobs[workflow]:
                raise KeyError(job_id)
            self._jobs[workflow][job_id].update(changes)
            self._jobs[workflow][job_id]["updated_at"] = utc_now()
            self._persist(workflow, self._jobs[workflow][job_id])
            return json.loads(json.dumps(self._jobs[workflow][job_id]))

    def remove_failed_upload(self, workflow: Workflow, job_id: str) -> None:
        shutil.rmtree(self.job_dir(workflow, job_id), ignore_errors=True)
        with self._lock:
            self._jobs[workflow].pop(job_id, None)

    def _persist(self, workflow: Workflow, payload: dict[str, Any]) -> None:
        write_json(self._status_path(workflow, payload["job_id"]), payload)

    def _worker_loop(self) -> None:
        while True:
            workflow, job_id = self._queue.get()
            try:
                if workflow == "titration":
                    self._run_titration(job_id)
                elif workflow == "complex_demo":
                    self._run_complex_demo(job_id)
                else:
                    self._run_stirring(job_id)
            except PipelineJobError as exc:
                self.update(workflow, job_id, state="failed", error=exc.error, failed_at=utc_now())
            except Exception as exc:
                if workflow in {"complex_demo", "stirring"}:
                    error: Any = {
                        "stage": "api_worker",
                        "object": None,
                        "region": None,
                        "code": "UNEXPECTED_WORKER_ERROR",
                        "message": f"{type(exc).__name__}: {exc}",
                    }
                else:
                    error = f"{type(exc).__name__}: {exc}"
                self.update(workflow, job_id, state="failed", error=error, failed_at=utc_now())
            finally:
                self._queue.task_done()

    def _run_subprocess(self, workflow: Workflow, job_id: str, command: list[str]) -> None:
        job_dir = self.job_dir(workflow, job_id)
        self.update(workflow, job_id, state="running", command=command, started_at=utc_now())
        worker_log = job_dir / "worker.log"
        with worker_log.open("wb") as log_handle:
            process = subprocess.run(command, stdout=log_handle, stderr=subprocess.STDOUT, check=False)
        if process.returncode == 0:
            return
        if workflow in {"complex_demo", "stirring"}:
            failure_path = job_dir / "output" / "failure.json"
            if failure_path.is_file():
                try:
                    error = json.loads(failure_path.read_text(encoding="utf-8"))
                except Exception:
                    error = None
            else:
                error = None
            if not isinstance(error, dict):
                error = {
                    "stage": "pipeline",
                    "object": None,
                    "region": None,
                    "code": "PIPELINE_EXIT_NONZERO",
                    "message": f"Pipeline exited with code {process.returncode}: {tail_text(worker_log, 40)}",
                }
            raise PipelineJobError(error)
        raise RuntimeError(f"pipeline exited with code {process.returncode}\n{tail_text(worker_log, 80)}")

    def _run_titration(self, job_id: str) -> None:
        job = self.get("titration", job_id)
        job_dir = self.job_dir("titration", job_id)
        input_dir = job_dir / "inputs"
        output_dir = job_dir / "output"
        metadata = job["metadata"]
        command = [
            str(self.settings.titration_pipeline_script),
            "--rgb", str(input_dir / "rgb.png"),
            "--depth", str(input_dir / "depth.png"),
            "--intrinsics", str(input_dir / "camera.json"),
            "--calibration", str(self.settings.calibration_path),
            "--world-ee", str(input_dir / "T_world_ee.json"),
            "--depth-scale", str(metadata["depth_scale"]),
            "--output-dir", str(output_dir),
        ]
        gpu = os.environ.get("LAG_FORCE_GPU", metadata.get("gpu"))
        if gpu is not None:
            command.extend(["--gpu", str(gpu)])
        self._run_subprocess("titration", job_id, command)
        targets_path = output_dir / "04_targets" / "titration_targets.json"
        if not targets_path.is_file():
            raise FileNotFoundError(f"Pipeline completed without target output: {targets_path}")
        targets = json.loads(targets_path.read_text(encoding="utf-8"))
        result = {
            "units": "meters",
            "frame": "world",
            "dropper_bulb_center_world": targets["dropper_bulb"]["center_world"],
            "beaker_mouth_center_world": targets["beaker_mouth"]["center_world"],
            "dropper_bulb_center_pixel_uv": targets["dropper_bulb"].get("center_pixel_uv"),
            "beaker_mouth_center_pixel_uv": targets["beaker_mouth"].get("center_pixel_uv"),
            "targets_json": "output/04_targets/titration_targets.json",
            "overlay": "output/04_targets/target_centers_overlay.png",
        }
        self.update("titration", job_id, state="completed", result=result, completed_at=utc_now(), error=None)

    def _run_complex_demo(self, job_id: str) -> None:
        job = self.get("complex_demo", job_id)
        job_dir = self.job_dir("complex_demo", job_id)
        input_dir = job_dir / "inputs"
        output_dir = job_dir / "output"
        metadata = job["metadata"]
        command = [
            str(self.settings.complex_pipeline_script),
            "--rgb", str(input_dir / "rgb.png"),
            "--depth", str(input_dir / "depth.png"),
            "--intrinsics", str(input_dir / "camera.json"),
            "--calibration", str(self.settings.calibration_path),
            "--world-ee", str(input_dir / "T_world_ee.json"),
            "--depth-scale", str(metadata["depth_scale"]),
            "--capture-id", metadata["capture_id"],
            "--job-id", job_id,
            "--requested-objects-json", json.dumps(metadata["requested_objects"], separators=(",", ":")),
            "--requested-affordance-regions-json", json.dumps(
                metadata["requested_affordance_regions"], separators=(",", ":")
            ),
            "--output-dir", str(output_dir),
        ]
        manual_points = metadata.get("manual_affordance_points")
        if manual_points is not None:
            command.extend(
                ["--manual-affordance-points-json", json.dumps(manual_points, separators=(",", ":"))]
            )
        gpu = os.environ.get("LAG_FORCE_GPU", metadata.get("gpu"))
        if gpu is not None:
            command.extend(["--gpu", str(gpu)])
        self._run_subprocess("complex_demo", job_id, command)
        result_path = output_dir / "result.json"
        if not result_path.is_file():
            raise PipelineJobError(
                {
                    "stage": "result_export",
                    "object": None,
                    "region": None,
                    "code": "MISSING_RESULT_JSON",
                    "message": f"Pipeline completed without {result_path}",
                }
            )
        result = json.loads(result_path.read_text(encoding="utf-8"))
        validate_complex_result(output_dir, result, job_id, metadata)
        completed_at = utc_now()
        job = self.get("complex_demo", job_id)
        job_document = {
            **job,
            "state": "completed",
            "updated_at": completed_at,
            "completed_at": completed_at,
            "error": None,
            "result": {"result_json": "output/result.json"},
        }
        write_json(output_dir / "job.json", job_document)
        build_complex_bundle(job_dir, "results")
        self.update(
            "complex_demo",
            job_id,
            state="completed",
            result={"result_json": "output/result.json"},
            completed_at=completed_at,
            error=None,
        )

    def _run_stirring(self, job_id: str) -> None:
        job = self.get("stirring", job_id)
        job_dir = self.job_dir("stirring", job_id)
        input_dir = job_dir / "inputs"
        output_dir = job_dir / "output"
        metadata = job["metadata"]
        command = [
            str(self.settings.stirring_pipeline_script),
            "--rgb", str(input_dir / "rgb.png"),
            "--depth", str(input_dir / "depth.png"),
            "--intrinsics", str(input_dir / "camera.json"),
            "--calibration", str(self.settings.calibration_path),
            "--world-ee", str(input_dir / "T_world_ee.json"),
            "--depth-scale", str(metadata["depth_scale"]),
            "--capture-id", metadata["capture_id"],
            "--job-id", job_id,
            "--output-dir", str(output_dir),
            "--rod-radius-m", str(metadata["rod_radius_m"]),
            "--grasp-inset-m", str(metadata["grasp_inset_m"]),
            "--min-length-m", str(metadata["min_length_m"]),
            "--max-length-m", str(metadata["max_length_m"]),
        ]
        self._run_subprocess("stirring", job_id, command)
        result_path = output_dir / "result.json"
        if not result_path.is_file():
            raise PipelineJobError(
                {
                    "stage": "geometry_export",
                    "object": "glass_rod",
                    "region": None,
                    "code": "MISSING_RESULT_JSON",
                    "message": f"Stirring pipeline completed without {result_path}",
                }
            )
        result = json.loads(result_path.read_text(encoding="utf-8"))
        validate_stirring_result(output_dir, result, job_id, metadata)
        completed_at = utc_now()
        job = self.get("stirring", job_id)
        job_document = {
            **job,
            "state": "completed",
            "updated_at": completed_at,
            "completed_at": completed_at,
            "error": None,
            "result": {"result_json": "output/result.json"},
        }
        write_json(output_dir / "job.json", job_document)
        build_stirring_bundle(job_dir)
        self.update(
            "stirring",
            job_id,
            state="completed",
            result={"result_json": "output/result.json"},
            completed_at=completed_at,
            error=None,
        )


COMPLEX_REQUIRED_ARTIFACTS = (
    "result.json",
    "job.json",
    "pipeline.log",
    "models/wide_mouth_bottle_world.ply",
    "models/beaker_world.ply",
    "models/dropper_world.ply",
    "models/wide_mouth_bottle_canonical.ply",
    "models/beaker_canonical.ply",
    "models/dropper_canonical.ply",
    "models/wide_mouth_bottle_camera_mesh.ply",
    "models/beaker_camera_mesh.ply",
    "models/dropper_camera_mesh.ply",
    "models/wide_mouth_bottle_world_mesh.ply",
    "models/beaker_world_mesh.ply",
    "models/dropper_world_mesh.ply",
    "models/wide_mouth_bottle_world_mesh.glb",
    "models/beaker_world_mesh.glb",
    "models/dropper_world_mesh.glb",
    "models/three_object_scene_world.ply",
    "models/three_object_scene_world.glb",
    "00_segmentation/depth_clouds/depth_clouds.json",
    "00_segmentation/depth_clouds/wide_mouth_bottle_depth_camera.ply",
    "00_segmentation/depth_clouds/wide_mouth_bottle_depth_world.ply",
    "00_segmentation/depth_clouds/beaker_depth_camera.ply",
    "00_segmentation/depth_clouds/beaker_depth_world.ply",
    "00_segmentation/depth_clouds/dropper_depth_camera.ply",
    "00_segmentation/depth_clouds/dropper_depth_world.ply",
    "affordance_regions/wide_mouth_bottle/stopper_world.ply",
    "affordance_regions/wide_mouth_bottle/stopper_world.npz",
    "affordance_regions/wide_mouth_bottle/body_grasp_world.ply",
    "affordance_regions/wide_mouth_bottle/body_grasp_world.npz",
    "affordance_regions/beaker/mouth_world.ply",
    "affordance_regions/beaker/mouth_world.npz",
    "affordance_regions/dropper/bulb_world.ply",
    "affordance_regions/dropper/bulb_world.npz",
    "overlays/segmentation_overlay.png",
    "overlays/affordance_overlay.png",
)

STIRRING_REQUIRED_ARTIFACTS = (
    "result.json",
    "job.json",
    "pipeline.log",
    "00_segmentation/glass_rod/mask.png",
    "00_segmentation/glass_rod/mask_prob.png",
    "00_segmentation/glass_rod/overlay.png",
    "00_segmentation/glass_rod/detections.json",
    "glass_rod/geometry_overlay.png",
)


def _safe_output_artifact(output_dir: Path, relative: str) -> Path:
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(f"Unsafe artifact path: {relative}")
    path = (output_dir / relative_path).resolve()
    if output_dir.resolve() not in path.parents:
        raise ValueError(f"Artifact escapes output directory: {relative}")
    return path


def _finite_vector(value: Any, length: int, label: str) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{label} must be a list of length {length}")
    result = [float(item) for item in value]
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{label} contains NaN or Inf")
    return result


def validate_stirring_result(
    output_dir: Path,
    result: dict[str, Any],
    job_id: str,
    metadata: dict[str, Any],
) -> None:
    if result.get("schema_version") != "stirring-geometry-v1":
        raise ValueError("Unsupported stirring result schema")
    if result.get("job_id") != job_id or result.get("capture_id") != metadata["capture_id"]:
        raise ValueError("Stirring result job_id/capture_id does not match the queued job")
    if result.get("frame") != "world" or result.get("units") != "meters":
        raise ValueError("Stirring result must use world coordinates in meters")
    rod = result.get("glass_rod")
    if not isinstance(rod, dict):
        raise ValueError("Stirring result is missing glass_rod")
    endpoint_a = _finite_vector(rod.get("endpoint_a_world"), 3, "endpoint_a_world")
    endpoint_b = _finite_vector(rod.get("endpoint_b_world"), 3, "endpoint_b_world")
    _finite_vector(rod.get("center_world"), 3, "center_world")
    axis = _finite_vector(rod.get("axis_world_unoriented"), 3, "axis_world_unoriented")
    measured_length = math.dist(endpoint_a, endpoint_b)
    declared_length = float(rod.get("length_m", float("nan")))
    if not math.isfinite(declared_length) or abs(measured_length - declared_length) > 1e-5:
        raise ValueError("Glass-rod endpoints and length_m are inconsistent")
    if not metadata["min_length_m"] <= declared_length <= metadata["max_length_m"]:
        raise ValueError("Glass-rod length is outside the submitted safety range")
    axis_norm = math.sqrt(sum(value * value for value in axis))
    if abs(axis_norm - 1.0) > 1e-4:
        raise ValueError("axis_world_unoriented is not unit length")
    candidates = rod.get("grasp_candidates")
    if not isinstance(candidates, list) or [item.get("id") for item in candidates] != ["grasp_near_a", "grasp_near_b"]:
        raise ValueError("Stirring result must contain the two ordered grasp candidates")
    for index, candidate in enumerate(candidates):
        _finite_vector(candidate.get("grasp_point_world"), 3, f"grasp_candidates[{index}].grasp_point_world")
        _finite_vector(candidate.get("opposite_tip_world"), 3, f"grasp_candidates[{index}].opposite_tip_world")
        _finite_vector(
            candidate.get("rod_direction_grasp_to_tip_world"),
            3,
            f"grasp_candidates[{index}].rod_direction_grasp_to_tip_world",
        )
    quality = rod.get("quality")
    if not isinstance(quality, dict) or quality.get("valid") is not True:
        raise ValueError("Glass-rod geometry quality is not valid")
    for artifact_key in (
        "mask_artifact",
        "mask_probability_artifact",
        "segmentation_overlay_artifact",
        "geometry_overlay_artifact",
    ):
        relative = rod.get(artifact_key)
        if not isinstance(relative, str) or not _safe_output_artifact(output_dir, relative).is_file():
            raise ValueError(f"Missing stirring artifact {artifact_key}: {relative}")


def validate_complex_result(
    output_dir: Path,
    result: dict[str, Any],
    job_id: str,
    metadata: dict[str, Any],
) -> None:
    if result.get("job_id") != job_id or result.get("capture_id") != metadata["capture_id"]:
        raise ValueError("result.json job_id/capture_id does not match the queued job")
    if result.get("frame") != "world" or result.get("units") != "meters":
        raise ValueError("result.json must use world coordinates in meters")
    if result.get("requested_objects") != SUPPORTED_OBJECTS:
        raise ValueError("result.json requested_objects does not match the contract")
    objects = result.get("objects")
    if not isinstance(objects, dict) or list(objects) != SUPPORTED_OBJECTS:
        raise ValueError("result.json objects are missing or out of contract order")
    for object_name in SUPPORTED_OBJECTS:
        item = objects[object_name]
        transform = item.get("T_world_object")
        scale = item.get("scale")
        if not item.get("model_id") or not isinstance(transform, list) or not isinstance(scale, list):
            raise ValueError(f"Incomplete model metadata for {object_name}")
        artifact = item.get("model_points_world_artifact")
        if not isinstance(artifact, str) or not _safe_output_artifact(output_dir, artifact).is_file():
            raise ValueError(f"Missing model artifact for {object_name}: {artifact}")
        for artifact_key in (
            "model_canonical_artifact",
            "model_mesh_camera_artifact",
            "model_mesh_world_artifact",
            "model_mesh_world_glb_artifact",
        ):
            artifact = item.get(artifact_key)
            if not isinstance(artifact, str) or not _safe_output_artifact(output_dir, artifact).is_file():
                raise ValueError(f"Missing {artifact_key} for {object_name}: {artifact}")
        for artifact_key in ("observed_depth_camera_artifact", "observed_depth_world_artifact"):
            artifact = item.get(artifact_key)
            if not isinstance(artifact, str) or not _safe_output_artifact(output_dir, artifact).is_file():
                raise ValueError(f"Missing {artifact_key} for {object_name}: {artifact}")
        expected_regions = metadata["requested_affordance_regions"].get(object_name, [])
        actual_regions = item.get("affordance_regions", {})
        if list(actual_regions) != expected_regions:
            raise ValueError(f"Affordance regions for {object_name} do not match request")
        for region_name in expected_regions:
            points = actual_regions[region_name].get("points_world")
            if not isinstance(points, list) or not points:
                raise ValueError(f"Empty world affordance points for {object_name}/{region_name}")
            artifact = actual_regions[region_name].get("points_world_artifact")
            if not isinstance(artifact, str) or not _safe_output_artifact(output_dir, artifact).is_file():
                raise ValueError(f"Missing region artifact for {object_name}/{region_name}")
            npz_artifact = actual_regions[region_name].get("points_world_npz_artifact")
            if not isinstance(npz_artifact, str) or not _safe_output_artifact(output_dir, npz_artifact).is_file():
                raise ValueError(f"Missing region NPZ artifact for {object_name}/{region_name}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        while block := file_handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _best_alignment_artifacts(output_dir: Path) -> set[Path]:
    selected: set[Path] = set()
    for pose_path in (output_dir / "02_sam3d").glob("*/pose_result.json"):
        selected_for_object = False
        try:
            payload = json.loads(pose_path.read_text(encoding="utf-8"))
            value = payload.get("alignment_best_step_ply")
            if value:
                candidate = Path(value)
                if not candidate.is_absolute():
                    candidate = pose_path.parent / candidate
                candidate = candidate.resolve()
                candidate.relative_to(output_dir.resolve())
                if candidate.is_file():
                    selected.add(candidate)
                    selected_for_object = True
        except (OSError, ValueError, json.JSONDecodeError):
            pass
        if not selected_for_object:
            available_steps = sorted((pose_path.parent / "alignment_steps").glob("alignment_step_*.ply"))
            if available_steps:
                selected.add(available_steps[-1].resolve())
    return selected


def _select_auditable_result_files(output_dir: Path) -> list[tuple[Path, str]]:
    best_alignments = _best_alignment_artifacts(output_dir)
    selected: list[tuple[Path, str]] = []
    for path in output_dir.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(output_dir)
        if relative.parts[0] in {".config", ".matplotlib"}:
            continue
        if relative.as_posix() == "bundle_manifest.json":
            continue
        if "alignment_steps" in relative.parts and path.resolve() not in best_alignments:
            continue
        selected.append((path, relative.as_posix()))
    return selected


def build_complex_bundle(job_dir: Path, scope: str) -> Path:
    if scope not in {"results", "all"}:
        raise HTTPException(status_code=400, detail="scope must be 'results' or 'all'")
    output_dir = job_dir / "output"
    bundle_path = job_dir / f"{scope}_bundle.zip"
    legacy_bundle_available = False
    if bundle_path.is_file():
        try:
            with zipfile.ZipFile(bundle_path) as archive:
                if scope == "all" or "bundle_manifest.json" in archive.namelist():
                    return bundle_path
                legacy_bundle_available = True
        except zipfile.BadZipFile:
            pass
    selected: list[tuple[Path, str]] = []
    if scope == "results":
        for relative in COMPLEX_REQUIRED_ARTIFACTS:
            path = _safe_output_artifact(output_dir, relative)
            if not path.is_file():
                if legacy_bundle_available:
                    return bundle_path
                raise FileNotFoundError(f"Required result artifact is missing: {relative}")
        selected = _select_auditable_result_files(output_dir)
        manifest = {
            "scope": "results",
            "generated_at": utc_now(),
            "policy": {
                "included": "All useful pipeline outputs, including lightweight optimization overlays",
                "excluded": [
                    ".config/**",
                    ".matplotlib/**",
                    "02_sam3d/*/alignment_steps/* except the recorded best PLY (or latest available fallback)",
                ],
                "full_unfiltered_bundle": "Use scope=all",
            },
            "file_count_excluding_manifest": len(selected),
            "files": [
                {
                    "path": archive_name,
                    "size_bytes": path.stat().st_size,
                    "sha256": _sha256_file(path),
                }
                for path, archive_name in sorted(selected, key=lambda pair: pair[1])
            ],
        }
        manifest_path = output_dir / "bundle_manifest.json"
        write_json(manifest_path, manifest)
        selected.append((manifest_path, "bundle_manifest.json"))
    else:
        for path in output_dir.rglob("*"):
            if path.is_file():
                selected.append((path, path.relative_to(output_dir).as_posix()))
        for path in (job_dir / "inputs").rglob("*"):
            if path.is_file():
                selected.append((path, (Path("inputs") / path.relative_to(job_dir / "inputs")).as_posix()))
        status_path = job_dir / "status.json"
        if status_path.is_file():
            selected.append((status_path, "status.json"))
        worker_log = job_dir / "worker.log"
        if worker_log.is_file():
            selected.append((worker_log, "worker.log"))
    temporary = bundle_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path, archive_name in sorted(selected, key=lambda pair: pair[1]):
            archive.write(path, arcname=archive_name)
    temporary.replace(bundle_path)
    return bundle_path


def build_stirring_bundle(job_dir: Path) -> Path:
    output_dir = job_dir / "output"
    bundle_path = job_dir / "results_bundle.zip"
    for relative in STIRRING_REQUIRED_ARTIFACTS:
        path = _safe_output_artifact(output_dir, relative)
        if not path.is_file():
            raise FileNotFoundError(f"Required stirring artifact is missing: {relative}")
    selected: list[tuple[Path, str]] = []
    for path in output_dir.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(output_dir)
        if relative.parts[0] in {".config", ".matplotlib"}:
            continue
        selected.append((path, relative.as_posix()))
    temporary = bundle_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path, archive_name in sorted(selected, key=lambda pair: pair[1]):
            archive.write(path, arcname=archive_name)
    temporary.replace(bundle_path)
    return bundle_path


def _decode_request_json(value: str, label: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"{label} must be valid JSON: {exc}") from exc


def _validate_common_form(depth_scale: float, gpu: int | None) -> None:
    if not (0.0 < depth_scale <= 1.0):
        raise HTTPException(status_code=400, detail="depth_scale must be in (0, 1]")
    if gpu is not None and not (0 <= gpu <= 63):
        raise HTTPException(status_code=400, detail="gpu must be a non-negative physical GPU index")


def _normalize_manual_affordance_points(
    payload: Any, width: int, height: int
) -> dict[str, dict[str, list[float]]]:
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Manual affordance payload must be a JSON object")
    normalized: dict[str, dict[str, list[float]]] = {}
    for object_name, region_name in MANUAL_AFFORDANCE_POINT_PATHS:
        object_points = payload.get(object_name)
        point = object_points.get(region_name) if isinstance(object_points, dict) else None
        if not isinstance(point, list) or len(point) != 2:
            raise HTTPException(
                status_code=400,
                detail=f"{object_name}.{region_name} must be [u, v]",
            )
        try:
            u, v = float(point[0]), float(point[1])
        except (TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"{object_name}.{region_name} must contain numeric coordinates",
            ) from exc
        if not math.isfinite(u) or not math.isfinite(v):
            raise HTTPException(status_code=400, detail=f"{object_name}.{region_name} contains NaN or Inf")
        if not (0.0 <= u < width and 0.0 <= v < height):
            raise HTTPException(
                status_code=400,
                detail=f"{object_name}.{region_name}={[u, v]} is outside the {width}x{height} image",
            )
        normalized.setdefault(object_name, {})[region_name] = [u, v]
    return normalized


def _manual_resume_prerequisites(job_dir: Path) -> list[str]:
    missing: list[str] = []
    for relative in (
        "inputs/rgb.png",
        "inputs/depth.png",
        "inputs/camera.json",
        "inputs/T_world_ee.json",
    ):
        if not (job_dir / relative).is_file():
            missing.append(relative)
    for object_name in ("wide_mouth_bottle", "beaker", "dropper"):
        relative = f"output/00_segmentation/{object_name}/mask.png"
        path = job_dir / relative
        if not path.is_file():
            missing.append(relative)
            continue
        try:
            if PILImage.open(path).convert("L").getbbox() is None:
                missing.append(f"{relative} (empty)")
        except OSError:
            missing.append(f"{relative} (unreadable)")
    validation = job_dir / "output/00_segmentation/instance_validation.json"
    if validation.is_file():
        try:
            if json.loads(validation.read_text(encoding="utf-8")).get("valid") is not True:
                missing.append("distinct object instances (manual affordance points cannot repair duplicate instances)")
        except (OSError, ValueError):
            missing.append("readable object instance validation")
    return missing


def _manual_affordance_ui_html(job_id: str) -> str:
    template = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Manual Affordance Points</title>
  <style>
    body { font-family: sans-serif; margin: 20px; background: #17191d; color: #eee; }
    main { max-width: 980px; margin: auto; }
    canvas { max-width: 100%; height: auto; border: 1px solid #555; cursor: crosshair; }
    button, select { margin: 5px 4px 5px 0; padding: 8px 12px; }
    #steps li.active { color: #ffe066; font-weight: bold; }
    #steps li.done { color: #8ce99a; }
    #status { white-space: pre-wrap; padding: 10px; background: #24272d; }
  </style>
</head>
<body><main>
  <h2>人工指定四个 Affordance 点</h2>
  <p>依次点击：广口瓶塞、广口瓶身抓取点、烧杯口、滴管胶头。坐标使用原始图像像素。</p>
  <label>底图：</label>
  <select id="view">
    <option value="rgb">原始 RGB</option>
    <option value="wide_mouth_bottle">广口瓶分割</option>
    <option value="beaker">烧杯分割</option>
    <option value="dropper">滴管分割</option>
  </select>
  <button id="undo">撤销</button><button id="reset">重置</button>
  <ol id="steps"></ol>
  <canvas id="canvas"></canvas><br>
  <button id="submit" disabled>提交并继续三维计算</button>
  <div id="status">正在载入…</div>
<script>
const jobId = "__JOB_ID__";
const base = `/v1/complex-demo/jobs/${jobId}/manual-affordances`;
const specs = [
  ["wide_mouth_bottle", "stopper", "广口瓶塞", "#ff6b6b"],
  ["wide_mouth_bottle", "body_grasp", "广口瓶身抓取点", "#ffa94d"],
  ["beaker", "mouth", "烧杯口", "#74c0fc"],
  ["dropper", "bulb", "滴管胶头", "#da77f2"]
];
const fragment = new URLSearchParams(location.hash.slice(1));
let token = fragment.get("token") || prompt("请输入 LAG_API_TOKEN");
let points = [];
let background = new Image();
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const statusBox = document.getElementById("status");
const headers = () => ({Authorization: `Bearer ${token}`});

function renderSteps() {
  const list = document.getElementById("steps");
  list.innerHTML = "";
  specs.forEach((spec, index) => {
    const li = document.createElement("li");
    li.textContent = points[index] ? `${spec[2]}: (${points[index][0].toFixed(1)}, ${points[index][1].toFixed(1)})` : spec[2];
    li.className = points[index] ? "done" : (index === points.length ? "active" : "");
    list.appendChild(li);
  });
  document.getElementById("submit").disabled = points.length !== specs.length;
}

function draw() {
  if (!background.naturalWidth) return;
  ctx.drawImage(background, 0, 0, canvas.width, canvas.height);
  points.forEach((point, index) => {
    ctx.beginPath(); ctx.arc(point[0], point[1], 8, 0, Math.PI * 2);
    ctx.fillStyle = specs[index][3]; ctx.fill();
    ctx.lineWidth = 2; ctx.strokeStyle = "white"; ctx.stroke();
    ctx.font = "16px sans-serif"; ctx.fillStyle = "white";
    ctx.fillText(`${index + 1}. ${specs[index][2]}`, point[0] + 10, Math.max(18, point[1] - 10));
  });
}

async function loadView() {
  const kind = document.getElementById("view").value;
  const response = await fetch(`${base}/image/${kind}`, {headers: headers()});
  if (!response.ok) throw new Error(await response.text());
  const blob = await response.blob();
  background = new Image();
  background.onload = () => { canvas.width = background.naturalWidth; canvas.height = background.naturalHeight; draw(); };
  background.src = URL.createObjectURL(blob);
}

canvas.addEventListener("click", event => {
  if (points.length >= specs.length) return;
  const rect = canvas.getBoundingClientRect();
  points.push([(event.clientX - rect.left) * canvas.width / rect.width, (event.clientY - rect.top) * canvas.height / rect.height]);
  renderSteps(); draw();
});
document.getElementById("view").addEventListener("change", () => loadView().catch(error => statusBox.textContent = error));
document.getElementById("undo").onclick = () => { points.pop(); renderSteps(); draw(); };
document.getElementById("reset").onclick = () => { points = []; renderSteps(); draw(); };
document.getElementById("submit").onclick = async () => {
  const payload = {};
  specs.forEach((spec, index) => { payload[spec[0]] ||= {}; payload[spec[0]][spec[1]] = points[index]; });
  statusBox.textContent = "正在提交…";
  const response = await fetch(base, {method: "POST", headers: {...headers(), "Content-Type": "application/json"}, body: JSON.stringify(payload)});
  const body = await response.json();
  if (!response.ok) { statusBox.textContent = JSON.stringify(body, null, 2); return; }
  statusBox.textContent = `已重新入队：${body.job_id}\n状态：${body.state}`;
  document.getElementById("submit").disabled = true;
};

(async () => {
  try {
    const response = await fetch(base, {headers: headers()});
    const info = await response.json();
    if (!response.ok) throw new Error(JSON.stringify(info));
    statusBox.textContent = `任务状态：${info.state}\n图像尺寸：${info.image.width}x${info.image.height}`;
    renderSteps(); await loadView();
  } catch (error) { statusBox.textContent = String(error); }
})();
</script></main></body></html>"""
    return template.replace("__JOB_ID__", job_id)


def _validate_stirring_form(
    capture_id: str,
    rod_radius_m: float,
    grasp_inset_m: float,
    min_length_m: float,
    max_length_m: float,
) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", capture_id):
        raise HTTPException(status_code=400, detail="capture_id contains unsupported characters")
    values = {
        "rod_radius_m": rod_radius_m,
        "grasp_inset_m": grasp_inset_m,
        "min_length_m": min_length_m,
        "max_length_m": max_length_m,
    }
    for label, value in values.items():
        if not math.isfinite(value) or value <= 0.0:
            raise HTTPException(status_code=400, detail=f"{label} must be finite and positive")
    if min_length_m >= max_length_m:
        raise HTTPException(status_code=400, detail="min_length_m must be less than max_length_m")


async def _save_four_uploads(
    settings: ApiSettings,
    manager: UnifiedJobManager,
    workflow: Workflow,
    job_id: str,
    rgb: UploadFile,
    depth: UploadFile,
    camera: UploadFile,
    world_ee: UploadFile,
) -> dict[str, int]:
    input_dir = manager.job_dir(workflow, job_id) / "inputs"
    return {
        "rgb": await save_upload(rgb, input_dir / "rgb.png", settings.max_image_bytes),
        "depth": await save_upload(depth, input_dir / "depth.png", settings.max_image_bytes),
        "camera": await save_upload(camera, input_dir / "camera.json", settings.max_json_bytes),
        "world_ee": await save_upload(world_ee, input_dir / "T_world_ee.json", settings.max_json_bytes),
    }


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    settings = settings or ApiSettings.from_env()
    app = FastAPI(title="Language Affordance Unified Lab Demo API", version="2.1")
    manager_holder: dict[str, UnifiedJobManager] = {}

    async def authorize(authorization: str | None = Header(default=None)) -> None:
        expected = f"Bearer {settings.api_token}"
        if not settings.api_token or authorization is None or not hmac.compare_digest(authorization, expected):
            raise HTTPException(status_code=401, detail="Invalid or missing bearer token")

    async def manager() -> UnifiedJobManager:
        return manager_holder["manager"]

    @app.on_event("startup")
    async def startup() -> None:
        settings.validate()
        manager_holder["manager"] = UnifiedJobManager(settings)

    @app.get("/health")
    async def health(_: None = Depends(authorize)) -> dict[str, Any]:
        return {
            "ok": True,
            "time": utc_now(),
            "calibration_path": str(settings.calibration_path),
            "titration_run_root": str(settings.titration_run_root),
            "complex_demo_run_root": str(settings.complex_run_root),
            "stirring_run_root": str(settings.stirring_run_root),
            "worker_count": 1,
            "queue": "shared_by_titration_complex_demo_and_stirring",
        }

    @app.post("/v1/titration/jobs", status_code=202)
    async def submit_titration_job(
        rgb: UploadFile = File(...),
        depth: UploadFile = File(...),
        camera: UploadFile = File(...),
        world_ee: UploadFile = File(...),
        depth_scale: float = Form(0.001),
        gpu: int | None = Form(None),
        capture_id: str | None = Form(None),
        _: None = Depends(authorize),
        jobs: UnifiedJobManager = Depends(manager),
    ) -> dict[str, Any]:
        _validate_common_form(depth_scale, gpu)
        job = jobs.create_job("titration", {"depth_scale": depth_scale, "gpu": gpu, "capture_id": capture_id})
        job_id = job["job_id"]
        try:
            sizes = await _save_four_uploads(settings, jobs, "titration", job_id, rgb, depth, camera, world_ee)
        except Exception:
            jobs.remove_failed_upload("titration", job_id)
            raise
        jobs.update("titration", job_id, upload_sizes=sizes)
        return jobs.enqueue("titration", job_id)

    @app.get("/v1/titration/jobs/{job_id}")
    async def get_titration_job(
        job_id: str, _: None = Depends(authorize), jobs: UnifiedJobManager = Depends(manager)
    ) -> dict[str, Any]:
        try:
            return jobs.get("titration", job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc

    @app.get("/v1/titration/jobs/{job_id}/result")
    async def get_titration_result(
        job_id: str, _: None = Depends(authorize), jobs: UnifiedJobManager = Depends(manager)
    ) -> dict[str, Any]:
        try:
            job = jobs.get("titration", job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        if job["state"] != "completed":
            raise HTTPException(status_code=409, detail=f"Job state is {job['state']}")
        return {"job_id": job_id, **job["result"]}

    @app.get("/v1/titration/jobs/{job_id}/bundle")
    async def download_titration_bundle(
        job_id: str,
        scope: str = "results",
        _: None = Depends(authorize),
        jobs: UnifiedJobManager = Depends(manager),
    ) -> FileResponse:
        try:
            job = jobs.get("titration", job_id)
            job_dir = jobs.job_dir("titration", job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        if job["state"] != "completed":
            raise HTTPException(status_code=409, detail=f"Job state is {job['state']}")
        bundle = build_titration_bundle(job_dir, scope)
        return FileResponse(bundle, media_type="application/zip", filename=f"titration_{job_id}_{scope}.zip")

    @app.post("/v1/complex-demo/jobs", status_code=202)
    async def submit_complex_job(
        rgb: UploadFile = File(...),
        depth: UploadFile = File(...),
        camera: UploadFile = File(...),
        world_ee: UploadFile = File(...),
        depth_scale: float = Form(0.001),
        capture_id: str = Form(...),
        requested_objects: str = Form('["wide_mouth_bottle","beaker","dropper"]'),
        requested_affordance_regions: str = Form(
            '{"wide_mouth_bottle":["stopper","body_grasp"],"beaker":["mouth"],"dropper":["bulb"]}'
        ),
        gpu: int | None = Form(None),
        _: None = Depends(authorize),
        jobs: UnifiedJobManager = Depends(manager),
    ) -> dict[str, Any]:
        _validate_common_form(depth_scale, gpu)
        objects = _decode_request_json(requested_objects, "requested_objects")
        regions = _decode_request_json(requested_affordance_regions, "requested_affordance_regions")
        try:
            validate_request_shape(objects, regions)
        except ContractError as exc:
            raise HTTPException(status_code=400, detail=exc.payload) from exc
        metadata = {
            "capture_id": capture_id,
            "depth_scale": depth_scale,
            "requested_objects": objects,
            "requested_affordance_regions": regions,
            "gpu": gpu,
        }
        job = jobs.create_job("complex_demo", metadata)
        job_id = job["job_id"]
        try:
            sizes = await _save_four_uploads(settings, jobs, "complex_demo", job_id, rgb, depth, camera, world_ee)
            input_dir = jobs.job_dir("complex_demo", job_id) / "inputs"
            validate_inputs(
                SimpleNamespace(
                    rgb=str(input_dir / "rgb.png"),
                    depth=str(input_dir / "depth.png"),
                    intrinsics=str(input_dir / "camera.json"),
                    world_ee=str(input_dir / "T_world_ee.json"),
                    depth_scale=depth_scale,
                    capture_id=capture_id,
                    requested_objects_json=requested_objects,
                    requested_affordance_regions_json=requested_affordance_regions,
                    output=None,
                )
            )
        except ContractError as exc:
            jobs.remove_failed_upload("complex_demo", job_id)
            raise HTTPException(status_code=400, detail=exc.payload) from exc
        except Exception:
            jobs.remove_failed_upload("complex_demo", job_id)
            raise
        jobs.update("complex_demo", job_id, upload_sizes=sizes)
        queued = jobs.enqueue("complex_demo", job_id)
        return {"job_id": queued["job_id"], "state": queued["state"]}

    @app.get("/v1/complex-demo/jobs/{job_id}")
    async def get_complex_job(
        job_id: str, _: None = Depends(authorize), jobs: UnifiedJobManager = Depends(manager)
    ) -> dict[str, Any]:
        try:
            return jobs.get("complex_demo", job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc

    @app.get("/v1/complex-demo/jobs/{job_id}/manual-affordances/ui", response_class=HTMLResponse)
    async def manual_affordance_ui(
        job_id: str, jobs: UnifiedJobManager = Depends(manager)
    ) -> HTMLResponse:
        try:
            normalized_job_id = str(uuid.UUID(job_id))
            jobs.get("complex_demo", normalized_job_id)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        return HTMLResponse(_manual_affordance_ui_html(normalized_job_id))

    @app.get("/v1/complex-demo/jobs/{job_id}/manual-affordances")
    async def get_manual_affordance_context(
        job_id: str, _: None = Depends(authorize), jobs: UnifiedJobManager = Depends(manager)
    ) -> dict[str, Any]:
        try:
            job = jobs.get("complex_demo", job_id)
            job_dir = jobs.job_dir("complex_demo", job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        rgb_path = job_dir / "inputs" / "rgb.png"
        if not rgb_path.is_file():
            raise HTTPException(status_code=409, detail="Job is missing inputs/rgb.png")
        with PILImage.open(rgb_path) as image:
            width, height = image.size
        missing = _manual_resume_prerequisites(job_dir)
        return {
            "job_id": job_id,
            "state": job.get("state"),
            "can_resume": job.get("state") in {"failed", "interrupted"} and not missing,
            "blocking_prerequisites": missing,
            "image": {"width": width, "height": height},
            "required_points": [
                {"object": object_name, "region": region_name}
                for object_name, region_name in MANUAL_AFFORDANCE_POINT_PATHS
            ],
            "current_points": job.get("metadata", {}).get("manual_affordance_points"),
            "images": {
                kind: f"/v1/complex-demo/jobs/{job_id}/manual-affordances/image/{kind}"
                for kind in ("rgb", "wide_mouth_bottle", "beaker", "dropper")
            },
            "ui": f"/v1/complex-demo/jobs/{job_id}/manual-affordances/ui",
        }

    @app.get("/v1/complex-demo/jobs/{job_id}/manual-affordances/image/{kind}")
    async def get_manual_affordance_image(
        job_id: str,
        kind: str,
        _: None = Depends(authorize),
        jobs: UnifiedJobManager = Depends(manager),
    ) -> FileResponse:
        try:
            jobs.get("complex_demo", job_id)
            job_dir = jobs.job_dir("complex_demo", job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        paths = {
            "rgb": job_dir / "inputs" / "rgb.png",
            "wide_mouth_bottle": job_dir / "output" / "00_segmentation" / "wide_mouth_bottle" / "overlay.png",
            "beaker": job_dir / "output" / "00_segmentation" / "beaker" / "overlay.png",
            "dropper": job_dir / "output" / "00_segmentation" / "dropper" / "overlay.png",
        }
        path = paths.get(kind)
        if path is None:
            raise HTTPException(status_code=400, detail="kind must be rgb, wide_mouth_bottle, beaker, or dropper")
        if not path.is_file():
            raise HTTPException(status_code=404, detail=f"Image is not available: {kind}")
        return FileResponse(path, media_type="image/png", filename=f"{job_id}_{kind}.png")

    @app.post("/v1/complex-demo/jobs/{job_id}/manual-affordances", status_code=202)
    async def submit_manual_affordances(
        job_id: str,
        payload: dict[str, Any],
        _: None = Depends(authorize),
        jobs: UnifiedJobManager = Depends(manager),
    ) -> dict[str, Any]:
        try:
            job = jobs.get("complex_demo", job_id)
            job_dir = jobs.job_dir("complex_demo", job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        if job.get("state") not in {"failed", "interrupted"}:
            raise HTTPException(
                status_code=409,
                detail=f"Job state is {job.get('state')}; only failed/interrupted jobs can resume",
            )
        missing = _manual_resume_prerequisites(job_dir)
        if missing:
            raise HTTPException(
                status_code=409,
                detail={"message": "Job cannot resume after affordance override", "missing": missing},
            )
        with PILImage.open(job_dir / "inputs" / "rgb.png") as image:
            width, height = image.size
        points = _normalize_manual_affordance_points(payload, width, height)
        write_json(job_dir / "inputs" / "manual_affordance_points.json", points)
        try:
            queued = jobs.resume_complex_with_manual_affordances(job_id, points)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {
            "job_id": queued["job_id"],
            "state": queued["state"],
            "affordance_source": "manual",
            "manual_affordance_points": points,
        }

    @app.get("/v1/complex-demo/jobs/{job_id}/result")
    async def get_complex_result(
        job_id: str, _: None = Depends(authorize), jobs: UnifiedJobManager = Depends(manager)
    ) -> dict[str, Any]:
        try:
            job = jobs.get("complex_demo", job_id)
            result_path = jobs.job_dir("complex_demo", job_id) / "output" / "result.json"
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        if job["state"] != "completed":
            raise HTTPException(status_code=409, detail=f"Job state is {job['state']}")
        if not result_path.is_file():
            raise HTTPException(status_code=500, detail="Completed job is missing result.json")
        return json.loads(result_path.read_text(encoding="utf-8"))

    @app.get("/v1/complex-demo/jobs/{job_id}/bundle")
    async def download_complex_bundle(
        job_id: str,
        scope: str = "results",
        _: None = Depends(authorize),
        jobs: UnifiedJobManager = Depends(manager),
    ) -> FileResponse:
        try:
            job = jobs.get("complex_demo", job_id)
            job_dir = jobs.job_dir("complex_demo", job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        if job["state"] != "completed":
            raise HTTPException(status_code=409, detail=f"Job state is {job['state']}")
        bundle = build_complex_bundle(job_dir, scope)
        return FileResponse(bundle, media_type="application/zip", filename=f"complex_demo_{job_id}_{scope}.zip")

    @app.post("/v1/stirring/jobs", status_code=202)
    async def submit_stirring_job(
        rgb: UploadFile = File(...),
        depth: UploadFile = File(...),
        camera: UploadFile = File(...),
        world_ee: UploadFile = File(...),
        depth_scale: float = Form(0.001),
        capture_id: str = Form(...),
        rod_radius_m: float = Form(0.0025),
        grasp_inset_m: float = Form(0.025),
        min_length_m: float = Form(0.08),
        max_length_m: float = Form(0.40),
        _: None = Depends(authorize),
        jobs: UnifiedJobManager = Depends(manager),
    ) -> dict[str, Any]:
        _validate_common_form(depth_scale, None)
        _validate_stirring_form(capture_id, rod_radius_m, grasp_inset_m, min_length_m, max_length_m)
        metadata = {
            "capture_id": capture_id,
            "depth_scale": depth_scale,
            "rod_radius_m": rod_radius_m,
            "grasp_inset_m": grasp_inset_m,
            "min_length_m": min_length_m,
            "max_length_m": max_length_m,
            "compute": "cpu_mask_pca_table_plane",
        }
        job = jobs.create_job("stirring", metadata)
        job_id = job["job_id"]
        try:
            sizes = await _save_four_uploads(settings, jobs, "stirring", job_id, rgb, depth, camera, world_ee)
        except Exception:
            jobs.remove_failed_upload("stirring", job_id)
            raise
        jobs.update("stirring", job_id, upload_sizes=sizes)
        queued = jobs.enqueue("stirring", job_id)
        return {"job_id": queued["job_id"], "state": queued["state"]}

    @app.get("/v1/stirring/jobs/{job_id}")
    async def get_stirring_job(
        job_id: str, _: None = Depends(authorize), jobs: UnifiedJobManager = Depends(manager)
    ) -> dict[str, Any]:
        try:
            return jobs.get("stirring", job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc

    @app.get("/v1/stirring/jobs/{job_id}/result")
    async def get_stirring_result(
        job_id: str, _: None = Depends(authorize), jobs: UnifiedJobManager = Depends(manager)
    ) -> dict[str, Any]:
        try:
            job = jobs.get("stirring", job_id)
            result_path = jobs.job_dir("stirring", job_id) / "output" / "result.json"
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        if job["state"] != "completed":
            raise HTTPException(status_code=409, detail=f"Job state is {job['state']}")
        if not result_path.is_file():
            raise HTTPException(status_code=500, detail="Completed stirring job is missing result.json")
        return json.loads(result_path.read_text(encoding="utf-8"))

    @app.get("/v1/stirring/jobs/{job_id}/bundle")
    async def download_stirring_bundle(
        job_id: str,
        _: None = Depends(authorize),
        jobs: UnifiedJobManager = Depends(manager),
    ) -> FileResponse:
        try:
            job = jobs.get("stirring", job_id)
            job_dir = jobs.job_dir("stirring", job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        if job["state"] != "completed":
            raise HTTPException(status_code=409, detail=f"Job state is {job['state']}")
        bundle = build_stirring_bundle(job_dir)
        return FileResponse(bundle, media_type="application/zip", filename=f"stirring_{job_id}_results.zip")

    return app


app = create_app()
