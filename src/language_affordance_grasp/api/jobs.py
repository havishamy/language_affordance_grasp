from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Any, Literal


from .settings import ApiSettings
from .contracts import validate_complex_result
from .bundles import build_complex_bundle
from language_affordance_grasp.utils import write_json, utc_now, tail_text
from language_affordance_grasp.validation import ContractError
from language_affordance_grasp.table_reference import load_reference, parse_reference

Workflow = Literal["complex_demo"]


class PipelineJobError(RuntimeError):
    def __init__(self, error: dict[str, Any]) -> None:
        super().__init__(str(error.get("message", "Pipeline job failed")))
        self.error = error


class JobManager:
    """One worker queue for explicitly requested three/four-object jobs."""

    def __init__(self, settings: ApiSettings):
        self.settings = settings
        self._roots = {"complex_demo": settings.complex_run_root}
        for root in self._roots.values():
            root.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[Workflow, dict[str, dict[str, Any]]] = {"complex_demo": {}}
        self._lock = threading.RLock()
        self._queue: queue.Queue[tuple[Workflow, str]] = queue.Queue()
        self._load_existing_jobs()
        self._worker = threading.Thread(
            target=self._worker_loop, name="qwen-sam3d-worker", daemon=True
        )
        self._worker.start()

    def close(self):
        self._queue.put(None)
        self._worker.join(timeout=5)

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
                        error=(
                            {
                                "stage": "queue",
                                "object": None,
                                "region": None,
                                "code": "SERVER_RESTARTED",
                                "message": "API server restarted while this job was pending or running; resubmit the capture.",
                            }
                            if workflow == "complex_demo"
                            else "API server restarted while this job was pending or running; resubmit the capture."
                        ),
                    )
                    write_json(status_path, payload)
                self._jobs[workflow][job_id] = payload

    def create_job(
        self, workflow: Workflow, metadata: dict[str, Any]
    ) -> dict[str, Any]:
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
                raise ValueError(
                    f"Job state is {current.get('state')}; only failed/interrupted jobs can resume"
                )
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
            for scope in ("results", "all"):
                (self.job_dir("complex_demo", job_id) / f"{scope}_bundle.zip").unlink(
                    missing_ok=True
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
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            workflow, job_id = item
            try:
                self._run_complex_demo(job_id)
            except PipelineJobError as exc:
                self.update(
                    workflow,
                    job_id,
                    state="failed",
                    error=exc.error,
                    failed_at=utc_now(),
                )
            except Exception as exc:
                if workflow == "complex_demo":
                    error: Any = {
                        "stage": "api_worker",
                        "object": None,
                        "region": None,
                        "code": "UNEXPECTED_WORKER_ERROR",
                        "message": f"{type(exc).__name__}: {exc}",
                    }
                else:
                    error = f"{type(exc).__name__}: {exc}"
                self.update(
                    workflow, job_id, state="failed", error=error, failed_at=utc_now()
                )
            finally:
                self._queue.task_done()

    def _run_subprocess(
        self, workflow: Workflow, job_id: str, command: list[str]
    ) -> None:
        job_dir = self.job_dir(workflow, job_id)
        self.update(
            workflow, job_id, state="running", command=command, started_at=utc_now()
        )
        worker_log = job_dir / "worker.log"
        with worker_log.open("wb") as log_handle:
            process = subprocess.run(
                command, stdout=log_handle, stderr=subprocess.STDOUT, check=False
            )
        if process.returncode == 0:
            return
        if workflow == "complex_demo":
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
        raise RuntimeError(
            f"pipeline exited with code {process.returncode}\n{tail_text(worker_log, 80)}"
        )

    def _run_complex_demo(self, job_id: str) -> None:
        job = self.get("complex_demo", job_id)
        job_dir = self.job_dir("complex_demo", job_id)
        input_dir = job_dir / "inputs"
        output_dir = job_dir / "output"
        metadata = job["metadata"]
        command = [
            str(self.settings.complex_pipeline_script),
            "--rgb",
            str(input_dir / "rgb.png"),
            "--depth",
            str(input_dir / "depth.png"),
            "--intrinsics",
            str(input_dir / "camera.json"),
            "--calibration",
            str(self.settings.calibration_path),
            "--world-ee",
            str(input_dir / "T_world_ee.json"),
            "--depth-scale",
            str(metadata["depth_scale"]),
            "--capture-id",
            metadata["capture_id"],
            "--job-id",
            job_id,
            "--requested-objects-json",
            json.dumps(metadata["requested_objects"], separators=(",", ":")),
            "--requested-affordance-regions-json",
            json.dumps(metadata["requested_affordance_regions"], separators=(",", ":")),
            "--output-dir",
            str(output_dir),
            "--minimum-dropper-size-ratio",
            str(metadata.get("minimum_dropper_size_ratio", 1.10)),
        ]
        if "table_plane_reference" in metadata:
            reference_path = input_dir / "table_plane_reference.json"
            try:
                reference = load_reference(reference_path)
                if reference != parse_reference(metadata["table_plane_reference"]):
                    raise ValueError("Saved reference differs from queued request")
            except (ValueError, OSError) as exc:
                error = dict(
                    stage="input_validation",
                    object=None,
                    region=None,
                    code="INVALID_TABLE_PLANE_REFERENCE",
                    message=str(exc),
                )
                write_json(output_dir / "failure.json", error)
                raise PipelineJobError(error) from exc
            command.extend(["--table-plane-reference", str(reference_path)])
        manual_points = metadata.get("manual_affordance_points")
        if manual_points is not None:
            command.extend(
                [
                    "--manual-affordance-points-json",
                    json.dumps(manual_points, separators=(",", ":")),
                ]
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
        try:
            validate_complex_result(output_dir, result, job_id, metadata)
        except (ValueError, KeyError, OSError, TypeError, ContractError) as exc:
            error = (
                exc.payload
                if isinstance(exc, ContractError)
                else {
                    "stage": "result_validation",
                    "object": None,
                    "region": None,
                    "code": "RESULT_CONTRACT_INVALID",
                    "message": str(exc),
                }
            )
            write_json(output_dir / "failure.json", error)
            raise PipelineJobError(error) from exc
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
