#!/usr/bin/env python3
"""Replay a saved capture through the real upload, inference and download flow."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import time
import zipfile

import numpy as np
from fastapi.testclient import TestClient

from language_affordance_grasp.api.app import create_app
from language_affordance_grasp.api.settings import ApiSettings
from language_affordance_grasp.api.contracts import validate_complex_result
from language_affordance_grasp.config import PROJECT_ROOT
from language_affordance_grasp.pipeline.runner import check_gpu
from language_affordance_grasp.utils import write_json
from language_affordance_grasp.table_reference import load_reference, parse_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--gpu", default="6")
    parser.add_argument("--table-plane-reference", type=Path)
    parser.add_argument("--download-all", action="store_true")
    args = parser.parse_args()
    args.source = args.source.resolve()
    args.destination = args.destination.resolve()
    args.destination.mkdir(parents=True, exist_ok=False)
    source = json.loads((args.source / "status.json").read_text())
    metadata = dict(source["metadata"])
    reference = (
        load_reference(args.table_plane_reference)
        if args.table_plane_reference
        else parse_reference(metadata.get("table_plane_reference"))
    )
    if reference is not None:
        metadata["table_plane_reference"] = reference
    assert not metadata.get("manual_affordance_points"), (
        "Verification must use model-predicted regions"
    )
    # Explicitly prevent a cached mesh or legacy parameter override from masking a failure.
    os.environ.pop("LAG_SAM3D_CACHED_MESH_DIR", None)
    os.environ["LAG_FORCE_GPU"] = args.gpu
    os.environ["LAG_POSE_REFINEMENT_PROFILE"] = "selected"
    free = check_gpu(args.gpu, 22000)
    settings = ApiSettings(
        args.destination / "jobs",
        PROJECT_ROOT / "scripts/run_demo.sh",
        args.calibration.resolve(),
        "isolated-verification-only",
    )
    record = dict(
        source_job=args.source.name,
        source_capture_id=metadata["capture_id"],
        gpu=args.gpu,
        free_memory_before_mb=free,
        project_root=str(PROJECT_ROOT),
        mode="real_qwen_sam2_sam3d_api",
        cached_mesh=False,
        manual_affordance=False,
    )
    record["code_sha256"] = {
        str(p.relative_to(PROJECT_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (PROJECT_ROOT / "src").rglob("*.py")
    }
    write_json(args.destination / "verification.json", record)
    start = time.perf_counter()
    try:
        with TestClient(create_app(settings)) as client, ExitStack() as stack:
            headers = {"Authorization": "Bearer isolated-verification-only"}
            files = {
                key: (
                    name,
                    stack.enter_context((args.source / "inputs" / name).open("rb")),
                )
                for key, name in [
                    ("rgb", "rgb.png"),
                    ("depth", "depth.png"),
                    ("camera", "camera.json"),
                    ("world_ee", "T_world_ee.json"),
                ]
            }
            response = client.post(
                "/v1/complex-demo/jobs",
                headers=headers,
                files=files,
                data=dict(
                    capture_id=metadata["capture_id"],
                    depth_scale=str(metadata["depth_scale"]),
                    gpu=args.gpu,
                    requested_objects=json.dumps(metadata["requested_objects"]),
                    requested_affordance_regions=json.dumps(
                        metadata["requested_affordance_regions"]
                    ),
                    minimum_dropper_size_ratio=str(
                        metadata.get("minimum_dropper_size_ratio", 1.10)
                    ),
                    **(
                        {"table_plane_reference": json.dumps(reference)}
                        if reference is not None
                        else {}
                    ),
                ),
            )
            assert response.status_code == 202, response.text
            job_id = response.json()["job_id"]
            job_dir = settings.complex_run_root / job_id
            record.update(job_id=job_id, job_dir=str(job_dir), upload_status=202)
            write_json(args.destination / "verification.json", record)
            print(
                f"Submitted real inference job {job_id} on GPU {args.gpu}", flush=True
            )
            last_stage = ""
            deadline = time.monotonic() + 1200
            while time.monotonic() < deadline:
                response = client.get(
                    f"/v1/complex-demo/jobs/{job_id}", headers=headers
                )
                response.raise_for_status()
                job = response.json()
                log = job_dir / "output/pipeline.log"
                if log.is_file():
                    stage = next(
                        (
                            line
                            for line in reversed(
                                log.read_text(errors="replace").splitlines()
                            )
                            if line.startswith("[STAGE]")
                        ),
                        "",
                    )
                    if stage and stage != last_stage:
                        print(stage, flush=True)
                        last_stage = stage
                if job["state"] in {"completed", "failed", "interrupted"}:
                    break
                time.sleep(0.5)
            else:
                raise TimeoutError("Full experiment exceeded 1200 seconds")
            assert job["state"] == "completed", job.get("error")
            response = client.get(
                f"/v1/complex-demo/jobs/{job_id}/result", headers=headers
            )
            assert response.status_code == 200, response.text
            result = response.json()
            write_json(args.destination / "result.json", result)
            validate_complex_result(job_dir / "output", result, job_id, metadata)
            objects = {}
            for name, item in result["objects"].items():
                matrix = np.asarray(item["T_world_object"])
                assert matrix.shape == (4, 4) and np.isfinite(matrix).all()
                assert np.all(np.asarray(item["scale"]) > 0)
                assert np.allclose(matrix[3], [0, 0, 0, 1])
                pose = json.loads(
                    (
                        job_dir / "output/02_sam3d" / name / "pose_result.json"
                    ).read_text()
                )
                assert pose["model_source"] == "sam3d_inference"
                assert (
                    len(pose["post_optimization_direction_comparison"]["candidates"])
                    == 2
                )
                regions = {}
                for region, value in item["affordance_regions"].items():
                    points = np.asarray(value["points_world"])
                    assert points.ndim == 2 and points.shape[1] == 3 and len(points)
                    assert np.isfinite(points).all()
                    regions[region] = len(points)
                objects[name] = dict(
                    silhouette_iou=pose["silhouette_iou"],
                    scale=item["scale"],
                    model_source=pose["model_source"],
                    world_region_points=regions,
                )
            perception = json.loads((job_dir / "output/perception.json").read_text())
            assert perception["complete"] and not perception["objects_only"]
            Path(perception["sam2_code_source"]).resolve().relative_to(
                PROJECT_ROOT / "third_party/ultralytics"
            )
            code_sources = json.loads(
                (job_dir / "output/run_inputs/code_sources.json").read_text()
            )
            Path(code_sources["recovery"]).resolve().relative_to(PROJECT_ROOT / "src")
            for path in code_sources["sam3d"].values():
                Path(path).resolve().relative_to(PROJECT_ROOT / "third_party/sam3d")
            record["code_sources"] = code_sources
            timings = [
                json.loads(line)
                for line in (job_dir / "output/model_timings.jsonl")
                .read_text()
                .splitlines()
            ]
            assert sum(
                r["stage"] == "sam3d_inference" and r["succeeded"] for r in timings
            ) == len(metadata["requested_objects"])
            response = client.get(
                f"/v1/complex-demo/jobs/{job_id}/bundle", headers=headers
            )
            assert response.status_code == 200, response.text
            with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                assert archive.testzip() is None
                assert {"result.json", "bundle_manifest.json"}.issubset(
                    archive.namelist()
                )
                manifest = json.loads(archive.read("bundle_manifest.json"))
                for entry in manifest["files"]:
                    assert (
                        hashlib.sha256(archive.read(entry["path"])).hexdigest()
                        == entry["sha256"]
                    )
            if args.download_all:
                all_response = client.get(
                    f"/v1/complex-demo/jobs/{job_id}/bundle?scope=all", headers=headers
                )
                assert all_response.status_code == 200, all_response.text
                all_path = args.destination / "all_bundle.zip"
                all_path.write_bytes(all_response.content)
                with zipfile.ZipFile(io.BytesIO(all_response.content)) as archive:
                    assert archive.testzip() is None
                    assert json.loads(archive.read("result.json")) == result
                    if reference is not None:
                        assert (
                            json.loads(
                                archive.read("inputs/table_plane_reference.json")
                            )
                            == reference
                        )
                record.update(
                    all_bundle_status=200,
                    all_bundle_path=str(all_path),
                    table_plane_reference=result.get("table_plane_reference"),
                )
            seconds = lambda a, b: (
                datetime.fromisoformat(job[b]) - datetime.fromisoformat(job[a])
            ).total_seconds()
            record.update(
                passed=True,
                result_status=200,
                bundle_status=200,
                bundle_crc_valid=True,
                bundle_hashes_valid=True,
                bundle_bytes=len(response.content),
                pipeline_seconds=seconds("started_at", "completed_at"),
                package_seconds=seconds("completed_at", "updated_at"),
                total_seconds=time.perf_counter() - start,
                objects=objects,
            )
    except Exception as exc:
        record.update(passed=False, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(args.destination / "verification.json", record)
        print(
            json.dumps(
                {k: v for k, v in record.items() if k != "code_sha256"}, indent=2
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
