#!/usr/bin/env python3
"""Replay saved inputs into fresh directories; validate the complete API artifact contract."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
import zipfile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def run_case(source: Path, destination: Path, script: Path, gpu: str, expected_failure=False):
    from language_affordance_grasp.complex_demo_api import build_complex_bundle, validate_complex_result

    status = json.loads((source / "status.json").read_text())
    metadata = status["metadata"]
    job_id = str(uuid.uuid4())
    output = destination / "output"
    destination.mkdir(parents=True, exist_ok=False)
    command = ["bash", str(script)]
    for flag, path in (("--rgb", source / "inputs/rgb.png"), ("--depth", source / "inputs/depth.png"),
                       ("--intrinsics", source / "inputs/camera.json"),
                       ("--world-ee", source / "inputs/T_world_ee.json")):
        command += [flag, str(path)]
    # Preserve the calibration currently configured in the source job's command.
    original = status["command"]
    calibration = original[original.index("--calibration") + 1]
    command += ["--calibration", calibration, "--depth-scale", str(metadata["depth_scale"]),
                "--capture-id", metadata["capture_id"], "--job-id", job_id,
                "--gpu", gpu, "--output-dir", str(output)]
    points = metadata.get("manual_affordance_points")
    if points:
        command += ["--manual-affordance-points-json", json.dumps(points)]
    record = {"source_job": source.name, "job_id": job_id, "gpu": gpu, "command": command,
              "script": str(script), "metadata": metadata}
    (destination / "benchmark.json").write_text(json.dumps(record, indent=2))
    start = time.perf_counter()
    with (destination / "worker.log").open("w") as stream:
        result = subprocess.run(command, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT,
                                env=os.environ.copy(), timeout=1200)
    record.update(exit_code=result.returncode, pipeline_seconds=time.perf_counter() - start)
    if result.returncode == 0:
        payload = json.loads((output / "result.json").read_text())
        validate_complex_result(output, payload, job_id, metadata)
        import numpy as np
        for name, item in payload['objects'].items():
            assert np.asarray(item['T_world_object']).shape == (4, 4)
            assert np.isfinite(item['T_world_object']).all()
            assert np.isfinite(item['scale']).all() and np.all(np.asarray(item['scale']) > 0)
            for region in item['affordance_regions'].values():
                points_world = np.asarray(region['points_world'])
                assert points_world.ndim == 2 and points_world.shape[1] == 3
                assert len(points_world) and np.isfinite(points_world).all()
        # Exercise the same bundle builder used by the API, without starting its worker/server.
        (output / "job.json").write_text(json.dumps({"job_id": job_id, "state": "completed", "metadata": metadata}))
        pack_start = time.perf_counter()
        bundle = build_complex_bundle(destination, "results")
        record.update(contract_valid=True, bundle_seconds=time.perf_counter() - pack_start,
                      bundle_bytes=bundle.stat().st_size)
    else:
        record["contract_valid"] = False
        failure_path = output / "failure.json"
        record["failure"] = json.loads(failure_path.read_text()) if failure_path.is_file() else None
        if expected_failure:
            assert record['failure'] and record['failure']['stage'] == 'affordance_validation'
            assert not (output / '02_sam3d').exists(), 'A rejected affordance must not start SAM3D'
            record['expected_failure_verified'] = True
    record["total_seconds"] = time.perf_counter() - start
    (destination / "benchmark.json").write_text(json.dumps(record, indent=2))
    print(json.dumps({k: v for k, v in record.items() if k not in {"command", "metadata"}}, indent=2), flush=True)
    if result.returncode and not expected_failure:
        raise RuntimeError(f"Pipeline failed; see {destination / 'worker.log'}")
    if result.returncode == 0 and expected_failure:
        raise RuntimeError("Expected the invalid-affordance case to be rejected")


def run_api_case(source: Path, destination: Path, script: Path, gpu: str):
    """Exercise upload -> queue/worker -> result -> bundle in an isolated ASGI app."""
    from fastapi.testclient import TestClient
    from language_affordance_grasp.complex_demo_api import ApiSettings, create_app, validate_complex_result
    status = json.loads((source / 'status.json').read_text())
    metadata = status['metadata']
    assert not metadata.get('manual_affordance_points'), 'Use CLI replay for saved manual points'
    destination.mkdir(parents=True, exist_ok=False)
    settings = ApiSettings(
        titration_run_root=destination / 'titration_jobs', complex_run_root=destination / 'complex_jobs',
        stirring_run_root=destination / 'stirring_jobs',
        titration_pipeline_script=REPO / 'scripts/run_titration_two_object.sh',
        complex_pipeline_script=script, stirring_pipeline_script=REPO / 'scripts/run_glass_rod_stirring.sh',
        calibration_path=Path(status['command'][status['command'].index('--calibration') + 1]),
        api_token='isolated-benchmark-only')
    previous_gpu = os.environ.get('LAG_FORCE_GPU')
    os.environ['LAG_FORCE_GPU'] = gpu
    try:
        start = time.perf_counter()
        with TestClient(create_app(settings)) as client, ExitStack() as stack:
            headers = {'Authorization': 'Bearer isolated-benchmark-only'}
            files = {key: (name, stack.enter_context((source / 'inputs' / name).open('rb')))
                     for key, name in [('rgb','rgb.png'), ('depth','depth.png'),
                                       ('camera','camera.json'), ('world_ee','T_world_ee.json')]}
            response = client.post('/v1/complex-demo/jobs', headers=headers, files=files,
                data={'capture_id': metadata['capture_id'], 'depth_scale': str(metadata['depth_scale']), 'gpu': gpu})
            assert response.status_code == 202, response.text
            job_id = response.json()['job_id']
            job_dir = settings.complex_run_root / job_id
            record = dict(source_job=source.name, job_id=job_id, gpu=gpu, mode='isolated_asgi_api',
                          api_job_dir=str(job_dir), script=str(script), upload_status=202)
            (destination / 'benchmark.json').write_text(json.dumps(record, indent=2))
            deadline = time.monotonic() + 1200
            while time.monotonic() < deadline:
                response = client.get(f'/v1/complex-demo/jobs/{job_id}', headers=headers)
                response.raise_for_status()
                job = response.json()
                if job['state'] in {'completed','failed','interrupted'}:
                    break
                time.sleep(0.25)
            else:
                raise TimeoutError('API job did not finish within 1200 seconds')
            assert job['state'] == 'completed', job.get('error')
            response = client.get(f'/v1/complex-demo/jobs/{job_id}/result', headers=headers)
            assert response.status_code == 200, response.text
            payload = response.json()
            validate_complex_result(job_dir / 'output', payload, job_id, metadata)
            response = client.get(f'/v1/complex-demo/jobs/{job_id}/bundle', headers=headers)
            assert response.status_code == 200
            with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                assert archive.testzip() is None
                assert 'result.json' in archive.namelist() and 'bundle_manifest.json' in archive.namelist()
            seconds = lambda a,b: (datetime.fromisoformat(job[b])-datetime.fromisoformat(job[a])).total_seconds()
            record.update(exit_code=0, contract_valid=True, result_status=200, bundle_status=200,
                          bundle_crc_valid=True, bundle_bytes=len(response.content),
                          pipeline_seconds=seconds('started_at','completed_at'),
                          bundle_seconds=seconds('completed_at','updated_at'), total_seconds=time.perf_counter()-start)
            (destination / 'benchmark.json').write_text(json.dumps(record, indent=2))
            print(json.dumps(record, indent=2), flush=True)
    finally:
        if previous_gpu is None:
            os.environ.pop('LAG_FORCE_GPU', None)
        else:
            os.environ['LAG_FORCE_GPU'] = previous_gpu


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-job")
    source.add_argument("--cases-json", type=Path, help="Sequential replay cases with source_job, destination, optional script/expected_failure")
    p.add_argument("--destination", type=Path)
    p.add_argument("--script", type=Path, default=REPO / "scripts/run_complex_demo_three_object.sh")
    p.add_argument("--gpu", required=True)
    args = p.parse_args()
    if args.cases_json:
        for case in json.loads(args.cases_json.read_text()):
            source_path = REPO / 'runs/complex_demo_jobs' / case['source_job']
            destination = Path(case['destination']).resolve()
            script = Path(case.get('script', args.script)).resolve()
            if case.get('use_api'):
                run_api_case(source_path, destination, script, args.gpu)
            else:
                run_case(source_path, destination, script, args.gpu, case.get('expected_failure', False))
    else:
        if args.destination is None:
            p.error('--destination is required with --source-job')
        run_case(REPO / "runs/complex_demo_jobs" / args.source_job,
                 args.destination.resolve(), args.script.resolve(), args.gpu)


if __name__ == "__main__":
    main()
