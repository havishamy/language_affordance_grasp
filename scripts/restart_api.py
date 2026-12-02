#!/usr/bin/env python3
"""Gracefully restart this checkout's API and embedded queue worker, then verify schema."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.request

from language_affordance_grasp.api.settings import ApiSettings
from language_affordance_grasp.config import PROJECT_ROOT
from language_affordance_grasp.utils import write_json, utc_now


def running_api_pids():
    result = []
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        try:
            if (
                path.stat().st_uid != os.getuid()
                or path.joinpath("cwd").resolve() != PROJECT_ROOT
            ):
                continue
            args = [
                s.decode(errors="replace")
                for s in path.joinpath("cmdline").read_bytes().split(b"\0")
                if s
            ]
            if "language_affordance_grasp.api.app:app" in args:
                result.append(int(path.name))
        except (OSError, PermissionError):
            continue
    return result


def active_jobs(settings):
    result = []
    for path in settings.complex_run_root.glob("*/status.json"):
        payload = json.loads(path.read_text())
        if payload.get("state") in ("uploading", "queued", "running"):
            result.append(payload["job_id"])
    return result


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1][0] != "Z"
    except OSError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    settings = ApiSettings.from_env()
    settings.validate()
    pids = running_api_pids()
    pending = active_jobs(settings)
    if args.check:
        print(
            json.dumps(
                dict(project=str(PROJECT_ROOT), api_pids=pids, active_jobs=pending)
            )
        )
        return
    if len(pids) > 1:
        raise RuntimeError(
            f"Multiple APIs for this checkout; refusing to guess a process: {pids}"
        )
    if pending:
        raise RuntimeError(f"Wait for active jobs before restarting: {pending}")
    for pid in pids:
        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + 20
        while alive(pid) and time.monotonic() < deadline:
            time.sleep(0.2)
        if alive(pid):
            raise RuntimeError(
                f"API {pid} did not exit gracefully; no force-kill performed"
            )
    run_root = PROJECT_ROOT / "runs"
    run_root.mkdir(exist_ok=True)
    with (run_root / "api_service.log").open("ab") as log:
        process = subprocess.Popen(
            [str(PROJECT_ROOT / "scripts/start_api.sh")],
            cwd=PROJECT_ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    (run_root / "api_service.pid").write_text(str(process.pid) + "\n")
    host = os.environ.get("LAG_API_HOST", "127.0.0.1")
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
    url = f"http://{host}:{os.environ.get('LAG_API_PORT', '8000')}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get(path):
        request = urllib.request.Request(
            url + path, headers={"Authorization": "Bearer " + settings.api_token}
        )
        with opener.open(request, timeout=2) as response:
            return json.load(response)

    deadline = time.monotonic() + 30
    last = None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("New API exited; inspect runs/api_service.log")
        try:
            health = get("/health")
            schema = get("/openapi.json")
            body = schema["paths"]["/v1/complex-demo/jobs"]["post"]["requestBody"][
                "content"
            ]["multipart/form-data"]["schema"]
            if "$ref" in body:
                body = schema["components"]["schemas"][body["$ref"].split("/")[-1]]
            if (
                not health.get("ok")
                or "table_plane_reference" not in body["properties"]
            ):
                raise RuntimeError("New API does not expose table_plane_reference")
            record = dict(
                passed=True,
                old_api_pids=pids,
                api_pid=process.pid,
                embedded_worker_restarted=True,
                table_plane_reference_declared=True,
                url=url,
                checked_at=utc_now(),
            )
            write_json(run_root / "api_restart_verification.json", record)
            print(json.dumps(record, indent=2))
            return
        except Exception as exc:
            last = exc
            time.sleep(0.3)
    raise RuntimeError(f"New API not ready: {last}")


if __name__ == "__main__":
    main()
