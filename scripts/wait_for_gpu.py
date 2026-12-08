#!/usr/bin/env python3
"""Wait for at most two idle NVIDIA GPUs and hold them until released."""

import argparse
from contextlib import contextmanager
import csv
import fcntl
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass


CLAIM_RACE = 75
MAX_GPUS = 2
LOCK_DIRECTORY = Path("/tmp")
MEMORY_HEADROOM_MIB = 1024
IDLE_MEMORY_LIMIT_MIB = 64
TARGET_MEMORY_PERCENT = 97
MIB = 1024**2


@dataclass(frozen=True)
class Gpu:
    index: int
    uuid: str
    free: int
    used: int
    utilization: int


def smi_rows(query):
    result = subprocess.run(
        ["nvidia-smi", query, "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    return csv.reader(result.stdout.splitlines(), skipinitialspace=True)


def gpu_processes(uuid=None):
    command = ["nvidia-smi", "-q", "-x"]
    if uuid is not None:
        command += ["-i", uuid]
    result = subprocess.run(
        command, capture_output=True, text=True, check=True, timeout=10
    )
    states = {}
    for gpu in ET.fromstring(result.stdout).findall("gpu"):
        processes = gpu.find("processes")
        if processes is None:
            continue
        pids = {int(row.findtext("pid")) for row in processes.findall("process_info")}
        states[gpu.findtext("uuid")] = (pids, gpu.findtext("display_active"))
    return states


def gpu_rows():
    for row in smi_rows(
        "--query-gpu=index,uuid,memory.free,memory.used,utilization.gpu"
    ):
        if len(row) != 5 or not all(row[column].isdigit() for column in (0, 2, 3, 4)):
            continue
        index, uuid, free, used, utilization = row
        yield Gpu(int(index), uuid, int(free), int(used), int(utilization))


def idle_gpus(args):
    visibility = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible = visibility.split(",") if visibility is not None else None
    devices = []
    for gpu in gpu_rows():
        if args.gpu is not None and args.gpu != gpu.index:
            continue
        if visible is not None and not any(
            value == str(gpu.index)
            or (value.startswith("GPU-") and gpu.uuid.startswith(value))
            for value in visible
        ):
            continue
        if gpu.used > IDLE_MEMORY_LIMIT_MIB or gpu.utilization != 0:
            continue
        if gpu.free >= args.min_free_mib + MEMORY_HEADROOM_MIB:
            devices.append(gpu)
    if not devices:
        return []
    states = gpu_processes()
    return sorted(
        (gpu for gpu in devices if states.get(gpu.uuid) == (set(), "Disabled")),
        key=lambda gpu: (-gpu.free, gpu.index),
    )


def notify_new_processes(index, uuid, poll_seconds):
    seen = set()
    while True:
        time.sleep(poll_seconds)
        try:
            states = gpu_processes(uuid)
            peers = states[uuid][0] - {os.getpid()}
        except (
            subprocess.SubprocessError,
            OSError,
            ET.ParseError,
            KeyError,
            TypeError,
            ValueError,
        ):
            continue
        for pid in sorted(peers - seen):
            print(
                f"Another process (PID {pid}) is using GPU {index}. "
                "Still holding; press Ctrl+C to release.",
                flush=True,
            )
        seen = peers


def hold(args):
    if gpu_processes(args.worker).get(args.worker) != (set(), "Disabled"):
        return CLAIM_RACE

    import torch

    with torch.inference_mode():
        try:
            left = torch.randn((4096, 4096), device="cuda:0", dtype=torch.float16)
            right = torch.randn_like(left)
            result = torch.empty_like(left)
            torch.mm(left, right, out=result)
            torch.cuda.synchronize()
            state = gpu_processes(args.worker).get(args.worker)
            if state is None or state[0] - {os.getpid()} or state[1] != "Disabled":
                return CLAIM_RACE
            free, total = torch.cuda.mem_get_info()
            if free < args.min_free_mib * MIB:
                return CLAIM_RACE
            leave_free = math.ceil(total * (100 - TARGET_MEMORY_PERCENT) / 100)
            allocation_unit = 2 * MIB
            reserve = max(0, free - leave_free) // allocation_unit * allocation_unit
            reservation = torch.empty(reserve, dtype=torch.uint8, device="cuda:0")
        except torch.cuda.OutOfMemoryError:
            return CLAIM_RACE

        free, total = torch.cuda.mem_get_info()
        used_pct = 100 * (total - free) / total
        deadline = None
        release_message = "Press Ctrl+C to release."
        if args.hold_seconds is not None:
            deadline = time.monotonic() + args.hold_seconds
            release_message = f"Releases after {args.hold_seconds:g} seconds or Ctrl+C."
        print(
            f"GPU_READY={args.gpu}  {used_pct:.2f}% memory used, "
            f"{free // MIB} MiB free. {release_message} "
            f"For the API, set LAG_FORCE_GPU={args.gpu} in .env.local.",
            flush=True,
        )
        threading.Thread(
            target=notify_new_processes,
            args=(args.gpu, args.worker, args.poll_seconds),
            daemon=True,
        ).start()
        try:
            while deadline is None or time.monotonic() < deadline:
                for _ in range(64):
                    torch.mm(left, right, out=result)
                torch.cuda.synchronize()
        finally:
            del reservation
            torch.cuda.empty_cache()
            print(f"Released GPU {args.gpu}.", flush=True)
    return 0


@contextmanager
def try_lock(name):
    lock = LOCK_DIRECTORY / f"lag-gpu-wait-{os.getuid()}-{name}.lock"
    with os.fdopen(
        os.open(lock, os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600), "w"
    ) as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def claim_worker(args):
    with try_lock(args.worker) as device_locked:
        if device_locked:
            # All copies run by the same user share these two slots.
            for slot in range(MAX_GPUS):
                with try_lock(f"slot-{slot}") as slot_locked:
                    if not slot_locked:
                        continue
                    if not any(gpu.uuid == args.worker for gpu in idle_gpus(args)):
                        return CLAIM_RACE
                    return hold(args)
    return CLAIM_RACE


def start_claim(gpu, args):
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        gpu.uuid,
        "--gpu",
        str(gpu.index),
        "--min-free-mib",
        str(args.min_free_mib),
        "--poll-seconds",
        str(args.poll_seconds),
    ]
    if args.hold_seconds is not None:
        command.extend(("--hold-seconds", str(args.hold_seconds)))
    return subprocess.Popen(
        command,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu.uuid},
        start_new_session=True,
    )


def wait_for_gpus(args):
    limit = 1 if args.gpu is not None else args.max_gpus
    print(f"Waiting for up to {limit} idle GPU(s). Press Ctrl+C to stop.", flush=True)
    workers = {}
    exit_code = None
    try:
        while workers or exit_code is None:
            for uuid, worker in list(workers.items()):
                result = worker.poll()
                if result is None:
                    continue
                del workers[uuid]
                if result != CLAIM_RACE:
                    exit_code = result or exit_code or 0
            if exit_code is None and len(workers) < limit:
                for gpu in idle_gpus(args):
                    if gpu.uuid not in workers:
                        workers[gpu.uuid] = start_claim(gpu, args)
                    if len(workers) == limit:
                        break
            if workers or exit_code is None:
                time.sleep(args.poll_seconds)
        return exit_code
    finally:
        for worker in workers.values():
            if worker.poll() is None:
                worker.send_signal(signal.SIGINT)
        for worker in workers.values():
            try:
                worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                worker.terminate()
                worker.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, help="wait for only this physical GPU index")
    parser.add_argument("--max-gpus", type=int, choices=(1, MAX_GPUS), default=MAX_GPUS)
    parser.add_argument(
        "--hold-seconds",
        type=float,
        default=None,
        help="optional timeout in seconds (300 = five minutes); default: Ctrl+C",
    )
    parser.add_argument("--poll-seconds", type=float, default=2)
    parser.add_argument("--min-free-mib", type=int, default=15000)
    parser.add_argument("--check", action="store_true", help="list idle GPUs and exit")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    for value in (args.hold_seconds, args.poll_seconds):
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error("poll and hold durations must be positive and finite")
    if args.min_free_mib <= 0:
        parser.error("--min-free-mib must be positive")
    if args.worker:
        return claim_worker(args)

    if args.check:
        devices = idle_gpus(args)
        for gpu in devices:
            print(f"GPU {gpu.index}: {gpu.free} MiB free")
        if not devices:
            print("No idle GPU currently meets the requirements.")
        return 0

    return wait_for_gpus(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.stderr.strip() or str(exc)) from None
    except (FileNotFoundError, subprocess.TimeoutExpired, ET.ParseError) as exc:
        raise SystemExit(str(exc)) from None
