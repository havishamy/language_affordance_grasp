#!/usr/bin/env python3
"""Apply a controlled GPU memory load and, optionally, a compute load."""

from __future__ import annotations

import argparse
import os
import time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply a controlled GPU memory load and optional compute load."
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=7,
        help="Physical GPU index selected through CUDA_VISIBLE_DEVICES (default: 7).",
    )
    parser.add_argument(
        "--target-percent",
        type=float,
        default=97.0,
        help="Target percentage of total GPU memory in use (default: 97).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Seconds to hold memory; omit to run until Ctrl+C (default: unlimited).",
    )
    parser.add_argument(
        "--block-mib",
        type=int,
        default=256,
        help="Allocation block size in MiB (default: 256).",
    )
    parser.add_argument(
        "--compute",
        action="store_true",
        help="Continuously run FP16 matrix multiplications instead of idling after allocation.",
    )
    parser.add_argument(
        "--matrix-size",
        type=int,
        default=8192,
        help="Square matrix size used by --compute (default: 8192).",
    )
    args = parser.parse_args()

    if args.gpu < 0:
        parser.error("--gpu must be non-negative")
    if not 1.0 <= args.target_percent <= 99.0:
        parser.error("--target-percent must be between 1 and 99")
    if args.duration is not None and args.duration <= 0:
        parser.error("--duration must be positive")
    if args.block_mib < 32:
        parser.error("--block-mib must be at least 32")
    if args.matrix_size < 512 or args.matrix_size % 8 != 0:
        parser.error("--matrix-size must be at least 512 and divisible by 8")
    return args


def main() -> None:
    args = parse_args()

    # Set this before importing torch. Inside this process, the selected physical
    # GPU is then exposed as cuda:0.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available in this Python environment")

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    target_usage = args.target_percent / 100.0
    block_bytes = args.block_mib * 1024**2
    min_block_bytes = 32 * 1024**2
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    target_free = int(total_bytes * (1.0 - target_usage))

    print(f"Physical GPU: {args.gpu}")
    print(f"GPU name: {torch.cuda.get_device_name(device)}")
    print(f"Total memory: {total_bytes / 1024**3:.2f} GiB")
    print(f"Initially free: {free_bytes / 1024**3:.2f} GiB")
    print(f"Target usage: {args.target_percent:.1f}%")

    buffers: list[torch.Tensor] = []
    compute_tensors: list[torch.Tensor] = []

    try:
        if args.compute:
            matrix_mib = args.matrix_size * args.matrix_size * 2 / 1024**2
            print(
                f"Reserving three FP16 {args.matrix_size}x{args.matrix_size} matrices "
                f"({matrix_mib * 3:.0f} MiB total) before filling memory."
            )
            try:
                compute_tensors.extend(
                    [
                        torch.randn(
                            (args.matrix_size, args.matrix_size),
                            dtype=torch.float16,
                            device=device,
                        ),
                        torch.randn(
                            (args.matrix_size, args.matrix_size),
                            dtype=torch.float16,
                            device=device,
                        ),
                    ]
                )
                compute_tensors.append(torch.empty_like(compute_tensors[0]))
                for _ in range(3):
                    torch.mm(
                        compute_tensors[0], compute_tensors[1], out=compute_tensors[2]
                    )
                torch.cuda.synchronize(device)
            except torch.OutOfMemoryError as exc:
                raise SystemExit(
                    "Not enough free memory to create compute matrices. Use a smaller "
                    "--matrix-size or select a less occupied GPU."
                ) from exc

        while True:
            free_bytes, total_bytes = torch.cuda.mem_get_info(device)
            available = free_bytes - target_free
            if available < min_block_bytes:
                break

            allocation = min(block_bytes, available)
            elements = allocation // 2  # float16 uses two bytes per element.

            try:
                tensor = torch.empty(elements, dtype=torch.float16, device=device)
                tensor.fill_(1.0)  # Touch the allocation so the test writes memory.
                buffers.append(tensor)
                torch.cuda.synchronize(device)
            except torch.OutOfMemoryError:
                print("Reached the practical memory limit; stopping allocation.")
                break

        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        used_bytes = total_bytes - free_bytes
        print(f"Actual usage: {used_bytes / 1024**3:.2f} GiB")
        print(f"Usage percentage: {used_bytes / total_bytes * 100:.2f}%")
        if args.compute:
            assert len(compute_tensors) == 3
            deadline = None if args.duration is None else time.monotonic() + args.duration
            iterations = 0
            print(
                f"Running repeated FP16 {args.matrix_size}x{args.matrix_size} matrix "
                "multiplications; press Ctrl+C to stop."
            )
            while deadline is None or time.monotonic() < deadline:
                torch.mm(compute_tensors[0], compute_tensors[1], out=compute_tensors[2])
                iterations += 1
                # Prevent an unbounded launch queue while avoiding idle gaps.
                if iterations % 32 == 0:
                    torch.cuda.synchronize(device)
            torch.cuda.synchronize(device)
            print(f"Completed matrix multiplications: {iterations}")
        elif args.duration is None:
            print("Holding indefinitely; press Ctrl+C to release GPU memory.")
            while True:
                time.sleep(1.0)
        else:
            print(f"Holding for {args.duration:g} seconds; press Ctrl+C to stop early.")
            deadline = time.monotonic() + args.duration
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(1.0, remaining))
    except KeyboardInterrupt:
        print("\nTest stopped by user.")
    finally:
        try:
            torch.cuda.synchronize(device)
        except RuntimeError:
            pass
        compute_tensors.clear()
        buffers.clear()
        tensor = None
        torch.cuda.empty_cache()
        print("GPU memory released.")


if __name__ == "__main__":
    main()
