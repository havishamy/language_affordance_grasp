"""Execute the complete experiment with isolated frontend and SAM3D processes."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace as NS

from language_affordance_grasp.config import resolved_runtime, worker_environment
from language_affordance_grasp.geometry import (
    normalize_intrinsics_file,
    validate_calibration,
    validate_mask,
)
from language_affordance_grasp.projection import project_affordance_to_mesh
from language_affordance_grasp.utils import write_json
from language_affordance_grasp.validation import (
    ContractError,
    SUPPORTED_OBJECTS,
    SUPPORTED_AFFORDANCES,
    validate_inputs,
    parse_json_value,
    validate_request_shape,
    validate_minimum_dropper_size_ratio,
)
from language_affordance_grasp.instances import region_pairs, region_argument
from language_affordance_grasp.table_reference import load_reference

REGIONS = (
    ("wide_mouth_bottle", "stopper"),
    ("wide_mouth_bottle", "body_grasp"),
    ("beaker", "mouth"),
    ("dropper", "bulb"),
)


def check_gpu(gpu, minimum_mb):
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    free = {
        row.split(",")[0].strip(): int(row.split(",")[1])
        for row in result.stdout.splitlines()
    }
    if str(gpu) not in free:
        raise RuntimeError(f"Physical GPU {gpu} was not found")
    if free[str(gpu)] < minimum_mb:
        raise RuntimeError(
            f"GPU {gpu} has only {free[str(gpu)]} MiB free; require {minimum_mb} MiB"
        )
    return free[str(gpu)]


def run(args):
    objects = parse_json_value(args.requested_objects_json, "requested_objects")
    regions = parse_json_value(
        args.requested_affordance_regions_json, "requested_affordance_regions"
    )
    validate_request_shape(objects, regions)
    validate_minimum_dropper_size_ratio(args.minimum_dropper_size_ratio)
    parts = region_pairs(objects)
    config = resolved_runtime(args.config)
    root = Path(args.output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    gpu = (
        args.gpu
        if args.gpu is not None
        else os.environ.get("LAG_FORCE_GPU", config["runtime"]["gpu"])
    )
    env = worker_environment(config, gpu, root)
    stage_name, obj_name, region_name = "initialization", "", ""
    log = (root / "pipeline.log").open("a", buffering=1)

    @contextmanager
    def stage(name, obj="", region=""):
        nonlocal stage_name, obj_name, region_name
        stage_name, obj_name, region_name = name, obj, region
        print(f"[STAGE] {name} {obj} {region}", flush=True)
        log.write(f"[STAGE] {name} {obj} {region}\n")

        def record(event):
            with (root / "stage_timings.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        dict(
                            event=event,
                            stage=name,
                            object=obj,
                            region=region,
                            unix_time=time.time(),
                        )
                    )
                    + "\n"
                )

        record("stage_start")
        yield
        record("stage_end")

    def execute(command):
        print("[COMMAND] " + " ".join(command), flush=True)
        if not args.dry_run:
            subprocess.run(
                command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
            )

    canonical = root / "run_inputs/intrinsics_canonical.json"
    try:
        if not args.dry_run:
            free = check_gpu(
                gpu,
                int(
                    os.environ.get("LAG_MIN_FREE_MB", config["runtime"]["min_free_mb"])
                ),
            )
            log.write(f"Physical GPU: {gpu} ({free} MiB free at start)\n")
            with stage("input_validation"):
                validate_inputs(
                    NS(
                        **{
                            **vars(args),
                            "output": str(root / "run_inputs/input_validation.json"),
                        }
                    )
                )
            with stage("intrinsics_normalization"):
                normalize_intrinsics_file(args.intrinsics, canonical)
            with stage("calibration_validation"):
                validate_calibration(args.calibration, args.world_ee)
        command = [
            config["runtime"]["qwen_python"],
            "-m",
            "language_affordance_grasp.pipeline.perception",
            "--rgb",
            args.rgb,
            "--output-dir",
            str(root),
            "--model",
            config["models"]["qwen"],
            "--quantization",
            config["runtime"]["quantization"],
            "--sam-repo",
            config["models"]["sam2_repo"],
            "--sam-checkpoint",
            config["models"]["sam2"],
            "--requested-objects-json",
            json.dumps(objects),
        ]
        for key, env_name in [
            ("stopper", "LAG_STOPPER_INSTRUCTION"),
            ("body_grasp", "LAG_BODY_GRASP_INSTRUCTION"),
            ("mouth", "LAG_BEAKER_MOUTH_INSTRUCTION"),
            ("bulb", "LAG_BULB_INSTRUCTION"),
        ]:
            command += [
                "--" + key.replace("_", "-") + "-instruction",
                os.environ.get(env_name, config["instructions"][key]),
            ]
        manual = args.manual_affordance_points_json
        if manual:
            existing = all(
                (root / "00_segmentation" / obj / "mask.png").is_file()
                for obj in objects
            )
            command += ["--validate-masks-only" if existing else "--objects-only"]
        with stage("qwen_sam_perception"):
            execute(command)
        if not args.dry_run:
            for obj in objects:
                with stage("mask_validation", obj):
                    validate_mask(
                        root / "00_segmentation" / obj / "mask.png", args.rgb, obj, 100
                    )
            if manual:
                from language_affordance_grasp.manual import manual_heatmap

                for obj, region in parts:
                    with stage("manual_affordance", obj, region):
                        manual_heatmap(
                            NS(
                                object=obj,
                                region=region,
                                points_json=manual,
                                rgb=args.rgb,
                                target_mask=str(
                                    root / "00_segmentation" / obj / "mask.png"
                                ),
                                output_dir=str(root / "01_affordance" / obj / region),
                                sigma=18,
                            )
                        )
        command = [
            config["runtime"]["sam3d_python"],
            "-m",
            "language_affordance_grasp.pipeline.reconstruction",
            "--repo",
            config["models"]["sam3d_repo"],
            "--rgb",
            args.rgb,
            "--depth",
            args.depth,
            "--intrinsics",
            str(canonical),
            "--depth-scale",
            str(args.depth_scale),
            "--output-dir",
            str(root),
            "--device",
            "cuda",
            "--config",
            config["models"]["sam3d_config"],
            "--refinement-config",
            config["models"]["pose_profile"],
            "--refinement-profile",
            os.environ.get("LAG_POSE_REFINEMENT_PROFILE", "selected"),
            "--requested-objects-json",
            json.dumps(objects),
        ]
        if args.table_mask:
            command += ["--table-mask", args.table_mask]
        if args.table_plane_reference:
            load_reference(args.table_plane_reference)
            command += [
                "--table-plane-reference",
                args.table_plane_reference,
                "--calibration",
                args.calibration,
                "--world-ee",
                args.world_ee,
            ]
        if os.environ.get("LAG_SAM3D_CACHED_MESH_DIR"):
            command += [
                "--cached-mesh-dir",
                str(Path(os.environ["LAG_SAM3D_CACHED_MESH_DIR"]).resolve()),
            ]
        with stage("sam3d_batch"):
            execute(command)
        if args.dry_run:
            return {"dry_run": True, "output_dir": str(root), "gpu": gpu}
        for obj, region in parts:
            with stage("affordance_projection", obj, region):
                project_affordance_to_mesh(
                    heatmap_path=root
                    / "01_affordance"
                    / obj
                    / region
                    / "affordance_heatmap.npy",
                    mesh_path=root / "02_sam3d" / obj / "optimized_mesh_camera.ply",
                    intrinsics_path=canonical,
                    output_dir=root / "03_projection" / obj / region,
                    **config["projection"],
                )
        from language_affordance_grasp.export import export_results

        fields = dict(vars(args), model_point_count=50000, max_region_points=4096)
        for obj in objects:
            fields[obj + "_mask"] = str(root / "00_segmentation" / obj / "mask.png")
            fields[obj + "_mesh"] = str(
                root / "02_sam3d" / obj / "optimized_mesh_camera.ply"
            )
            fields[obj + "_pose"] = str(root / "02_sam3d" / obj / "pose_result.json")
        for obj, region in parts:
            name = region_argument(obj, region)
            fields[name + "_region"] = str(
                root / "03_projection" / obj / region / "affordance_region_camera.npz"
            )
            fields[name + "_heatmap"] = str(
                root / "01_affordance" / obj / region / "affordance_heatmap.npy"
            )
        with stage("result_export"):
            return export_results(NS(**fields))
    except Exception as exc:
        failure = root / "failure.json"
        if not failure.is_file():
            payload = (
                exc.payload
                if isinstance(exc, ContractError)
                else dict(
                    stage=stage_name,
                    object=obj_name or None,
                    region=region_name or None,
                    code="PIPELINE_FAILED",
                    message=f"{type(exc).__name__}: {exc}",
                )
            )
            write_json(failure, payload)
        raise
    finally:
        log.close()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "rgb",
        "depth",
        "intrinsics",
        "calibration",
        "world-ee",
        "capture-id",
        "output-dir",
    ):
        p.add_argument("--" + key, required=True)
    p.add_argument("--config")
    p.add_argument("--gpu")
    p.add_argument("--job-id", default="standalone")
    p.add_argument("--depth-scale", type=float, default=0.001)
    p.add_argument("--minimum-dropper-size-ratio", type=float, default=1.10)
    p.add_argument("--table-mask", default="")
    p.add_argument("--table-plane-reference", default=None)
    p.add_argument("--requested-objects-json", default=json.dumps(SUPPORTED_OBJECTS))
    p.add_argument(
        "--requested-affordance-regions-json", default=json.dumps(SUPPORTED_AFFORDANCES)
    )
    p.add_argument("--manual-affordance-points-json", default="")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv=None):
    return run(parser().parse_args(argv))


if __name__ == "__main__":
    main()
