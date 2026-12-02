"""Load models once per complex-demo stage, preserving the existing artifact contract.

The affordance and SAM3D stages use separate processes so their GPU allocations
are released at the stage boundary. No geometry/loss/threshold settings change.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
from pathlib import Path
import sys
import time

from language_affordance_grasp.export import export_combined_mesh_and_point_cloud
from language_affordance_grasp.instances import (
    SINGLE_OBJECTS,
    INSTANCE_SEEDS,
    object_class,
    affordances_for,
)
from language_affordance_grasp.validation import validate_request_shape
from language_affordance_grasp.table_reference import load_reference, plane_in_camera


class Timings:
    def __init__(self, root: Path):
        self.root = root
        self.path = root / "model_timings.jsonl"

    @contextmanager
    def measure(self, stage, obj="", region="", device=None):
        import torch

        def sync():
            if device is not None and torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)

        sync()
        started = time.perf_counter()
        succeeded = False
        try:
            yield
            sync()
            succeeded = True
        finally:
            self.root.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as stream:
                stream.write(
                    json.dumps(
                        dict(
                            stage=stage,
                            object=obj,
                            region=region,
                            seconds=time.perf_counter() - started,
                            succeeded=succeeded,
                        )
                    )
                    + "\n"
                )


def failure(root, stage, obj, region, exc):
    from language_affordance_grasp.validation import ContractError
    from language_affordance_grasp.utils import write_json

    error = (
        exc.payload
        if isinstance(exc, ContractError)
        else dict(
            stage="object_reconstruction",
            substage=stage,
            object=obj or None,
            region=region or None,
            code="OBJECT_RECONSTRUCTION_FAILED",
            message=f"{type(exc).__name__}: {exc}",
        )
    )
    write_json(root / "failure.json", error)


def run_reconstructions(args):
    import torch
    from language_affordance_grasp.pose.refinement import (
        load_profile,
        refinement_kwargs,
    )
    from language_affordance_grasp.utils import write_json

    root = Path(args.output_dir)
    objects = json.loads(
        getattr(args, "requested_objects_json", json.dumps(SINGLE_OBJECTS))
    )
    validate_request_shape(objects, affordances_for(objects))
    repo = Path(args.repo).resolve()
    timings = Timings(root)
    obj = ""
    stage = "sam3d_model_load"
    try:
        reference = load_reference(getattr(args, "table_plane_reference", None))
        world_from_sam3d = None
        if reference is not None:
            from language_affordance_grasp.geometry import (
                resolve_world_from_opencv_camera,
                SAM3D_TO_OPENCV,
            )

            world_from_opencv, _ = resolve_world_from_opencv_camera(
                args.calibration, args.world_ee
            )
            world_from_sam3d = world_from_opencv @ SAM3D_TO_OPENCV
            normal, offset = plane_in_camera(world_from_sam3d, reference)
            write_json(root / "run_inputs/table_plane_reference.json", reference)
            write_json(
                root / "run_inputs/table_plane_camera.json",
                dict(
                    source="base_reference",
                    frame="sam3d_camera",
                    normal=normal.tolist(),
                    offset_m=offset,
                    T_world_from_sam3d=world_from_sam3d.tolist(),
                ),
            )
        refinement_profile = load_profile(
            args.refinement_config, args.refinement_profile
        )
        write_json(root / "run_inputs/pose_refinement_profile.json", refinement_profile)
        sys.path.insert(0, str(repo))
        with timings.measure(stage, device=args.device):
            from language_affordance_grasp.pose import recovery
            from language_affordance_grasp.pose.recovery import to_single_trimesh
            from language_affordance_grasp.models.sam3d import SAM3DModel

            inference = None if args.cached_mesh_dir else SAM3DModel(repo, args.config)
        write_json(
            root / "run_inputs/code_sources.json",
            {
                "recovery": recovery.__file__,
                "sam3d": inference.source_paths if inference is not None else {},
            },
        )
        rgb = recovery.load_rgb_image(args.rgb)
        depth = recovery.load_depth_image(args.depth, depth_scale=args.depth_scale)
        intrinsics = recovery.load_intrinsics(args.intrinsics)
        table = recovery.load_binary_mask(args.table_mask) if args.table_mask else None
        for obj in objects:
            seed = INSTANCE_SEEDS[obj]
            output = root / "02_sam3d" / obj
            output.mkdir(parents=True, exist_ok=True)
            mask = recovery.load_binary_mask(
                str(root / "00_segmentation" / obj / "mask.png")
            )
            stage = "cached_mesh_load" if inference is None else "sam3d_inference"
            with timings.measure(stage, obj, device=args.device):
                if inference is None:
                    folder = Path(args.cached_mesh_dir)
                    candidates = [
                        folder / f"{obj}_generator_frame.ply",
                        folder / f"{obj}.glb",
                        folder / f"{obj}.ply",
                        folder / obj / "sam3d_raw_generator.glb",
                    ]
                    cached_mesh = next((p for p in candidates if p.is_file()), None)
                    if cached_mesh is None:
                        raise FileNotFoundError(
                            f"No generator-frame cached mesh for {obj} in {folder}"
                        )
                    sam3d_output = {
                        "glb": recovery.trimesh.load(cached_mesh, process=False)
                    }
                else:
                    # Inference resets torch.manual_seed(seed) for every object, as before.
                    sam3d_output = inference(rgb, mask, seed=seed)
                if sam3d_output.get("glb") is None:
                    raise RuntimeError(f"SAM3D returned no mesh for {obj}")
            # Keep generator-frame geometry for future mask/refinement experiments.
            raw_mesh = to_single_trimesh(sam3d_output["glb"])
            raw_mesh.export(output / "sam3d_raw_generator.glb")
            stage = "pose_scale_recovery"
            with timings.measure(stage, obj, device=args.device):
                result = recovery.recover_glass_pose_depth_anchor(
                    rgb_image=rgb,
                    depth_image=depth,
                    object_mask=mask,
                    intrinsics=intrinsics,
                    sam3d_output=sam3d_output,
                    output_dir=str(output),
                    table_mask=table,
                    device=args.device,
                    fill_holes=False,
                    smooth_iters=0,
                    table_plane_reference=reference,
                    world_from_camera=world_from_sam3d,
                    **refinement_kwargs(refinement_profile, object_class(obj)),
                )
            stage = "reconstruction_export"
            with timings.measure(stage, obj):
                combined = export_combined_mesh_and_point_cloud(
                    object_mesh_path=result.optimized_mesh_camera_ply,
                    table_mesh_path=result.table_mesh_camera_ply,
                    output_dir=str(output),
                    total_point_samples=120000,
                    table_point_ratio=0.35,
                )
                pose_path = output / "pose_result.json"
                payload = json.loads(pose_path.read_text())
                payload.update(combined)
                payload["refinement_profile"] = refinement_profile["name"]
                payload.update(
                    instance_id=obj, object_class=object_class(obj), inference_seed=seed
                )
                payload["raw_generator_mesh"] = str(output / "sam3d_raw_generator.glb")
                payload["model_source"] = (
                    "cached_generator_mesh" if inference is None else "sam3d_inference"
                )
                if inference is None:
                    payload["cached_mesh_path"] = str(cached_mesh.resolve())
                pose_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            # Keep only model weights between objects. Do not retain output tensors.
            del sam3d_output, result
            gc.collect()
            if torch.device(args.device).type == "cuda":
                torch.cuda.empty_cache()
    except Exception as exc:
        failure(root, stage, obj, "", exc)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "rgb", "depth", "intrinsics", "output-dir", "config"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--depth-scale", type=float, default=0.001)
    parser.add_argument("--table-mask", default="")
    parser.add_argument("--table-plane-reference")
    parser.add_argument("--calibration")
    parser.add_argument("--world-ee")
    parser.add_argument("--refinement-config")
    parser.add_argument("--refinement-profile", default="selected")
    parser.add_argument("--cached-mesh-dir")
    parser.add_argument("--requested-objects-json", default=json.dumps(SINGLE_OBJECTS))
    args = parser.parse_args()
    run_reconstructions(args)


if __name__ == "__main__":
    main()
