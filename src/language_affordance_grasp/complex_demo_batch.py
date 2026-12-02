"""Load models once per complex-demo stage, preserving the existing artifact contract.

The affordance and SAM3D stages use separate processes so their GPU allocations
are released at the stage boundary. No geometry/loss/threshold settings change.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS

OBJECTS = ("wide_mouth_bottle", "beaker", "dropper")
REGIONS = (("wide_mouth_bottle", "stopper"), ("wide_mouth_bottle", "body_grasp"),
           ("beaker", "mouth"), ("dropper", "bulb"))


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
                stream.write(json.dumps(dict(stage=stage, object=obj, region=region,
                    seconds=time.perf_counter() - started, succeeded=succeeded)) + "\n")


def failure(root, stage, obj, region, exc):
    from language_affordance_grasp.complex_demo_export import ContractError, write_json
    if isinstance(exc, ContractError):
        error = exc.payload
    else:
        # Keep the existing public failure stages/codes while recording the
        # more precise internal stage for debugging.
        public_stage, code = {
            "affordance_model_load": ("affordance_inference", "AFFORDANCE_INFERENCE_FAILED"),
            "affordance_input_preparation": ("affordance_input_preparation", "AFFORDANCE_PREPARATION_FAILED"),
            "affordance_inference": ("affordance_inference", "AFFORDANCE_INFERENCE_FAILED"),
            "affordance_remap": ("affordance_remap", "AFFORDANCE_REMAP_FAILED"),
            "affordance_validation": ("affordance_validation", "INVALID_AFFORDANCE"),
            "affordance_separation_validation": ("affordance_separation_validation", "AFFORDANCE_REGIONS_NOT_SEPARATED"),
        }.get(stage, ("object_reconstruction", "OBJECT_RECONSTRUCTION_FAILED"))
        error = dict(stage=public_stage, substage=stage, object=obj or None, region=region or None,
                     code=code, message=f"{type(exc).__name__}: {exc}")
    write_json(root / "failure.json", error)


def run_affordances(args):
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from language_affordance_grasp.affordance_roi import prepare, remap_heatmap
    from language_affordance_grasp.complex_demo_export import (
        validate_affordance, validate_affordance_separation,
    )
    root = Path(args.output_dir)
    timings = Timings(root)
    obj = region = ""
    stage = "affordance_model_load"
    try:
        # Import the existing project without editing it or changing its checkpoint loader.
        sys.path.insert(0, str(Path(args.repo).resolve()))
        with timings.measure(stage, device=args.device):
            from affordance.infer_chem_hova import load_checkpoint, infer_one
            from affordance.models.text_encoder import MiniLMTextEncoder
            from affordance.utils.visualize import overlay_heatmap_on_rgb, save_rgb
            model, text_model, image_size = load_checkpoint(args.checkpoint, torch.device(args.device))
            text_encoder = MiniLMTextEncoder(text_model, freeze=True).to(args.device)
        instructions = dict(zip(REGIONS, (args.stopper_instruction, args.body_instruction,
                                         args.mouth_instruction, args.bulb_instruction)))
        for obj, region in REGIONS:
            base = root / "01_affordance" / obj / region
            target_mask = root / "00_segmentation" / obj / "mask.png"
            others = [str(root / "00_segmentation" / name / "mask.png") for name in OBJECTS if name != obj]
            stage = "affordance_input_preparation"
            with timings.measure(stage, obj, region):
                prepare(NS(rgb=args.rgb, target_mask=str(target_mask), other_mask=others,
                           method=args.method, expansion=0.35, other_dilation=args.other_dilation,
                           output_dir=str(base)))
            stage = "affordance_inference"
            with timings.measure(stage, obj, region, args.device):
                rgb = np.asarray(Image.open(base / "model_input.png").convert("RGB"))
                heatmap, (px, py) = infer_one(model, text_encoder, rgb, instructions[obj, region],
                                             image_size, torch.device(args.device))
                model_output = base / "model_output"
                model_output.mkdir(parents=True, exist_ok=True)
                overlay = overlay_heatmap_on_rgb(rgb, heatmap).copy()
                cv2.circle(overlay, (px, py), 6, (255, 255, 255), -1)
                np.save(model_output / "affordance_heatmap.npy", heatmap)
                cv2.imwrite(str(model_output / "affordance_heatmap.png"), np.clip(heatmap * 255, 0, 255).astype(np.uint8))
                save_rgb(model_output / "affordance_overlay.png", overlay)
            stage = "affordance_remap"
            with timings.measure(stage, obj, region):
                remap_heatmap(NS(metadata=str(base / "prepare_metadata.json"),
                    local_heatmap=str(model_output / "affordance_heatmap.npy"), rgb=args.rgb, output_dir=str(base)))
            stage = "affordance_validation"
            with timings.measure(stage, obj, region):
                validate_affordance(NS(heatmap=str(base / "affordance_heatmap.npy"),
                    target_mask=str(target_mask), other_mask=others, object=obj, region=region,
                    output=str(base / "quality_metrics.json")))
        stage, obj, region = "affordance_separation_validation", "wide_mouth_bottle", "stopper_vs_body_grasp"
        with timings.measure(stage, obj, region):
            base = root / "01_affordance" / obj
            validate_affordance_separation(NS(first_heatmap=str(base / "stopper/affordance_heatmap.npy"),
                second_heatmap=str(base / "body_grasp/affordance_heatmap.npy"),
                target_mask=str(root / "00_segmentation" / obj / "mask.png"), object=obj,
                first_region="stopper", second_region="body_grasp", top_fraction=0.15,
                max_iou=0.45, min_vertical_gap=0.12, output=str(base / "separation_metrics.json")))
    except Exception as exc:
        failure(root, stage, obj, region, exc)
        raise


def run_reconstructions(args):
    import torch
    from language_affordance_grasp.pose_refinement import load_profile, refinement_kwargs
    from language_affordance_grasp.complex_demo_export import write_json
    root = Path(args.output_dir)
    repo = Path(args.repo).resolve()
    timings = Timings(root)
    obj = ""
    stage = "sam3d_model_load"
    try:
        refinement_profile = load_profile(args.refinement_config, args.refinement_profile)
        write_json(root / "run_inputs/pose_refinement_profile.json", refinement_profile)
        sys.path.insert(0, str(repo))
        # Reuse the exact recovery/export implementation used by the legacy CLI.
        with timings.measure(stage, device=args.device):
            spec = importlib.util.spec_from_file_location("lag_sam3d_recovery", repo / "recover_glass_pose_notable_graspnet.py")
            recovery = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(recovery)
            from sam3d_objects.pipeline.glass_pose_recovery import to_single_trimesh
            if args.cached_mesh_dir:
                inference = None
            else:
                from inference import Inference
                inference = Inference(args.config, compile=False)
        rgb = recovery.load_rgb_image(args.rgb)
        depth = recovery.load_depth_image(args.depth, depth_scale=args.depth_scale)
        intrinsics = recovery.load_intrinsics(args.intrinsics)
        table = recovery.load_binary_mask(args.table_mask) if args.table_mask else None
        for obj, seed in zip(OBJECTS, (44, 43, 42)):
            output = root / "02_sam3d" / obj
            output.mkdir(parents=True, exist_ok=True)
            mask = recovery.load_binary_mask(str(root / "00_segmentation" / obj / "mask.png"))
            stage = "cached_mesh_load" if inference is None else "sam3d_inference"
            with timings.measure(stage, obj, device=args.device):
                if inference is None:
                    folder = Path(args.cached_mesh_dir)
                    candidates = [folder / f"{obj}_generator_frame.ply", folder / f"{obj}.glb",
                                  folder / f"{obj}.ply", folder / obj / "sam3d_raw_generator.glb"]
                    cached_mesh = next((p for p in candidates if p.is_file()), None)
                    if cached_mesh is None:
                        raise FileNotFoundError(f"No generator-frame cached mesh for {obj} in {folder}")
                    sam3d_output = {"glb": recovery.trimesh.load(cached_mesh, process=False)}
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
                    rgb_image=rgb, depth_image=depth, object_mask=mask, intrinsics=intrinsics,
                    sam3d_output=sam3d_output, output_dir=str(output), table_mask=table,
                    device=args.device, fill_holes=False, smooth_iters=0,
                    **refinement_kwargs(refinement_profile, obj))
            stage = "reconstruction_export"
            with timings.measure(stage, obj):
                combined = recovery.export_combined_mesh_and_point_cloud(
                    object_mesh_path=result.optimized_mesh_camera_ply,
                    table_mesh_path=result.table_mesh_camera_ply, output_dir=str(output),
                    total_point_samples=120000, table_point_ratio=0.35)
                pose_path = output / "pose_result.json"
                payload = json.loads(pose_path.read_text())
                payload.update(combined)
                payload["refinement_profile"] = refinement_profile["name"]
                payload["raw_generator_mesh"] = str(output / "sam3d_raw_generator.glb")
                payload["model_source"] = "cached_generator_mesh" if inference is None else "sam3d_inference"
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
    commands = parser.add_subparsers(dest="command", required=True)
    aff = commands.add_parser("affordance")
    sam = commands.add_parser("sam3d")
    for sub in (aff, sam):
        sub.add_argument("--repo", required=True)
        sub.add_argument("--rgb", required=True)
        sub.add_argument("--output-dir", required=True)
        sub.add_argument("--device", default="cuda")
    aff.add_argument("--checkpoint", required=True)
    aff.add_argument("--method", choices=("expanded_crop", "mask_others", "crop_mask_others"), default="mask_others")
    aff.add_argument("--other-dilation", type=int, default=12)
    for name in ("stopper", "body", "mouth", "bulb"):
        aff.add_argument(f"--{name}-instruction", required=True)
    sam.add_argument("--depth", required=True)
    sam.add_argument("--intrinsics", required=True)
    sam.add_argument("--depth-scale", type=float, default=0.001)
    sam.add_argument("--table-mask", default="")
    sam.add_argument("--config", required=True)
    sam.add_argument("--refinement-config", default=os.environ.get("LAG_POSE_REFINEMENT_CONFIG"))
    sam.add_argument("--refinement-profile", choices=["selected","legacy"],
                     default=os.environ.get("LAG_POSE_REFINEMENT_PROFILE", "selected"))
    sam.add_argument("--cached-mesh-dir", default=os.environ.get("LAG_SAM3D_CACHED_MESH_DIR"),
                     help="Reuse three fixed generator-frame meshes; skip generative model loading")
    args = parser.parse_args()
    # A resumed job may contain a failure from an older attempt. The shell must
    # preserve only a failure produced by this batch invocation.
    (Path(args.output_dir) / "failure.json").unlink(missing_ok=True)
    if args.command == "affordance":
        run_affordances(args)
    else:
        # The notebook inference helper expects this even when using an absolute interpreter.
        os.environ.setdefault("CONDA_PREFIX", sys.prefix)
        run_reconstructions(args)


if __name__ == "__main__":
    main()
