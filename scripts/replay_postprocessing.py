#!/usr/bin/env python3
"""Replay saved outputs; optionally rerun pose recovery from saved generator meshes."""

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
import uuid
import zipfile

from language_affordance_grasp.api.bundles import build_complex_bundle
from language_affordance_grasp.api.contracts import validate_complex_result
from language_affordance_grasp.config import resolved_runtime
from language_affordance_grasp.export import export_results
from language_affordance_grasp.geometry import normalize_intrinsics_file
from language_affordance_grasp.instances import region_pairs, region_argument
from language_affordance_grasp.projection import project_affordance_to_mesh
from language_affordance_grasp.utils import write_json
from language_affordance_grasp.table_reference import load_reference, parse_reference

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--destination", type=Path, required=True)
parser.add_argument("--calibration", type=Path, required=True)
parser.add_argument("--reconstruct", action="store_true")
parser.add_argument("--gpu", default="6")
parser.add_argument("--table-plane-reference", type=Path)
args = parser.parse_args()
source = args.source.resolve()
job_dir = args.destination.resolve()
job_dir.mkdir(parents=True, exist_ok=False)
out = job_dir / "output"
out.mkdir()
status = json.loads((source / "status.json").read_text())
metadata = dict(status["metadata"])
if args.table_plane_reference and not args.reconstruct:
    raise ValueError(
        "Changing the table reference requires --reconstruct; no postsolve correction is supported"
    )
reference = (
    load_reference(args.table_plane_reference)
    if args.table_plane_reference
    else parse_reference(metadata.get("table_plane_reference"))
)
if reference is not None:
    metadata["table_plane_reference"] = reference
shutil.copytree(source / "inputs", job_dir / "inputs")
mode = "cached_generator_reconstruction" if args.reconstruct else "postprocessing_only"
job_id = str(uuid.uuid4())
fields = dict(
    output_dir=str(out),
    job_id=job_id,
    capture_id=metadata["capture_id"],
    rgb=str(source / "inputs/rgb.png"),
    depth=str(source / "inputs/depth.png"),
    intrinsics=str(out / "run_inputs/intrinsics_canonical.json"),
    calibration=str(args.calibration.resolve()),
    world_ee=str(source / "inputs/T_world_ee.json"),
    depth_scale=metadata["depth_scale"],
    model_point_count=50000,
    max_region_points=4096,
    requested_objects_json=json.dumps(metadata["requested_objects"]),
    requested_affordance_regions_json=json.dumps(
        metadata["requested_affordance_regions"]
    ),
)
fields["minimum_dropper_size_ratio"] = metadata.get("minimum_dropper_size_ratio", 1.10)
if reference is not None:
    write_json(job_dir / "inputs/table_plane_reference.json", reference)
    fields["table_plane_reference"] = str(job_dir / "inputs/table_plane_reference.json")
with (out / "pipeline.log").open("w") as log, redirect_stdout(log):
    print(mode + "; saved model outputs, no new model inference")
    normalize_intrinsics_file(source / "inputs/camera.json", fields["intrinsics"])
    if args.reconstruct:
        for folder in ("00_segmentation", "01_affordance"):
            shutil.copytree(source / "output" / folder, out / folder)
        perception = source / "output/perception.json"
        if perception.is_file():
            shutil.copy2(perception, out / perception.name)
    for obj in metadata["requested_objects"]:
        for folder, filename in [
            ("00_segmentation", "mask.png"),
            ("02_sam3d", "optimized_mesh_camera.ply"),
            ("02_sam3d", "pose_result.json"),
        ]:
            destination = out / folder / obj / filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / "output" / folder / obj / filename, destination)
        fields[obj + "_mask"] = str(out / "00_segmentation" / obj / "mask.png")
        fields[obj + "_mesh"] = str(
            out / "02_sam3d" / obj / "optimized_mesh_camera.ply"
        )
        fields[obj + "_pose"] = str(out / "02_sam3d" / obj / "pose_result.json")
    if args.reconstruct:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
        from language_affordance_grasp.pipeline.reconstruction import (
            run_reconstructions,
        )

        runtime = resolved_runtime()
        run_reconstructions(
            SimpleNamespace(
                repo=runtime["models"]["sam3d_repo"],
                config=runtime["models"]["sam3d_config"],
                output_dir=str(out),
                rgb=fields["rgb"],
                depth=fields["depth"],
                intrinsics=fields["intrinsics"],
                depth_scale=fields["depth_scale"],
                device="cuda:0",
                table_mask="",
                cached_mesh_dir=str(source / "output/02_sam3d"),
                refinement_config=runtime["models"]["pose_profile"],
                refinement_profile="selected",
                requested_objects_json=fields["requested_objects_json"],
                calibration=fields["calibration"],
                world_ee=fields["world_ee"],
                table_plane_reference=fields.get("table_plane_reference"),
            )
        )
    for obj, region in region_pairs(metadata["requested_objects"]):
        name = region_argument(obj, region)
        heatmap = out / "01_affordance" / obj / region / "affordance_heatmap.npy"
        heatmap.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            source / "output/01_affordance" / obj / region / heatmap.name, heatmap
        )
        quality = (
            source / "output/01_affordance" / obj / region / "quality_metrics.json"
        )
        if quality.is_file():
            shutil.copy2(quality, heatmap.parent / quality.name)
        projected = project_affordance_to_mesh(
            heatmap,
            fields[obj + "_mesh"],
            fields["intrinsics"],
            out / "03_projection" / obj / region,
            **resolved_runtime()["projection"],
        )
        fields[name + "_heatmap"] = str(heatmap)
        fields[name + "_region"] = projected.region_npz_path
    result = export_results(SimpleNamespace(**fields))
validate_complex_result(out, result, job_id, metadata)
write_json(
    out / "job.json",
    dict(job_id=job_id, state="completed", mode=mode, metadata=metadata),
)
write_json(
    job_dir / "status.json",
    dict(job_id=job_id, state="completed", mode=mode, metadata=metadata),
)
bundle = build_complex_bundle(job_dir, "results")
with zipfile.ZipFile(bundle) as archive:
    assert archive.testzip() is None
record = dict(
    passed=True,
    mode=mode,
    gpu_used=args.reconstruct,
    gpu=args.gpu if args.reconstruct else None,
    source_job=source.name,
    objects=list(result["objects"]),
    bundle_bytes=bundle.stat().st_size,
)
all_bundle = build_complex_bundle(job_dir, "all")
with zipfile.ZipFile(all_bundle) as archive:
    assert archive.testzip() is None
    assert json.loads(archive.read("result.json")) == result
record["all_bundle"] = str(all_bundle)
write_json(job_dir / "verification.json", record)
print(json.dumps(record, indent=2))
