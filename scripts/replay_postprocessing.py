#!/usr/bin/env python3
"""CPU-only check of projection, world export and bundle using saved model outputs."""
import argparse
from contextlib import redirect_stdout
import json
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
from language_affordance_grasp.pipeline.runner import REGIONS
from language_affordance_grasp.projection import project_affordance_to_mesh
from language_affordance_grasp.utils import write_json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--destination", type=Path, required=True)
parser.add_argument("--calibration", type=Path, required=True)
args = parser.parse_args()
source = args.source.resolve()
job_dir = args.destination.resolve()
job_dir.mkdir(parents=True, exist_ok=False)
out = job_dir / "output"
out.mkdir()
status = json.loads((source / "status.json").read_text())
metadata = status["metadata"]
job_id = str(uuid.uuid4())
fields = dict(output_dir=str(out), job_id=job_id, capture_id=metadata["capture_id"],
              rgb=str(source / "inputs/rgb.png"), depth=str(source / "inputs/depth.png"),
              intrinsics=str(out / "run_inputs/intrinsics_canonical.json"),
              calibration=str(args.calibration.resolve()), world_ee=str(source / "inputs/T_world_ee.json"),
              depth_scale=metadata["depth_scale"], model_point_count=50000, max_region_points=4096,
              requested_objects_json=json.dumps(metadata["requested_objects"]),
              requested_affordance_regions_json=json.dumps(metadata["requested_affordance_regions"]))
with (out / "pipeline.log").open("w") as log, redirect_stdout(log):
    print("CPU-only postprocessing replay; saved model outputs, no new model inference")
    normalize_intrinsics_file(source / "inputs/camera.json", fields["intrinsics"])
    for obj in metadata["requested_objects"]:
        for folder, filename in [("00_segmentation", "mask.png"),
                                 ("02_sam3d", "optimized_mesh_camera.ply"), ("02_sam3d", "pose_result.json")]:
            destination = out / folder / obj / filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / "output" / folder / obj / filename, destination)
        fields[obj + "_mask"] = str(out / "00_segmentation" / obj / "mask.png")
        fields[obj + "_mesh"] = str(out / "02_sam3d" / obj / "optimized_mesh_camera.ply")
        fields[obj + "_pose"] = str(out / "02_sam3d" / obj / "pose_result.json")
    for name, (obj, region) in zip(("stopper", "body_grasp", "beaker_mouth", "bulb"), REGIONS):
        heatmap = out / "01_affordance" / obj / region / "affordance_heatmap.npy"
        heatmap.parent.mkdir(parents=True)
        shutil.copy2(source / "output/01_affordance" / obj / region / heatmap.name, heatmap)
        projected = project_affordance_to_mesh(heatmap, fields[obj + "_mesh"], fields["intrinsics"],
                                                out / "03_projection" / obj / region,
                                                **resolved_runtime()["projection"])
        fields[name + "_heatmap"] = str(heatmap)
        fields[name + "_region"] = projected.region_npz_path
    result = export_results(SimpleNamespace(**fields))
validate_complex_result(out, result, job_id, metadata)
write_json(out / "job.json", dict(job_id=job_id, state="completed", mode="postprocessing_only"))
bundle = build_complex_bundle(job_dir, "results")
with zipfile.ZipFile(bundle) as archive:
    assert archive.testzip() is None
record = dict(passed=True, mode="postprocessing_only", gpu_used=False, source_job=source.name,
              objects=list(result["objects"]), bundle_bytes=bundle.stat().st_size)
write_json(job_dir / "verification.json", record)
print(json.dumps(record, indent=2))
