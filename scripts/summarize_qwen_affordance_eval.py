"""Summarize saved feasibility experiments without running any models."""
import json
from pathlib import Path
import statistics

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/qwen_affordance_eval_20261117"


def main():
    summary = {"model": "Qwen/Qwen3-VL-8B-Instruct",
        "revision": json.loads((RUN / "model_download.json").read_text())["revision"],
        "experiments": {}, "replacement_gate_passed": False,
        "reasons": ["duplicate wide_mouth_bottle/dropper instance", "two BF16 body-region refusals",
                    "beaker lip masks fill opening/include wall", "two empty projections after instance confusion"],
        "pixel_ground_truth_available": False, "production_pipeline_modified_by_this_experiment": False}
    for name in ("nf4", "bf16", "sam_instances_bf16"):
        directory = RUN / name / "grounding"
        rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(directory.glob("*/*/prediction.json"))]
        valid = [p for p in rows if p.get("parsed", {}).get("found") and not p.get("parse_error")]
        runtime = json.loads((directory / "runtime.json").read_text())
        times = [p["inference_seconds"] for p in valid]
        summary["experiments"][name] = {
            "queries": len(rows), "found_true": len(valid), "found_false": len(rows) - len(valid),
            "schema_normalizations": sum(bool(p.get("original_parse_error") or p.get("parsed", {}).get("schema_normalization")) for p in rows),
            "found_true_latency_seconds": {"min": min(times), "median": statistics.median(times), "max": max(times)},
            "load_seconds": runtime["load_seconds"],
            "peak_allocated_gib": max(p["peak_allocated_bytes"] for p in rows) / 1024**3,
            "peak_reserved_gib": max(p["peak_reserved_bytes"] for p in rows) / 1024**3,
            "gpu": runtime["gpu"], "device_map": runtime["device_map"],
            "not_found": [{"sample": p["sample"], "part": p["part"]} for p in rows if not p.get("parsed", {}).get("found")]}
    original = json.loads((RUN / "sam_instances_bf16/manifest_before_sam.json").read_text(encoding="utf-8"))
    collisions = []
    for sample in original["samples"]:
        names = ["wide_mouth_bottle", "beaker", "dropper"]
        masks = {n: np.asarray(Image.open(RUN / "sam_instances_bf16/objects" / sample["id"] /
            f"{n}.instance/mask_box_points_raw.png").convert("L")) > 0 for n in names}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                iou = float((masks[a] & masks[b]).sum() / max(int((masks[a] | masks[b]).sum()), 1))
                if iou > .5:
                    collisions.append({"sample": sample["id"], "objects": [a, b], "mask_iou": iou})
    summary["instance_collisions"] = collisions
    projection = json.loads((RUN / "compatibility_projection_summary.json").read_text(encoding="utf-8"))
    summary["reused_mesh_projection"] = {}
    for name in summary["experiments"]:
        rows = [r for r in projection["rows"] if r["variant"] == name]
        projected = [r for r in rows if "no_expansion" in r]
        summary["reused_mesh_projection"][name] = {
            "attempted": len(projected), "nonempty": sum(r["no_expansion"]["active_count"] > 0 for r in projected),
            "empty": [{"sample": r["sample"], "part": r["part"]} for r in projected if r["no_expansion"]["active_count"] == 0],
            "accepted_exploratory_edge_rim_fits": sum(r.get("rim_geometry_exploration", {}).get("accepted_edge_fit", False) for r in rows)}
    output = RUN / "experiment_summary.json"
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
