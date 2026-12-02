"""CPU checks on saved outputs; compatibility projections reuse OLD meshes.

No new SAM3D reconstruction or measured 3D ground truth is implied by this test.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from language_affordance_grasp.projection import project_affordance_to_mesh


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def edge_supported_rim(prediction, destination):
    """Explore edge-supported ellipses; do not silently accept weak fits."""
    rgb = np.asarray(Image.open(prediction["image"]).convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=2., tileGridSize=(4, 4)).apply(gray)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 25, 60)
    x1, y1, x2, y2 = prediction["bbox_crop_xyxy"]
    bw, bh = x2 - x1, y2 - y1
    region = np.zeros_like(edges)
    left, top = max(0, int(x1 - .1 * bw)), max(0, int(y1 - .1 * bh))
    right, bottom = min(gray.shape[1], int(x2 + .1 * bw)), min(gray.shape[0], int(y2 + .1 * bh))
    region[top:bottom, left:right] = edges[top:bottom, left:right]
    distance = cv2.distanceTransform((region == 0).astype(np.uint8), cv2.DIST_L2, 5)
    contours, _ = cv2.findContours(region, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    candidates = []
    for contour in contours:
        if len(contour) < 20:
            continue
        ellipse = cv2.fitEllipseAMS(contour)
        (cx, cy), (da, db), angle = ellipse
        if not (np.isfinite([cx, cy, da, db, angle]).all() and da > 0 and db > 0):
            continue
        samples = cv2.ellipse2Poly((int(round(cx)), int(round(cy))),
            (max(1, int(round(da / 2))), max(1, int(round(db / 2)))), int(round(angle)), 0, 360, 3)
        extent_w = int(samples[:, 0].max() - samples[:, 0].min())
        extent_h = int(samples[:, 1].max() - samples[:, 1].min())
        if not (.55 * bw <= extent_w <= 1.25 * bw and .4 * bh <= extent_h <= 1.25 * bh
                and x1 <= cx <= x2 and y1 <= cy <= y2):
            continue
        valid = (samples[:, 0] >= 0) & (samples[:, 0] < gray.shape[1]) & (samples[:, 1] >= 0) & (samples[:, 1] < gray.shape[0])
        if valid.mean() < .98:
            continue
        support = distance[samples[valid, 1], samples[valid, 0]]
        coverage = float((support <= 2).mean())
        centered = float(np.linalg.norm([(cx - (x1 + x2) / 2) / bw, (cy - (y1 + y2) / 2) / bh]))
        candidates.append({"ellipse": [[float(cx), float(cy)], [float(da), float(db)], float(angle)],
                           "edge_coverage_within_2px": coverage,
                           "mean_edge_distance_px": float(support.mean()), "center_shift_relative": centered,
                           "score": coverage - .15 * centered})
    candidates.sort(key=lambda x: x["score"], reverse=True)
    result = {"source": "Qwen-localized ROI plus image-edge ellipse fitting, NOT a Qwen/SAM segmentation",
              "candidates": candidates[:5], "accepted_edge_fit": bool(candidates and candidates[0]["edge_coverage_within_2px"] >= .7)}
    display = rgb.copy()
    mask = np.zeros(gray.shape, np.uint8)
    if result["accepted_edge_fit"]:
        candidate = candidates[0]
        center, axes, angle = candidate["ellipse"]
        cv2.ellipse(mask, (tuple(center), tuple(axes), angle), 255, 2)
        display[mask > 0] = (display[mask > 0] * .3 + np.asarray([255, 200, 0]) * .7).astype(np.uint8)
        Image.fromarray(mask).save(destination / "rim_edge_estimate_crop.png")
        x0, y0, xx, yy = prediction["crop_xyxy"]
        original = Image.open(ROOT / "runs/complex_demo_jobs" / prediction["sample"] / "inputs/rgb.png")
        full = np.zeros((original.height, original.width), np.float32)
        full[y0:yy, x0:xx] = (mask > 0).astype(np.float32)
        np.save(destination / "rim_edge_estimate_heatmap.npy", full)
    Image.fromarray(region).save(destination / "rim_edges_crop.png")
    Image.fromarray(display).save(destination / "rim_fit_overlay_crop.png")
    write(destination / "rim_fit_diagnostics.json", result)
    return result


def evaluate(run, do_project):
    rows = []
    for variant in ("nf4", "bf16", "sam_instances_bf16"):
        source = run / variant / "grounding"
        if not source.exists():
            continue
        for prediction_path in sorted(source.glob("*/*/prediction.json")):
            prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
            obj, part = prediction["part"].split(".")
            row = {"variant": variant, "sample": prediction["sample"], "part": prediction["part"],
                   "found": bool(prediction.get("parsed", {}).get("found")),
                   "parse_error": prediction.get("parse_error")}
            rows.append(row)
            heatmap = prediction_path.parent / "affordance_heatmap.npy"
            if not heatmap.exists():
                row["projection_skipped"] = "No valid part mask"
                continue
            if part == "mouth":
                row["rim_geometry_exploration"] = edge_supported_rim(prediction, prediction_path.parent)
            job = ROOT / "runs/complex_demo_jobs" / prediction["sample"] / "output"
            mesh = job / "02_sam3d" / obj / "optimized_mesh_camera.ply"
            intrinsics = job / "run_inputs/intrinsics_canonical.json"
            if not do_project:
                continue
            if not mesh.exists() or not intrinsics.exists():
                row["projection_skipped"] = "No saved mesh/intrinsics; no new reconstruction attempted"
                continue
            destination = run / "reused_mesh_projection" / variant / prediction["sample"] / prediction["part"]
            for radius in (0., .01):
                suffix = "no_expansion" if radius == 0 else "expansion_1cm"
                target = destination / suffix
                cached = target / "workspace_3d.json"
                if cached.exists() and (target / "affordance_region_camera.npz").exists():
                    data = json.loads(cached.read_text(encoding="utf-8"))
                else:
                    np.random.seed(42)
                    result = project_affordance_to_mesh(heatmap, mesh, intrinsics, target,
                        sample_count=80000, threshold_min=.35, threshold_quantile=.85,
                        expansion_radius=radius)
                    data = asdict(result)
                points = np.load(data["region_npz_path"])["points"]
                data["finite_points"] = bool(np.isfinite(points).all())
                final = job / "result.json"
                if len(points) and final.exists():
                    exported = json.loads(final.read_text(encoding="utf-8"))
                    transform = np.asarray(exported["coordinate_conventions"]["T_world_from_sam3d"])
                    world = points @ transform[:3, :3].T + transform[:3, 3]
                    data["world_center_m"] = world.mean(0).tolist()
                    data["world_height_p95_minus_p05_m"] = float(np.quantile(world[:, 2], .95) - np.quantile(world[:, 2], .05))
                row[suffix] = data
            print(json.dumps({"variant": variant, "sample": prediction['sample'][:8], "part": prediction['part'],
                "active_points": row['no_expansion']['active_count']}, ensure_ascii=False), flush=True)
            write(run / "compatibility_projection_progress.json", {"rows": rows})
    write(run / "compatibility_projection_summary.json", {
        "scope": "Reused historical YOLO-conditioned SAM3D meshes; finite/nonempty outputs test compatibility, not geometric accuracy or new-SAM end-to-end reconstruction.",
        "pixel_ground_truth_available": False, "rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/qwen_affordance_eval_20261117")
    parser.add_argument("--project", action="store_true")
    args = parser.parse_args()
    evaluate(args.run, args.project)
