import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import trimesh

os.environ.setdefault("LIDRA_SKIP_INIT", "true")

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "notebook"))

from sam3d_objects.pipeline.glass_pose_recovery import (  # noqa: E402
    load_binary_mask,
    load_depth_image,
    load_intrinsics,
    load_rgb_image,
    recover_glass_pose_depth_anchor,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Recover a table-aligned glass pose and export combined camera-space tabletop+object PLY files for GraspNet.",
    )
    parser.add_argument("--rgb", default="/home/dsj/code/sam-3d-objects/fit_case_122_zhui/rgb.png", help="Path to the RGB image.")
    parser.add_argument("--depth", default="/home/dsj/code/sam-3d-objects/fit_case_122_zhui/depth.png", help="Path to the raw depth image.")
    parser.add_argument("--mask", default="/home/dsj/code/sam-3d-objects/fit_case_122_zhui/mask.png", help="Path to the glass object mask.")
    parser.add_argument(
        "--intrinsics-json",
        default="/home/dsj/code/sam-3d-objects/fit_case_122_zhui/intrinsics.json",
        help="Path to a JSON file containing K or fx/fy/cx/cy.",
    )
    parser.add_argument("--table-mask", default="/home/dsj/code/sam-3d-objects/fit_case_122_zhui/table_mask.png", help="Optional table mask. If omitted, the script estimates table regions heuristically.")
    parser.add_argument(
        "--output-dir",
        default="/home/dsj/code/sam-3d-objects/fit_case_122_zhui/depth_scale",
        help="Directory to write reconstructed meshes, overlays, pose JSON, and combined tabletop+object PLY exports.",
    )
    parser.add_argument("--sam3d-config", default="checkpoints/hf/pipeline.yaml", help="Path to the SAM3D pipeline config.")
    parser.add_argument(
        "--depth-scale",
        type=float,
        default=0.001,
        help="Multiply raw depth values by this scale. Use 0.001 for millimeter PNG depth maps.",
    )
    parser.add_argument("--device", default="cuda", help="Torch device.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for SAM3D inference.")
    parser.add_argument("--fill-holes", action="store_true", help="Fill small mesh holes before pose optimization.")
    parser.add_argument("--smooth-iters", type=int, default=0, help="Optional Taubin smoothing iterations on the SAM3D mesh.")
    parser.add_argument("--render-min-size", type=int, default=640, help="Minimum image side used during silhouette optimization.")
    parser.add_argument("--optimize-steps", type=int, default=120, help="Number of Adam steps for silhouette and table-constrained pose optimization.")
    parser.add_argument("--lr-scale", type=float, default=2e-3, help="Learning rate for log-scale optimization.")
    parser.add_argument("--lr-yaw", type=float, default=2e-3, help="Learning rate for yaw optimization.")
    parser.add_argument("--axis-method", choices=["vertex_pca", "surface_pca", "trimmed_pca", "slice_centerline", "support_plane", "consensus"],
        default=os.environ.get("LAG_POSE_AXIS_METHOD", "vertex_pca" if os.environ.get("LAG_POSE_REFINEMENT_PROFILE") == "legacy" else "slice_centerline"),
        help="One category-independent geometry-axis method for every reconstructed object.")
    legacy_direction = os.environ.get("LAG_POSE_REFINEMENT_PROFILE") == "legacy"
    parser.add_argument("--direction-search", choices=["initial_only", "optimize_both"],
        default="initial_only" if legacy_direction else "optimize_both")
    parser.add_argument("--axis-direction-policy", choices=["silhouette", "support_geometry", "audit_geometry"],
        default="silhouette" if legacy_direction else "audit_geometry")
    parser.add_argument("--direction-choice", choices=["final_iou", "validated_final_iou"],
        default="final_iou")
    parser.add_argument("--lr-tilt", type=float, default=5e-4, help="Learning rate for tilt optimization.")
    parser.add_argument("--lr-shift", type=float, default=1e-3, help="Learning rate for in-plane shift optimization.")
    parser.add_argument("--lr-lift", type=float, default=5e-4, help="Learning rate for lift optimization.")
    parser.add_argument(
        "--scale-search-steps",
        type=int,
        default=0,
        help="If positive, initialize scale with a fixed-anchor silhouette grid search before Adam.",
    )
    parser.add_argument("--scale-search-min-ratio", type=float, default=0.60)
    parser.add_argument("--scale-search-max-ratio", type=float, default=1.05)
    parser.add_argument(
        "--scale-only-steps",
        type=int,
        default=0,
        help="Freeze yaw and tangent shifts for this many initial Adam steps.",
    )
    parser.add_argument("--max-tangent-shift", type=float, default=0.05, help="Absolute depth/side tangent shift limit in meters.")
    parser.add_argument("--shift-reg-weight", type=float, default=0.03)
    parser.add_argument(
        "--shift-reg-reference",
        type=float,
        default=1.0,
        help="Normalize tangent shifts by this many meters before applying shift regularization.",
    )
    parser.add_argument("--early-stop-patience", type=int, default=40, help="Stop if best loss does not improve for this many steps.")
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-4, help="Minimum loss improvement counted as a real improvement.")
    parser.add_argument("--log-every-n-steps", type=int, default=5, help="Print optimization logs every N steps.")
    parser.add_argument(
        "--combined-point-samples",
        type=int,
        default=120000,
        help="Number of points to sample from the combined tabletop+object mesh when exporting a point-cloud-only PLY for GraspNet.",
    )
    parser.add_argument(
        "--table-point-ratio",
        type=float,
        default=0.35,
        help="Fraction of sampled combined point cloud budget reserved for the table surface.",
    )
    return parser.parse_args()


def auto_select_idle_gpu(prefer_nonzero: bool = True) -> str | None:
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return os.environ["CUDA_VISIBLE_DEVICES"]
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None

    best_index = None
    best_free = -1
    best_used = float("inf")
    rows = []
    for line in result.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        idx = parts[0]
        used = int(parts[1])
        free = int(parts[2])
        rows.append((idx, used, free))

    if prefer_nonzero:
        nonzero_rows = [row for row in rows if row[0] != "0"]
        if nonzero_rows:
            rows = nonzero_rows

    for idx, used, free in rows:
        if free > best_free or (free == best_free and used < best_used):
            best_index = idx
            best_free = free
            best_used = used
    return best_index


def load_mesh(mesh_path: str) -> trimesh.Trimesh:
    mesh_like = trimesh.load(mesh_path, process=False)
    if isinstance(mesh_like, trimesh.Scene):
        if not mesh_like.geometry:
            raise ValueError(f"No geometry found in scene: {mesh_path}")
        mesh = trimesh.util.concatenate(tuple(g.copy() for g in mesh_like.geometry.values()))
    elif isinstance(mesh_like, trimesh.Trimesh):
        mesh = mesh_like.copy()
    else:
        raise TypeError(f"Unsupported mesh type: {type(mesh_like)}")
    mesh.remove_unreferenced_vertices()
    return mesh


def export_combined_mesh_and_point_cloud(
    object_mesh_path: str,
    table_mesh_path: str,
    output_dir: str,
    total_point_samples: int = 120000,
    table_point_ratio: float = 0.35,
) -> dict:
    os.makedirs(output_dir, exist_ok=True)

    object_mesh = load_mesh(object_mesh_path)
    table_mesh = load_mesh(table_mesh_path)

    object_mesh.visual.face_colors = np.tile(np.array([[80, 180, 255, 255]], dtype=np.uint8), (len(object_mesh.faces), 1))
    table_mesh.visual.face_colors = np.tile(np.array([[180, 180, 180, 255]], dtype=np.uint8), (len(table_mesh.faces), 1))

    combined_mesh = trimesh.util.concatenate([table_mesh, object_mesh])
    combined_mesh_path = os.path.join(output_dir, "combined_table_object_camera_mesh.ply")
    combined_mesh.export(combined_mesh_path)

    table_samples = int(round(float(total_point_samples) * float(table_point_ratio)))
    table_samples = max(table_samples, max(len(table_mesh.vertices), 2048))
    object_samples = max(int(total_point_samples) - table_samples, max(len(object_mesh.vertices), 4096))

    table_points, _ = trimesh.sample.sample_surface(table_mesh, table_samples)
    object_points, _ = trimesh.sample.sample_surface(object_mesh, object_samples)
    points = np.concatenate([table_points.astype(np.float32), object_points.astype(np.float32)], axis=0)

    table_colors = np.tile(np.array([[160, 160, 160]], dtype=np.uint8), (len(table_points), 1))
    object_colors = np.tile(np.array([[80, 180, 255]], dtype=np.uint8), (len(object_points), 1))
    colors = np.concatenate([table_colors, object_colors], axis=0)

    combined_cloud = trimesh.points.PointCloud(points, colors=colors)
    combined_cloud_path = os.path.join(output_dir, "combined_table_object_camera_pointcloud.ply")
    combined_cloud.export(combined_cloud_path)

    return {
        "combined_mesh_camera_ply": combined_mesh_path,
        "combined_pointcloud_camera_ply": combined_cloud_path,
        "combined_point_count": int(len(points)),
        "table_point_count": int(len(table_points)),
        "object_point_count": int(len(object_points)),
    }


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.device == "cuda" and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        selected = auto_select_idle_gpu()
        if selected is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = selected
            print(f"[INFO] Auto-selected GPU {selected} via CUDA_VISIBLE_DEVICES")

    from inference import Inference

    rgb = load_rgb_image(args.rgb)
    depth = load_depth_image(args.depth, depth_scale=args.depth_scale)
    mask = load_binary_mask(args.mask)
    table_mask = load_binary_mask(args.table_mask) if args.table_mask else None
    intrinsics = load_intrinsics(args.intrinsics_json)

    inference = Inference(args.sam3d_config, compile=False)
    sam3d_output = inference(rgb, mask, seed=args.seed)
    if sam3d_output.get("glb") is None:
        raise RuntimeError("SAM3D did not return a mesh/glb output.")

    result = recover_glass_pose_depth_anchor(
        rgb_image=rgb,
        depth_image=depth,
        object_mask=mask,
        intrinsics=intrinsics,
        sam3d_output=sam3d_output,
        output_dir=args.output_dir,
        table_mask=table_mask,
        device=args.device,
        fill_holes=args.fill_holes,
        smooth_iters=args.smooth_iters,
        render_min_size=args.render_min_size,
        optimize_steps=args.optimize_steps,
        lr_scale=args.lr_scale,
        lr_yaw=args.lr_yaw,
        lr_tilt=args.lr_tilt,
        lr_shift=args.lr_shift,
        lr_lift=args.lr_lift,
        scale_search_steps=args.scale_search_steps,
        scale_search_min_ratio=args.scale_search_min_ratio,
        scale_search_max_ratio=args.scale_search_max_ratio,
        scale_only_steps=args.scale_only_steps,
        max_tangent_shift=args.max_tangent_shift,
        shift_reg_weight=args.shift_reg_weight,
        shift_reg_reference=args.shift_reg_reference,
        early_stop_patience=args.early_stop_patience,
        early_stop_min_delta=args.early_stop_min_delta,
        log_every_n_steps=args.log_every_n_steps,
        refinement_options={"axis_method": args.axis_method,"direction_search":args.direction_search,
            "axis_direction_policy":args.axis_direction_policy,"direction_choice":args.direction_choice},
    )

    combined = export_combined_mesh_and_point_cloud(
        object_mesh_path=result.optimized_mesh_camera_ply,
        table_mesh_path=result.table_mesh_camera_ply,
        output_dir=args.output_dir,
        total_point_samples=args.combined_point_samples,
        table_point_ratio=args.table_point_ratio,
    )

    pose_result_path = os.path.join(args.output_dir, "pose_result.json")
    with open(pose_result_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    summary.update(combined)
    with open(pose_result_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
