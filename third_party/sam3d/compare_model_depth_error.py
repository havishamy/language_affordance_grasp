#!/usr/bin/env python3
'''
有depth真值，比如广口瓶塞是橡胶非透明，可以获得顶部的真实深度。所以可以用看来当作真值比较模型重建和模型恢复的误差，我可以对它做变化来和建模好的点云模型进行融合和对比。
具体的命令python compare_model_depth_error.py 修改参数DEFAULT_CASE_DIR = Path("/home/dsj/code/sam-3d-objects/fit_case_122")选择要融合比较的fit_case即可
范例结果/home/dsj/code/sam-3d-objects/fit_case_122/depth_scale/model_depth_error
'''

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

try:
    import open3d as o3d
except ModuleNotFoundError:
    o3d = None


DEFAULT_CASE_DIR = Path("/home/dsj/code/sam-3d-objects/fit_case5")
DEFAULT_DEPTH_SCALE_DIR = DEFAULT_CASE_DIR / "depth_scale"

DEPTH_COLOR = np.array([60, 170, 255], dtype=np.uint8)
MODEL_COLOR = np.array([255, 120, 60], dtype=np.uint8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare SAM3D camera-space model with object points backprojected from real depth+mask."
    )
    parser.add_argument("--case-dir", type=Path, default=DEFAULT_CASE_DIR)
    parser.add_argument("--depth-scale-dir", type=Path, default=DEFAULT_DEPTH_SCALE_DIR)
    parser.add_argument("--depth", type=Path, default=None)
    parser.add_argument("--mask", type=Path, default=None)
    parser.add_argument("--intrinsics-json", type=Path, default=None)
    parser.add_argument("--pose-json", type=Path, default=None)
    parser.add_argument("--model-mesh", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--depth-scale", type=float, default=0.001)
    parser.add_argument("--model-samples", type=int, default=80000)
    parser.add_argument("--max-depth-points", type=int, default=120000)
    parser.add_argument("--error-clip", type=float, default=0.02, help="Distance in meters mapped to red.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--icp", action="store_true", help="Optionally refine model-to-depth rigid alignment before measuring.")
    parser.add_argument("--icp-threshold", type=float, default=0.02)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--point-size", type=float, default=2.0)
    return parser.parse_args()


def resolve_paths(args: argparse.Namespace) -> argparse.Namespace:
    args.depth = args.depth or args.case_dir / "depth.png"
    args.mask = args.mask or args.case_dir / "mask.png"
    args.intrinsics_json = args.intrinsics_json or args.case_dir / "intrinsics.json"
    args.pose_json = args.pose_json or args.depth_scale_dir / "pose_result.json"
    args.output_dir = args.output_dir or args.depth_scale_dir / "model_depth_error"
    if args.model_mesh is None:
        with open(args.pose_json, "r", encoding="utf-8") as f:
            pose = json.load(f)
        args.model_mesh = Path(pose.get("optimized_mesh_camera_ply", args.depth_scale_dir / "optimized_mesh_camera.ply"))
    return args


def load_intrinsics(path: Path) -> np.ndarray:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "K" in data:
        K = np.asarray(data["K"], dtype=np.float64)
    elif "intrinsics" in data:
        K = np.asarray(data["intrinsics"], dtype=np.float64)
    else:
        fx = float(data["fx"])
        fy = float(data.get("fy", fx))
        cx = float(data["cx"])
        cy = float(data["cy"])
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    if K.shape != (3, 3):
        raise ValueError(f"Expected 3x3 intrinsics, got {K.shape}: {path}")
    return K


def load_mask(path: Path) -> np.ndarray:
    mask = np.asarray(Image.open(path))
    if mask.ndim == 3:
        mask = mask[..., -1]
    return mask > 0


def backproject_masked_depth(depth_path: Path, mask_path: Path, intrinsics: np.ndarray, depth_scale: float) -> np.ndarray:
    depth = np.asarray(Image.open(depth_path)).astype(np.float64) * float(depth_scale)
    mask = load_mask(mask_path)
    if mask.shape != depth.shape:
        raise ValueError(f"mask shape {mask.shape} does not match depth shape {depth.shape}")

    height, width = depth.shape
    ys, xs = np.indices((height, width), dtype=np.float64)
    fx = float(intrinsics[0, 0])
    fy = float(intrinsics[1, 1])
    cx = float(intrinsics[0, 2])
    cy = float(intrinsics[1, 2])

    valid = mask & np.isfinite(depth) & (depth > 0.0)
    z = depth[valid]
    x = -((xs[valid] - cx) / fx) * z
    y = -((ys[valid] - cy) / fy) * z
    return np.stack([x, y, z], axis=1).astype(np.float32)


def sample_points(points: np.ndarray, max_points: int, rng: np.random.Generator) -> np.ndarray:
    if max_points <= 0 or len(points) <= max_points:
        return points
    indices = rng.choice(len(points), size=max_points, replace=False)
    return points[indices]


def load_model_points(mesh_path: Path, sample_count: int, rng: np.random.Generator) -> np.ndarray:
    loaded = trimesh.load(mesh_path, process=False)
    if isinstance(loaded, trimesh.Scene):
        geometries = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geometries:
            raise ValueError(f"No mesh geometry found: {mesh_path}")
        mesh = trimesh.util.concatenate(geometries)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    elif isinstance(loaded, trimesh.points.PointCloud):
        return sample_points(np.asarray(loaded.vertices, dtype=np.float32), sample_count, rng)
    else:
        raise TypeError(f"Unsupported model geometry type {type(loaded)} from {mesh_path}")

    mesh.remove_unreferenced_vertices()
    if len(mesh.faces) == 0:
        return sample_points(np.asarray(mesh.vertices, dtype=np.float32), sample_count, rng)
    points, _ = trimesh.sample.sample_surface(mesh, sample_count)
    return points.astype(np.float32)


def run_icp(source_points: np.ndarray, target_points: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    if o3d is None:
        raise ModuleNotFoundError("open3d is required for --icp")
    source = o3d.geometry.PointCloud()
    target = o3d.geometry.PointCloud()
    source.points = o3d.utility.Vector3dVector(source_points.astype(np.float64))
    target.points = o3d.utility.Vector3dVector(target_points.astype(np.float64))
    result = o3d.pipelines.registration.registration_icp(
        source,
        target,
        threshold,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
    )
    transform = np.asarray(result.transformation, dtype=np.float64)
    homogeneous = np.concatenate([source_points.astype(np.float64), np.ones((len(source_points), 1))], axis=1)
    aligned = (homogeneous @ transform.T)[:, :3].astype(np.float32)
    return aligned, transform


def distances_to_nearest(source_points: np.ndarray, target_points: np.ndarray) -> np.ndarray:
    tree = cKDTree(target_points.astype(np.float64))
    distances, _ = tree.query(source_points.astype(np.float64), k=1, workers=-1)
    return distances.astype(np.float32)


def error_colors(distances: np.ndarray, clip: float) -> np.ndarray:
    t = np.clip(distances / max(float(clip), 1e-8), 0.0, 1.0)
    colors = np.zeros((len(distances), 3), dtype=np.uint8)
    low = t <= 0.5
    colors[low, 0] = np.round(510.0 * t[low]).astype(np.uint8)
    colors[low, 1] = 255
    colors[low, 2] = 0
    high = ~low
    colors[high, 0] = 255
    colors[high, 1] = np.round(255.0 * (1.0 - 2.0 * (t[high] - 0.5))).astype(np.uint8)
    colors[high, 2] = 0
    return colors


def export_cloud(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    trimesh.points.PointCloud(points.astype(np.float32), colors=colors).export(path)


def summarize(distances: np.ndarray) -> dict:
    return {
        "mean_m": float(np.mean(distances)),
        "median_m": float(np.median(distances)),
        "rmse_m": float(np.sqrt(np.mean(np.square(distances)))),
        "p90_m": float(np.percentile(distances, 90)),
        "p95_m": float(np.percentile(distances, 95)),
        "p99_m": float(np.percentile(distances, 99)),
        "max_m": float(np.max(distances)),
    }


def show_open3d(points: np.ndarray, colors: np.ndarray, point_size: float) -> None:
    if o3d is None:
        trimesh.Scene(trimesh.points.PointCloud(points, colors=colors)).show()
        return
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    cloud.colors = o3d.utility.Vector3dVector(colors[:, :3].astype(np.float64) / 255.0)
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="SAM3D vs Real Depth Error", width=1280, height=900)
    option = vis.get_render_option()
    option.point_size = point_size
    option.background_color = np.array([0.03, 0.03, 0.03])
    vis.add_geometry(cloud)
    vis.run()
    vis.destroy_window()


def main() -> None:
    args = resolve_paths(parse_args())
    rng = np.random.default_rng(args.seed)

    intrinsics = load_intrinsics(args.intrinsics_json)
    depth_points = backproject_masked_depth(args.depth, args.mask, intrinsics, args.depth_scale)
    depth_points = sample_points(depth_points, args.max_depth_points, rng)
    model_points = load_model_points(args.model_mesh, args.model_samples, rng)

    icp_transform = np.eye(4, dtype=np.float64)
    if args.icp:
        model_points, icp_transform = run_icp(model_points, depth_points, args.icp_threshold)

    model_to_depth = distances_to_nearest(model_points, depth_points)
    depth_to_model = distances_to_nearest(depth_points, model_points)

    depth_colors = np.tile(DEPTH_COLOR, (len(depth_points), 1))
    model_error_colors = error_colors(model_to_depth, args.error_clip)
    depth_error_colors = error_colors(depth_to_model, args.error_clip)
    model_solid_colors = np.tile(MODEL_COLOR, (len(model_points), 1))

    fused_points = np.concatenate([depth_points, model_points], axis=0)
    fused_colors = np.concatenate([depth_colors, model_error_colors], axis=0)
    solid_fused_colors = np.concatenate([depth_colors, model_solid_colors], axis=0)

    fused_error_path = args.output_dir / "depth_truth_and_model_error_colored.ply"
    fused_solid_path = args.output_dir / "depth_truth_and_model_solid_colors.ply"
    depth_error_path = args.output_dir / "depth_points_error_to_model.ply"
    model_error_path = args.output_dir / "model_points_error_to_depth.ply"
    metrics_path = args.output_dir / "model_depth_error_metrics.json"

    export_cloud(fused_error_path, fused_points, fused_colors)
    export_cloud(fused_solid_path, fused_points, solid_fused_colors)
    export_cloud(depth_error_path, depth_points, depth_error_colors)
    export_cloud(model_error_path, model_points, model_error_colors)

    metrics = {
        "depth_points_camera_convention": "SAM3D/glass_pose camera: x=-(u-cx)/fx*z, y=-(v-cy)/fy*z, z=depth",
        "raw_pointcloud_ply_note": "fit_case_122/pointcloud.ply is OpenCV-style from depth; flip x,y to compare with optimized_mesh_camera.ply.",
        "depth_path": str(args.depth),
        "mask_path": str(args.mask),
        "intrinsics_json": str(args.intrinsics_json),
        "model_mesh": str(args.model_mesh),
        "depth_point_count": int(len(depth_points)),
        "model_sample_count": int(len(model_points)),
        "error_clip_m": float(args.error_clip),
        "icp_enabled": bool(args.icp),
        "icp_transform_row_major_model_to_depth": icp_transform.tolist(),
        "model_to_depth": summarize(model_to_depth),
        "depth_to_model": summarize(depth_to_model),
        "symmetric_chamfer_mean_m": float(0.5 * (np.mean(model_to_depth) + np.mean(depth_to_model))),
        "outputs": {
            "fused_error_colored_ply": str(fused_error_path),
            "fused_solid_colors_ply": str(fused_solid_path),
            "depth_points_error_to_model_ply": str(depth_error_path),
            "model_points_error_to_depth_ply": str(model_error_path),
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    if args.show:
        show_open3d(fused_points, fused_colors, args.point_size)


if __name__ == "__main__":
    main()
