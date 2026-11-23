import argparse
import json
import os

import numpy as np

from sam3d_objects.pipeline.affordance_age import (
    GripperModel,
    PlaneConstraint,
    run_affordance_age_pipeline,
)


def parse_vec3(value: str) -> np.ndarray:
    parts = [float(item.strip()) for item in value.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Expected three comma-separated floats.")
    return np.asarray(parts, dtype=np.float64)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the mesh-based AGE pipeline: aligned 3D mesh + 2D affordance -> 3D affordance cluster -> superquadric -> gripper pose.",
    )
    parser.add_argument("--affordance", required=True, help="Path to the 2D affordance map. Supports .png/.jpg/.npy/.npz.")
    parser.add_argument("--intrinsics-json", required=True, help="Path to the camera intrinsics JSON.")
    parser.add_argument("--output-dir", required=True, help="Directory to write AGE results and visualizations.")
    parser.add_argument("--pose-result", default=None, help="Optional pose_result.json from recover_glass_pose.py.")
    parser.add_argument("--mesh", default=None, help="Optional aligned mesh in camera coordinates. Overrides mesh inferred from --pose-result.")
    parser.add_argument("--rgb", default=None, help="Optional RGB image path for projected grasp overlay.")
    parser.add_argument("--sample-count", type=int, default=80000, help="Number of visible surface samples from the aligned mesh.")
    parser.add_argument("--affordance-threshold", type=float, default=0.2, help="Minimum affordance score kept on sampled visible mesh points.")
    parser.add_argument("--voxel-size", type=float, default=0.005, help="Voxel size in meters for weighted downsampling.")
    parser.add_argument("--dbscan-eps", type=float, default=0.02, help="DBSCAN radius in meters.")
    parser.add_argument("--dbscan-min-samples", type=int, default=10, help="DBSCAN min_samples.")
    parser.add_argument("--max-projected-points", type=int, default=20000, help="Optional cap on lifted high-affordance mesh samples.")
    parser.add_argument(
        "--ellipsoid-radii",
        type=parse_vec3,
        default=np.asarray([0.045, 0.018, 0.035], dtype=np.float64),
        help="Gripper ellipsoid radii in meters: rx,ry,rz.",
    )
    parser.add_argument("--workspace-min", type=parse_vec3, default=None, help="Optional workspace lower bound x,y,z.")
    parser.add_argument("--workspace-max", type=parse_vec3, default=None, help="Optional workspace upper bound x,y,z.")
    parser.add_argument("--plane-normal", type=parse_vec3, default=None, help="Optional support plane normal in camera frame.")
    parser.add_argument("--plane-offset", type=float, default=None, help="Optional support plane offset in camera frame.")
    parser.add_argument("--safety-margin", type=float, default=0.01, help="Safety margin above support plane.")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    support_plane = None
    if args.plane_normal is not None and args.plane_offset is not None:
        support_plane = PlaneConstraint(
            normal=args.plane_normal,
            offset=float(args.plane_offset),
            safety_margin=float(args.safety_margin),
        )

    gripper = GripperModel(
        ellipsoid_radii=args.ellipsoid_radii,
        workspace_min=args.workspace_min,
        workspace_max=args.workspace_max,
        support_plane=support_plane,
    )

    result = run_affordance_age_pipeline(
        affordance_map_path=args.affordance,
        intrinsics_path=args.intrinsics_json,
        output_dir=args.output_dir,
        pose_result_path=args.pose_result,
        mesh_path=args.mesh,
        rgb_path=args.rgb,
        sample_count=args.sample_count,
        affordance_threshold=args.affordance_threshold,
        voxel_size=args.voxel_size,
        dbscan_eps=args.dbscan_eps,
        dbscan_min_samples=args.dbscan_min_samples,
        max_projected_points=args.max_projected_points,
        gripper_model=gripper,
    )
    print(
        json.dumps(
            result,
            default=lambda obj: obj.tolist() if hasattr(obj, "tolist") else obj.__dict__,
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
