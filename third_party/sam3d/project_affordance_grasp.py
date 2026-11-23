import argparse
import json
import os

from sam3d_objects.pipeline.affordance_grasp import (
    GripperSpec,
    run_affordance_grasp_pipeline,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Project a 2D affordance map onto the aligned SAM3D mesh and fit parallel-jaw grasp poses.",
    )
    parser.add_argument(
        "--affordance",
        required=True,
        help="Path to the 2D affordance map. Supports .png/.jpg/.npy/.npz.",
    )
    parser.add_argument(
        "--intrinsics-json",
        required=True,
        help="Path to a JSON file containing K or fx/fy/cx/cy.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write grasp_result.json and optional visualizations.",
    )
    parser.add_argument(
        "--pose-result",
        default=None,
        help="Optional pose_result.json from recover_glass_pose.py. If provided, the script uses its optimized mesh by default.",
    )
    parser.add_argument(
        "--mesh",
        default=None,
        help="Optional mesh in camera coordinates. Overrides the mesh inferred from --pose-result.",
    )
    parser.add_argument(
        "--rgb",
        default=None,
        help="Optional RGB image used to render a 2D overlay of the best grasp.",
    )
    parser.add_argument(
        "--sample-count",
        type=int,
        default=80000,
        help="Number of surface samples used to lift 2D affordance onto the 3D mesh.",
    )
    parser.add_argument(
        "--affordance-threshold",
        type=float,
        default=0.35,
        help="Minimum normalized affordance score used to seed grasp fitting.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Number of top grasp candidates to keep in grasp_result.json.",
    )
    parser.add_argument("--min-width", type=float, default=0.005, help="Minimum allowed gripper opening in meters.")
    parser.add_argument("--max-width", type=float, default=0.090, help="Maximum allowed gripper opening in meters.")
    parser.add_argument("--finger-length", type=float, default=0.060, help="Finger length in meters.")
    parser.add_argument("--finger-thickness", type=float, default=0.008, help="Finger thickness in meters.")
    parser.add_argument("--palm-depth", type=float, default=0.040, help="Palm depth in meters.")
    parser.add_argument("--width-margin", type=float, default=0.004, help="Extra width margin added around the fitted contact span.")
    parser.add_argument(
        "--finger-span",
        type=float,
        default=None,
        help="Optional span of the finger axis support window in meters. Default is derived from object scale.",
    )
    parser.add_argument(
        "--approach-depth",
        type=float,
        default=None,
        help="Optional depth of the local object support window along the approach axis in meters.",
    )
    parser.add_argument(
        "--neighborhood-radius",
        type=float,
        default=None,
        help="Optional local radius in meters used to estimate the grasp tangent frame around each high-affordance point.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    spec = GripperSpec(
        min_width=args.min_width,
        max_width=args.max_width,
        finger_length=args.finger_length,
        finger_thickness=args.finger_thickness,
        palm_depth=args.palm_depth,
        width_margin=args.width_margin,
        finger_span=args.finger_span,
        approach_depth=args.approach_depth,
        neighborhood_radius=args.neighborhood_radius,
    )
    result = run_affordance_grasp_pipeline(
        affordance_map_path=args.affordance,
        intrinsics_path=args.intrinsics_json,
        output_dir=args.output_dir,
        pose_result_path=args.pose_result,
        mesh_path=args.mesh,
        rgb_path=args.rgb,
        gripper_spec=spec,
        sample_count=args.sample_count,
        affordance_threshold=args.affordance_threshold,
        top_k=args.top_k,
    )
    print(json.dumps(result, default=lambda obj: obj.__dict__, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
