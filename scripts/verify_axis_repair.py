#!/usr/bin/env python3
"""Audit saved meshes and optionally rerun pose recovery, without neural inference."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import trimesh

from language_affordance_grasp.config import PROJECT_ROOT
from language_affordance_grasp.pose.axes import estimate_geometry_axis
from language_affordance_grasp.utils import write_json


def angle(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(
        np.degrees(
            np.arccos(
                np.clip(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)), 0, 1)
            )
        )
    )


def audit(source):
    rows = []
    for path in sorted((source / "output/models").glob("*_canonical.ply")):
        mesh = trimesh.load(path, process=False)
        old = estimate_geometry_axis(mesh.vertices, mesh.faces, "slice_centerline")
        new = estimate_geometry_axis(mesh.vertices, mesh.faces, "support_centerline")
        support = new["diagnostics"]["support_planes"].get("selected_plane")
        row = dict(
            object=path.stem.removesuffix("_canonical"),
            axis_change_deg=angle(old["direction"], new["direction"]),
            old=old,
            new=new,
        )
        if support:
            row["old_support_angle_deg"] = angle(old["direction"], support["axis"])
            row["new_support_angle_deg"] = angle(new["direction"], support["axis"])
        rows.append(row)
    return rows


def replay(source, destination, device):
    import torch
    from loguru import logger
    from language_affordance_grasp.pose import recovery
    from language_affordance_grasp.pose.refinement import (
        load_profile,
        refinement_kwargs,
    )
    from language_affordance_grasp.export import quaternion_wxyz_to_matrix

    torch.set_num_threads(2)
    logger.remove()
    logger.add(str(destination / "pose_replay.log"))
    mesh = trimesh.load(source / "output/models/beaker_canonical.ply", process=False)
    # Saved canonical mesh is already cleaned and in the solver's local frame.
    # Convert back to generator coordinates for the unchanged recovery API.
    mesh.vertices = np.asarray(mesh.vertices) @ recovery.LOCAL_TO_PYTORCH3D.T
    rgb = recovery.load_rgb_image(str(source / "inputs/rgb.png"))
    status = json.loads((source / "status.json").read_text())
    depth = recovery.load_depth_image(
        str(source / "inputs/depth.png"), status["metadata"]["depth_scale"]
    )
    intrinsics = recovery.load_intrinsics(
        str(source / "output/run_inputs/intrinsics_canonical.json")
    )
    mask = recovery.load_binary_mask(
        str(source / "output/00_segmentation/beaker/mask.png")
    )
    parameters = refinement_kwargs(load_profile(), "beaker")
    results = {}
    for label, method in (("old", "slice_centerline"), ("new", "support_centerline")):
        kwargs = copy.deepcopy(parameters)
        kwargs["refinement_options"]["axis_method"] = method
        kwargs["refinement_options"]["direction_choice"] = (
            "final_iou" if label == "old" else "support_tiebreak"
        )
        # Paired comparisons use identical table-fitting randomness too.
        recovery.o3d.utility.random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        output = destination / label
        recovery.recover_glass_pose_depth_anchor(
            rgb_image=rgb,
            depth_image=depth,
            object_mask=mask,
            intrinsics=intrinsics,
            sam3d_output={"glb": mesh},
            output_dir=str(output),
            device=device,
            fill_holes=False,
            smooth_iters=0,
            **kwargs,
        )
        pose = json.loads((output / "pose_result.json").read_text())
        result = dict(
            fullres_iou=pose["post_optimization_direction_comparison"][
                "chosen_final_fullres_iou"
            ],
            effective_axis_method=pose["axis_estimation"]["effective_method"],
            selection_reason=pose["axis_estimation"]["diagnostics"].get(
                "selection_reason"
            ),
            orientation_validation=pose.get("orientation_validation"),
            overlay=str(output / "overlay.png"),
        )
        if method == "support_centerline":
            plane = pose["axis_estimation"]["diagnostics"]["support_planes"].get(
                "selected_plane"
            )
            if plane:
                rotation = quaternion_wxyz_to_matrix(pose["rotation_quaternion_wxyz"])
                result["cup_bottom_vs_table_angle_deg"] = angle(
                    rotation @ np.array(plane["axis"]), pose["plane_normal_pytorch3d"]
                )
        results[label] = result
    original = json.loads((source / "output/result.json").read_text())
    transform = np.array(original["coordinate_conventions"]["T_world_from_sam3d"])
    fixed = trimesh.load(destination / "new/optimized_mesh_camera.ply", process=False)
    fixed.apply_transform(transform)
    fixed.visual.face_colors = [70, 220, 120, 255]
    fixed.export(destination / "new/beaker_world_mesh.glb")
    scene = [fixed]
    for name, obj in original["objects"].items():
        if name != "beaker":
            scene.append(
                trimesh.load(
                    source / "output" / obj["model_mesh_world_artifact"], process=False
                )
            )
    trimesh.util.concatenate(scene).export(destination / "scene_world.glb")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, action="append")
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    sources = args.source
    if not sources:
        sources = list((PROJECT_ROOT / "runs/complex_demo_jobs").glob("*"))
        sources += list((PROJECT_ROOT / "runs/verification").glob("*/jobs/*"))
    sources = [s.resolve() for s in sources if (s / "output/result.json").is_file()]
    args.destination.mkdir(parents=True, exist_ok=True)
    record = dict(
        mode="saved_mesh_pose_replay_no_neural_inference"
        if args.replay
        else "saved_mesh_axis_audit",
        device=args.device,
        jobs={},
    )
    for source in sources:
        destination = args.destination / source.name
        destination.mkdir(exist_ok=True)
        rows = audit(source)
        item = dict(source=str(source), axes=rows)
        write_json(destination / "axis_audit.json", item)
        if args.replay:
            item["pose_replay"] = replay(source, destination, args.device)
        record["jobs"][source.name] = item
        write_json(args.destination / "verification.json", record)
        print(
            json.dumps(
                dict(
                    job=source.name,
                    changes={r["object"]: r["axis_change_deg"] for r in rows},
                    pose_replay=item.get("pose_replay"),
                ),
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
