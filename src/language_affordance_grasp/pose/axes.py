"""Category-free axis lines from a triangle surface or an unorganized point cloud.

An axis is an undirected line (origin and unit direction), not necessarily a
unique physical symmetry axis. No object name or class enters these functions.
"""

from __future__ import annotations

import numpy as np

METHODS = (
    "vertex_pca",
    "surface_pca",
    "trimmed_pca",
    "slice_centerline",
    "support_centerline",
    "support_plane",
    "consensus",
)


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def canonical(v):
    v = unit(v)
    return v if v[int(np.argmax(abs(v)))] >= 0 else -v


def pca(points):
    origin = np.mean(points, axis=0)
    values, vectors = np.linalg.eigh(np.cov((points - origin).T))
    return canonical(vectors[:, -1]), origin, values


def sample_geometry(vertices, faces=None, count=12000):
    rng = np.random.default_rng(42)
    vertices = np.asarray(vertices, dtype=float)
    if faces is not None and len(faces):
        triangles = vertices[np.asarray(faces)]
        area = np.linalg.norm(
            np.cross(
                triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
            ),
            axis=1,
        )
        if area.sum() <= 1e-12:
            raise ValueError("Mesh has no nondegenerate surface")
        chosen = triangles[rng.choice(len(triangles), count, p=area / area.sum())]
        ab = rng.random((count, 2))
        a = np.sqrt(ab[:, 0])
        b = ab[:, 1]
        return (
            (1 - a[:, None]) * chosen[:, 0]
            + (a * (1 - b))[:, None] * chosen[:, 1]
            + (a * b)[:, None] * chosen[:, 2]
        )
    # Occupied-voxel centers reduce arbitrary point-density bias without labels.
    span = max(float(np.linalg.norm(np.ptp(vertices, axis=0))), 1e-12)
    cells = np.floor((vertices - vertices.min(0)) / (span / 80)).astype(np.int64)
    _, inverse = np.unique(cells, axis=0, return_inverse=True)
    points = np.zeros((inverse.max() + 1, 3))
    np.add.at(points, inverse, vertices)
    points /= np.bincount(inverse)[:, None]
    if len(points) > count:
        points = points[rng.choice(len(points), count, replace=False)]
    return points


def centerline(points, seed):
    axis = unit(seed)
    origin = np.median(points, axis=0)
    centers = []
    span = max(float(np.linalg.norm(np.ptp(points, axis=0))), 1e-12)
    for _ in range(4):
        basis = np.eye(3)[np.argmin(abs(axis))]
        u = unit(np.cross(axis, basis))
        v = np.cross(axis, u)
        projections = (points - origin) @ axis
        low, high = np.quantile(projections, [0.02, 0.98])
        centers = []
        for fraction in np.linspace(0.18, 0.82, 11):
            h = low + fraction * (high - low)
            selected = points[abs(projections - h) < 0.025 * (high - low)]
            if len(selected) < 20:
                continue
            xy = np.c_[(selected - origin) @ u, (selected - origin) @ v]
            middle = np.quantile(xy, [0.05, 0.95], axis=0).mean(0)
            centers.append(origin + h * axis + middle[0] * u + middle[1] * v)
        if len(centers) < 5:
            return (
                canonical(seed),
                np.median(points, axis=0),
                {
                    "fallback": "insufficient populated middle slices",
                    "effective_method": "surface_pca",
                },
            )
        centers = np.asarray(centers)
        axis, origin, _ = pca(centers)
    residual = np.linalg.norm(
        (centers - origin) - np.outer((centers - origin) @ axis, axis), axis=1
    )
    return (
        axis,
        origin,
        {
            "section_centers": centers.tolist(),
            "section_count": len(centers),
            "centerline_rms_relative": float(np.sqrt(np.mean(residual**2)) / span),
        },
    )


def support_axis(
    points, fallback_axis, *, min_surface_fraction=0.025, min_one_side_fraction=0.97
):
    import open3d as o3d

    center = points.mean(0)
    span = max(float(np.linalg.norm(np.ptp(points, axis=0))), 1e-12)
    normalized = (points - center) / span
    remaining = normalized.copy()
    candidates = []
    o3d.utility.random.seed(42)
    for _ in range(6):
        if len(remaining) < 100:
            break
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(remaining)
        model, indices = cloud.segment_plane(
            distance_threshold=0.005, ransac_n=3, num_iterations=1000
        )
        patch = remaining[indices]
        n = unit(model[:3])
        d = model[3]
        covariance = np.linalg.eigvalsh(np.cov(patch.T))
        roundness = float(covariance[1] / max(covariance[2], 1e-12))
        signed = normalized @ n + d
        side = float(max((signed >= -0.005).mean(), (signed <= 0.005).mean()))
        fraction = len(patch) / len(points)
        if (
            fraction >= min_surface_fraction
            and roundness >= 0.35
            and side >= min_one_side_fraction
        ):
            candidates.append(
                {
                    "axis": canonical(n).tolist(),
                    "origin": (patch.mean(0) * span + center).tolist(),
                    "surface_fraction": fraction,
                    "roundness": roundness,
                    "one_side_fraction": side,
                    "score": fraction * roundness,
                }
            )
        remaining = np.delete(remaining, indices, axis=0)
    if not candidates:
        a, o, d = centerline(points, fallback_axis)
        return (
            a,
            o,
            {
                "fallback": "no compact one-sided planar patch",
                "effective_method": "slice_centerline",
                **d,
            },
        )
    chosen = max(candidates, key=lambda c: c["score"])
    axis = np.asarray(chosen["axis"])
    # Center the line in the geometry, rather than at a randomly visible patch.
    origin = points.mean(0)
    return axis, origin, {"planar_candidates": candidates, "selected_plane": chosen}


def support_direction_evidence(vertices, faces, main_axis):
    """Orient an axis using a compact support cap and its interior half-space.

    Opposing equally plausible caps or missing evidence remain ambiguous. This
    is a geometry rule for upright support, not an object-class rule.
    """
    points = sample_geometry(vertices, faces)
    _, _, diagnostics = support_axis(points, main_axis)
    candidates = diagnostics.get("planar_candidates", [])
    signed = []
    for candidate in candidates:
        normal = unit(candidate["axis"])
        origin = np.asarray(candidate["origin"])
        inward = normal * np.sign((points.mean(0) - origin) @ normal)
        alignment = float(inward @ unit(main_axis))
        if abs(alignment) < 0.7:
            continue
        signed.append(
            {
                **candidate,
                "inward_normal": inward.tolist(),
                "axis_sign": 1 if alignment > 0 else -1,
            }
        )
    if not signed:
        return {
            "reliable": False,
            "reason": "no reliable axial support cap",
            "candidates": signed,
        }
    selected = max(signed, key=lambda x: x["score"])
    opposite = max(
        [x["score"] for x in signed if x["axis_sign"] != selected["axis_sign"]],
        default=0.0,
    )
    margin = (selected["score"] - opposite) / max(selected["score"], 1e-12)
    return {
        "reliable": margin >= 0.2,
        "reason": (
            "support-cap interior half-space"
            if margin >= 0.2
            else "opposing support caps are ambiguous"
        ),
        "inward_normal_local": selected["inward_normal"],
        "support_point_local": selected["origin"],
        "score_margin": float(margin),
        "candidates": signed,
    }


def support_centerline(points, seed):
    """Correct a lateral PCA line from a support cap, with a soft fallback.

    Agreement preserves the existing line exactly. Missing or competing planar
    evidence keeps that line too; uncertainty never rejects an otherwise valid
    reconstruction. Opposing caps count as the same undirected axis.
    """
    line, origin, line_info = centerline(points, seed)
    info = {"baseline_centerline": line_info, "baseline_direction": line.tolist()}
    try:
        planar, _, plane_info = support_axis(
            # Hollow/thick floors can leave a small tail below the fitted cap.
            # Axis evidence may tolerate that; directed support auditing keeps
            # its original, stricter thresholds.
            points,
            seed,
            min_surface_fraction=0.015,
            min_one_side_fraction=0.90,
        )
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        info.update(
            selection_reason="support fit unavailable; retained centerline",
            support_fit_error=str(exc),
            effective_method="slice_centerline",
        )
        return line, origin, info
    info["support_planes"] = plane_info
    candidates = plane_info.get("planar_candidates", [])
    if not candidates:
        info.update(
            selection_reason="no support cap; retained centerline",
            effective_method="slice_centerline",
        )
        return line, origin, info

    chosen = plane_info["selected_plane"]
    # Do not turn an arbitrary face of a box into a privileged axis. Planes at
    # the two ends of a cylinder are not conflicting evidence.
    competing = [
        c for c in candidates if abs(unit(c["axis"]) @ planar) < np.cos(np.radians(20))
    ]
    if any(c["score"] >= 0.8 * chosen["score"] for c in competing):
        info.update(
            selection_reason="competing support axes; retained centerline",
            effective_method="slice_centerline",
        )
        return line, origin, info
    angle = float(np.degrees(np.arccos(np.clip(abs(line @ planar), 0, 1))))
    info["baseline_support_angle_deg"] = angle
    if angle <= 15:
        info.update(
            selection_reason="centerline agrees with support cap",
            effective_method="slice_centerline",
        )
        return line, origin, info

    corrected, corrected_origin, corrected_info = centerline(points, planar)
    corrected_angle = float(
        np.degrees(np.arccos(np.clip(abs(corrected @ planar), 0, 1)))
    )
    info.update(
        support_seeded_centerline=corrected_info,
        corrected_support_angle_deg=corrected_angle,
        selection_reason="support cap corrected a conflicting PCA centerline",
    )
    if corrected_angle <= 15:
        info["effective_method"] = "support_seeded_centerline"
        return corrected, corrected_origin, info
    # A short/asymmetric mesh can bend its slice centers even with the correct
    # seed. Keep the detected cap normal rather than returning to a lateral axis.
    info["effective_method"] = "support_plane"
    return planar, np.median(points, axis=0), info


def directed_support_alignment(rotation, inward_normal, target_normal):
    return float(unit(np.asarray(rotation) @ unit(inward_normal)) @ unit(target_normal))


def choose_direction_index(candidates, policy="final_iou", support_iou_tolerance=0.03):
    """Use reliable support only to break a near-IoU tie, never as a new gate."""
    successful = [
        i
        for i, item in enumerate(candidates)
        if item.get("succeeded", True) and np.isfinite(item["final_fullres_iou"])
    ]
    if not successful:
        raise ValueError("Both axis directions failed")
    highest = max(successful, key=lambda i: candidates[i]["final_fullres_iou"])
    supported = [
        i
        for i in successful
        if (candidates[i].get("orientation_validation") or {}).get("valid") is True
    ]
    if policy == "final_iou":
        return highest
    if policy == "validated_final_iou":
        if not supported:
            raise ValueError("No direction has validated support geometry")
        return max(supported, key=lambda i: candidates[i]["final_fullres_iou"])
    if policy != "support_tiebreak":
        raise ValueError(f"Unknown direction selection policy: {policy}")
    close = [
        i
        for i in supported
        if candidates[i]["final_fullres_iou"]
        >= candidates[highest]["final_fullres_iou"] - support_iou_tolerance
    ]
    return (
        max(close, key=lambda i: candidates[i]["final_fullres_iou"])
        if close
        else highest
    )


def estimate_geometry_axis(
    vertices, faces=None, method="slice_centerline", count=12000
):
    if method not in METHODS:
        raise ValueError(f"Unknown axis method: {method}")
    vertices = np.asarray(vertices, dtype=float)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or len(vertices) < 8
        or not np.isfinite(vertices).all()
    ):
        raise ValueError("Axis estimation requires at least eight finite 3D points")
    if np.linalg.norm(np.ptp(vertices, axis=0)) < 1e-12:
        raise ValueError("Degenerate geometry has no axis")
    old_axis, old_origin, old_values = pca(vertices)
    diagnostics = {
        "input_kind": "mesh" if faces is not None else "point_cloud",
        "vertex_covariance_eigenvalues": old_values.tolist(),
    }
    effective = method
    if method == "vertex_pca":
        axis, origin = old_axis, old_origin
    else:
        points = sample_geometry(vertices, faces, count)
        surface_axis, surface_origin, values = pca(points)
        diagnostics["surface_covariance_eigenvalues"] = values.tolist()
        if method == "surface_pca":
            axis, origin = surface_axis, surface_origin
        elif method == "trimmed_pca":
            median = np.median(points, axis=0)
            scale = np.maximum(np.median(abs(points - median), axis=0), 1e-6)
            distance = np.linalg.norm((points - median) / scale, axis=1)
            axis, origin, _ = pca(points[distance <= np.quantile(distance, 0.85)])
        elif method == "slice_centerline":
            axis, origin, extra = centerline(points, surface_axis)
            diagnostics.update(extra)
            effective = extra.get("effective_method", method)
        elif method == "support_centerline":
            axis, origin, extra = support_centerline(points, surface_axis)
            diagnostics.update(extra)
            effective = extra["effective_method"]
        elif method == "support_plane":
            axis, origin, extra = support_axis(points, surface_axis)
            diagnostics.update(extra)
            effective = extra.get("effective_method", method)
        else:
            line, origin, line_info = centerline(points, surface_axis)
            planar, _, plane_info = support_axis(points, surface_axis)
            # Same angular-medoid rule for all shapes. Antipodal axes are equal.
            axes = [old_axis, surface_axis, line]
            names = ["vertex_pca", "surface_pca", "slice_centerline"]
            if not plane_info.get("fallback"):
                axes.append(planar)
                names.append("support_plane")
            angles = np.degrees(
                np.arccos(np.clip(np.abs(np.asarray(axes) @ np.asarray(axes).T), 0, 1))
            )
            votes = (angles <= 12).sum(1)
            # Tie preference for the middle-section line is geometric, not semantic.
            quality = votes.astype(float) - angles.mean(1) / 180
            quality[names.index("slice_centerline")] += 0.05
            index = int(np.argmax(quality))
            axis = axes[index]
            if names[index] != "slice_centerline":
                origin = surface_origin
            effective = names[index]
            if effective == "slice_centerline":
                effective = line_info.get("effective_method", effective)
            diagnostics.update(
                candidate_methods=names,
                angular_distances_deg=angles.tolist(),
                centerline=line_info,
                planes=plane_info,
            )
    axis = canonical(axis)
    projection = vertices @ axis
    return {
        "method": method,
        "effective_method": effective,
        "direction": axis.tolist(),
        "origin": np.asarray(origin).tolist(),
        "height": max(float(np.ptp(projection)), 1e-8),
        "diagnostics": diagnostics,
        "interpretation": "geometry-derived undirected line; not a calibrated semantic-axis estimate",
    }


def main():
    import argparse
    import json
    from pathlib import Path
    import trimesh

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--method", choices=METHODS, default="slice_centerline")
    a = p.parse_args()
    if Path(a.input).suffix.lower() == ".pcd":
        import open3d as o3d

        data = o3d.io.read_point_cloud(a.input)
        vertices = np.asarray(data.points)
        faces = None
    else:
        data = trimesh.load(a.input, process=False)
        if isinstance(data, trimesh.Scene):
            data = data.dump(concatenate=True)
        vertices = np.asarray(data.vertices)
        faces = np.asarray(data.faces) if isinstance(data, trimesh.Trimesh) else None
    result = estimate_geometry_axis(vertices, faces, a.method)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    result.update(input=str(Path(a.input).resolve()), coordinate_frame="same as input")
    (out / "main_axis.json").write_text(json.dumps(result, indent=2) + "\n")
    direction = np.asarray(result["direction"])
    origin = np.asarray(result["origin"])
    projected = (vertices - origin) @ direction
    line = (
        origin + np.linspace(projected.min(), projected.max(), 80)[:, None] * direction
    )
    trimesh.points.PointCloud(
        line, colors=np.tile([255, 40, 40, 255], (len(line), 1))
    ).export(out / "main_axis.ply")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
