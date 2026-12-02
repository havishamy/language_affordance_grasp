"""Rank only restored, serialized world-model points, using the client algorithm."""

from pathlib import Path

import numpy as np
import trimesh

from .utils import write_json
from .validation import ContractError, validate_minimum_dropper_size_ratio

METHOD = "pca_obb_volume_m3_q01_q99"
DROPPERS = ("dropper_a", "dropper_b")


def pca_obb_size(points):
    points = np.asarray(points, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or len(points) < 10
        or not np.isfinite(points).all()
    ):
        raise ValueError("A dropper model needs at least 10 finite XYZ points")
    origin = points.mean(axis=0)
    centered = points - origin
    covariance = centered.T @ centered / len(points)
    eigenvalues, axes = np.linalg.eigh(covariance)
    axes = axes[:, np.argsort(eigenvalues)[::-1]]
    projected = centered @ axes
    bounds = np.quantile(projected, [0.01, 0.99], axis=0)
    dimensions = bounds[1] - bounds[0]
    volume = float(np.prod(dimensions))
    if (
        not np.isfinite(dimensions).all()
        or np.any(dimensions <= 0)
        or eigenvalues[0] <= max(float(eigenvalues[-1]), 1e-300) * 1e-12
        or not np.isfinite(volume)
        or volume <= 0
    ):
        raise ValueError(
            "Degenerate dropper model: PCA dimensions and volume must be positive"
        )
    return {"dimensions_m": dimensions.tolist(), "volume_m3": volume}


def duplicate_world_models(first, second):
    """Reject overlapping copies, not similar shapes at distinct scene locations."""
    first, second = (
        np.asarray(first, dtype=np.float64),
        np.asarray(second, dtype=np.float64),
    )
    tolerance = min(
        0.002,
        0.02
        * min(
            np.linalg.norm(np.ptp(first, axis=0)),
            np.linalg.norm(np.ptp(second, axis=0)),
        ),
    )
    if np.linalg.norm(first.mean(0) - second.mean(0)) > 4 * tolerance:
        return False
    from scipy.spatial import cKDTree

    fractions = []
    for source, target in ((first, second), (second, first)):
        source = source[
            np.linspace(0, len(source) - 1, min(len(source), 4096), dtype=int)
        ]
        distance, _ = cKDTree(target).query(source)
        fractions.append(float(np.mean(distance <= tolerance)))
    return min(fractions) >= 0.90


def rank_dropper_points(points_by_id, minimum_ratio=1.10):
    minimum_ratio = validate_minimum_dropper_size_ratio(minimum_ratio)
    if set(points_by_id) != set(DROPPERS):
        raise ContractError(
            "dropper_size_ranking",
            "MISSING_DROPPER_INSTANCE",
            "Both independent dropper_a and dropper_b models are required",
        )
    models = {}
    for name in DROPPERS:
        try:
            models[name] = pca_obb_size(points_by_id[name])
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise ContractError(
                "dropper_size_ranking", "INVALID_DROPPER_MODEL", str(exc), name
            ) from exc
    if duplicate_world_models(*(points_by_id[name] for name in DROPPERS)):
        raise ContractError(
            "dropper_size_ranking",
            "DUPLICATE_DROPPER_INSTANCES",
            "The two restored dropper models overlap as copies of one instance",
        )
    small, large = sorted(DROPPERS, key=lambda name: models[name]["volume_m3"])
    ratio = models[large]["volume_m3"] / models[small]["volume_m3"]
    if not np.isfinite(ratio) or ratio < minimum_ratio:
        raise ContractError(
            "dropper_size_ranking",
            "DROPPER_SIZE_AMBIGUOUS",
            f"Restored volume ratio {ratio:.8g} is below minimum {minimum_ratio:.8g}",
        )
    return dict(
        method=METHOD,
        small_id=small,
        large_id=large,
        large_to_small_ratio=ratio,
        minimum_ratio=minimum_ratio,
        models=models,
    )


def rank_exported_droppers(output_dir, objects, minimum_ratio=1.10):
    """Read the exact float32 PLY vertices the client will read; retain failure audit."""
    output_dir = Path(output_dir)
    minimum_ratio = validate_minimum_dropper_size_ratio(minimum_ratio)
    audit = dict(method=METHOD, minimum_ratio=minimum_ratio, models={})
    points = {}
    try:
        for name in DROPPERS:
            expected = f"models/{name}_world.ply"
            if name not in objects:
                raise ContractError(
                    "dropper_size_ranking",
                    "MISSING_DROPPER_INSTANCE",
                    f"Missing {name}",
                    name,
                )
            if objects[name].get("model_points_world_artifact") != expected:
                raise ContractError(
                    "dropper_size_ranking",
                    "INVALID_DROPPER_ARTIFACT",
                    f"Expected {expected}",
                    name,
                )
            try:
                model = trimesh.load(output_dir / expected, process=False)
                points[name] = np.asarray(model.vertices, dtype=np.float64)
                audit["models"][name] = pca_obb_size(points[name])
            except (OSError, ValueError, AttributeError, np.linalg.LinAlgError) as exc:
                raise ContractError(
                    "dropper_size_ranking", "INVALID_DROPPER_MODEL", str(exc), name
                ) from exc
        result = rank_dropper_points(points, minimum_ratio)
        write_json(output_dir / "dropper_size_ranking.json", result)
        return result
    except ContractError as exc:
        audit["error"] = exc.payload
        write_json(output_dir / "dropper_size_ranking.json", audit)
        raise
