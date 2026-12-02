from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

from fastapi import HTTPException

from .contracts import required_artifacts, _safe_output_artifact
from language_affordance_grasp.utils import utc_now, write_json


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        while block := file_handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _best_alignment_artifacts(output_dir: Path) -> set[Path]:
    selected: set[Path] = set()
    for pose_path in (output_dir / "02_sam3d").glob("*/pose_result.json"):
        selected_for_object = False
        try:
            payload = json.loads(pose_path.read_text(encoding="utf-8"))
            value = payload.get("alignment_best_step_ply")
            if value:
                candidate = Path(value)
                if not candidate.is_absolute():
                    candidate = pose_path.parent / candidate
                candidate = candidate.resolve()
                candidate.relative_to(output_dir.resolve())
                if candidate.is_file():
                    selected.add(candidate)
                    selected_for_object = True
        except (OSError, ValueError, json.JSONDecodeError):
            pass
        if not selected_for_object:
            available_steps = sorted(
                (pose_path.parent / "alignment_steps").glob("alignment_step_*.ply")
            )
            if available_steps:
                selected.add(available_steps[-1].resolve())
    return selected


def _select_auditable_result_files(output_dir: Path) -> list[tuple[Path, str]]:
    best_alignments = _best_alignment_artifacts(output_dir)
    selected: list[tuple[Path, str]] = []
    for path in output_dir.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(output_dir)
        if relative.parts[0] in {".config", ".matplotlib"}:
            continue
        if relative.as_posix() == "bundle_manifest.json":
            continue
        if (
            "alignment_steps" in relative.parts
            and path.resolve() not in best_alignments
        ):
            continue
        selected.append((path, relative.as_posix()))
    return selected


def build_complex_bundle(job_dir: Path, scope: str) -> Path:
    if scope not in {"results", "all"}:
        raise HTTPException(status_code=400, detail="scope must be 'results' or 'all'")
    output_dir = job_dir / "output"
    bundle_path = job_dir / f"{scope}_bundle.zip"
    legacy_bundle_available = False
    if bundle_path.is_file():
        try:
            with zipfile.ZipFile(bundle_path) as archive:
                if scope == "all" or "bundle_manifest.json" in archive.namelist():
                    return bundle_path
                legacy_bundle_available = True
        except zipfile.BadZipFile:
            pass
    selected: list[tuple[Path, str]] = []
    if scope == "results":
        result = json.loads((output_dir / "result.json").read_text())
        for relative in required_artifacts(result["requested_objects"]):
            path = _safe_output_artifact(output_dir, relative)
            if not path.is_file():
                if legacy_bundle_available:
                    return bundle_path
                raise FileNotFoundError(
                    f"Required result artifact is missing: {relative}"
                )
        selected = _select_auditable_result_files(output_dir)
        manifest = {
            "scope": "results",
            "generated_at": utc_now(),
            "policy": {
                "included": "All useful pipeline outputs, including lightweight optimization overlays",
                "excluded": [
                    ".config/**",
                    ".matplotlib/**",
                    "02_sam3d/*/alignment_steps/* except the recorded best PLY (or latest available fallback)",
                ],
                "full_unfiltered_bundle": "Use scope=all",
            },
            "file_count_excluding_manifest": len(selected),
            "files": [
                {
                    "path": archive_name,
                    "size_bytes": path.stat().st_size,
                    "sha256": _sha256_file(path),
                }
                for path, archive_name in sorted(selected, key=lambda pair: pair[1])
            ],
        }
        manifest_path = output_dir / "bundle_manifest.json"
        write_json(manifest_path, manifest)
        selected.append((manifest_path, "bundle_manifest.json"))
    else:
        for path in output_dir.rglob("*"):
            if path.is_file():
                selected.append((path, path.relative_to(output_dir).as_posix()))
        for path in (job_dir / "inputs").rglob("*"):
            if path.is_file():
                selected.append(
                    (
                        path,
                        (
                            Path("inputs") / path.relative_to(job_dir / "inputs")
                        ).as_posix(),
                    )
                )
        status_path = job_dir / "status.json"
        if status_path.is_file():
            selected.append((status_path, "status.json"))
        worker_log = job_dir / "worker.log"
        if worker_log.is_file():
            selected.append((worker_log, "worker.log"))
    temporary = bundle_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(
        temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for path, archive_name in sorted(selected, key=lambda pair: pair[1]):
            archive.write(path, arcname=archive_name)
    temporary.replace(bundle_path)
    return bundle_path
