#!/usr/bin/env python3
"""Self-contained API/ZIP exercise; neural inference and pose solving are synthetic.

Uses the real request validation, Perception orchestration, reconstruction loop,
projection, metric export, ranking, worker validation, and ZIP/download code.
No GPU, model weights, robot connection, or inference accuracy claim.
"""

from contextlib import ExitStack, redirect_stdout
from dataclasses import dataclass
import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace as NS
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image
import trimesh
from fastapi.testclient import TestClient

from language_affordance_grasp.api.app import create_app
from language_affordance_grasp.api.jobs import JobManager, PipelineJobError
from language_affordance_grasp.api.settings import ApiSettings
from language_affordance_grasp.config import PROJECT_ROOT
from language_affordance_grasp.instances import (
    SINGLE_OBJECTS,
    DUAL_OBJECTS,
    INSTANCE_SEEDS,
    affordances_for,
    region_pairs,
)
from language_affordance_grasp.utils import write_json, utc_now


def png(array):
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, format="PNG")
    return stream.getvalue()


@dataclass
class FixtureScene:
    dual: bool = True
    small_id: str = "dropper_a"
    swap_positions: bool = False
    perspective: bool = False
    missing: bool = False
    duplicate: bool = False
    equal_sizes: bool = False
    corrupt_reference: bool = False

    def __post_init__(self):
        self.objects = DUAL_OBJECTS if self.dual else SINGLE_OBJECTS
        self.parts = region_pairs(self.objects)
        self.camera = dict(
            width=320,
            height=240,
            fx=240.0,
            fy=240.0,
            cx=160.0,
            cy=120.0,
            depth_scale_m_per_unit=0.001,
        )
        self.physical, self.canonical, self.scales, self.centers, self.boxes = (
            {},
            {},
            {},
            {},
            {},
        )
        centers_u = [40, 110, 195, 270]
        if self.swap_positions:
            centers_u[2:] = list(reversed(centers_u[2:]))
        self.depth = np.full((240, 320), 650, dtype=np.uint16)
        for index, name in enumerate(self.objects):
            small = name == self.small_id
            if name == "wide_mouth_bottle":
                radius, height, scale = 0.023, 0.10, 0.1
            elif name == "beaker":
                radius, height, scale = 0.025, 0.07, 0.1
            else:
                radius, height = (
                    (0.012, 0.08) if small or self.equal_sizes else (0.018, 0.12)
                )
                # Deliberately reverse scale order versus physical model size.
                scale = 0.40 if small else 0.03
            z = 0.40
            if self.perspective and name.startswith("dropper"):
                z = 0.22 if small else 0.60
            center = np.array(
                [-(centers_u[index] - 160) * z / 240, -(140 - 120) * z / 240, z]
            )
            mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=32)
            mesh.apply_transform(
                trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
            )
            self.physical[name] = mesh
            self.canonical[name] = mesh.copy()
            self.canonical[name].vertices /= scale
            self.scales[name], self.centers[name] = scale, center
            p = mesh.vertices + center
            uv = np.c_[-p[:, 0] / p[:, 2] * 240 + 160, -p[:, 1] / p[:, 2] * 240 + 120]
            low, high = (
                np.floor(uv.min(0)).astype(int),
                np.ceil(uv.max(0)).astype(int) + 1,
            )
            box = [*low, *high]
            self.boxes[name] = box
            self.depth[low[1] : high[1], low[0] : high[0]] = round(z * 1000)
        self.rgb = np.full((240, 320, 3), 180, dtype=np.uint8)
        for index, box in enumerate(self.boxes.values()):
            x1, y1, x2, y2 = box
            self.rgb[y1:y2, x1:x2] = [60 + index * 35, 120, 180]

    def uploads(self):
        return dict(
            rgb=("rgb.png", png(self.rgb)),
            depth=("depth.png", png(self.depth)),
            camera=("camera.json", json.dumps(self.camera)),
            world_ee=(
                "T_world_ee.json",
                json.dumps({"T_world_ee": np.eye(4).tolist()}),
            ),
        )

    def prediction(self, box, size):
        scale = np.array([size[0], size[1], size[0], size[1]])
        point = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
        return dict(
            found=True,
            bbox_2d=(np.array(box) / scale * 1000).tolist(),
            point_2d=(np.array(point) / np.array(size) * 1000).tolist(),
            negative_points_2d=[],
        )


class SyntheticBackend:
    """Test-only stubs are installed by mock, never exposed as server options."""

    def __init__(self, scene):
        self.scene = scene
        self.calls = []
        self.initializations = {}
        self.stack = ExitStack()

    def __enter__(self):
        from language_affordance_grasp.pipeline import (
            perception,
            reconstruction,
            runner,
        )
        from language_affordance_grasp.models import sam3d
        from language_affordance_grasp.pose import recovery

        scene, backend = self.scene, self
        original_run = subprocess.run
        original_combined = reconstruction.export_combined_mesh_and_point_cloud

        class Qwen:
            def __init__(self, args):
                self.load_seconds, self.query_index = 0.0, 0
                self.torch = NS(
                    cuda=NS(
                        max_memory_allocated=lambda: 0, max_memory_reserved=lambda: 0
                    )
                )

            def query(self, image, prompt, tokens):
                if self.query_index == 0 or "JSON顶层键" in prompt:
                    data = {
                        name: scene.prediction(box, image.size)
                        for name, box in scene.boxes.items()
                    }
                    if scene.missing:
                        data["dropper_b"] = {"found": False}
                    if scene.duplicate:
                        data["dropper_b"] = data["dropper_a"]
                else:
                    name, part = scene.parts[self.query_index - 1]
                    x1, y1, x2, y2 = scene.boxes[name]
                    px, py = (
                        max(16, round((x2 - x1) * 0.15)),
                        max(16, round((y2 - y1) * 0.15)),
                    )
                    ox, oy = max(0, x1 - px), max(0, y1 - py)
                    lo, hi = (0.35, 0.75) if part == "body_grasp" else (0.02, 0.25)
                    box = [
                        x1 - ox + 1,
                        y1 - oy + (y2 - y1) * lo,
                        x2 - ox - 1,
                        y1 - oy + (y2 - y1) * hi,
                    ]
                    data = scene.prediction(box, image.size)
                self.query_index += 1
                return json.dumps(data), dict(seconds=0.0)

        class SAM:
            code_source = "synthetic_test_fixture"

            def __init__(self, args):
                pass

            def segment(self, image, prediction):
                x1, y1, x2, y2 = np.rint(prediction["bbox_xyxy"]).astype(int)
                mask = np.zeros((image.height, image.width), bool)
                mask[
                    max(0, y1) : min(y2, image.height),
                    max(0, x1) : min(x2, image.width),
                ] = True
                return mask, 1.0

        class SAM3D:
            source_paths = {"fixture": str(Path(__file__).resolve())}

            def __init__(self, repo, config):
                pass

            def __call__(self, rgb, mask, seed):
                name = next(
                    name for name in scene.objects if INSTANCE_SEEDS[name] == seed
                )
                backend.calls.append((name, seed))
                return {"glb": scene.canonical[name].copy()}

        def recover(**kwargs):
            out = Path(kwargs["output_dir"])
            name = out.name
            reference = kwargs.get("table_plane_reference")
            audit = None
            if reference is not None:
                from language_affordance_grasp.table_reference import (
                    initialize_camera_pose_z_only,
                )

                initial_pose = np.eye(4)
                initial_pose[:3, 3] = scene.centers[name]
                initialized, audit = initialize_camera_pose_z_only(
                    scene.canonical[name].vertices,
                    initial_pose,
                    scene.scales[name],
                    kwargs["world_from_camera"],
                    reference,
                )
                backend.initializations[name] = initialized.tolist()
                # The test-only optimizer is prescribed to return the fixture
                # target; the genuine initialization audit remains distinct.
            mesh = scene.physical[name].copy()
            mesh.apply_translation(scene.centers[name])
            camera = out / "optimized_mesh_camera.ply"
            mesh.export(camera)
            table = out / "table_camera.ply"
            trimesh.creation.box(extents=[0.5, 0.001, 0.5]).export(table)
            pose = dict(
                uniform_scale=scene.scales[name],
                rotation_quaternion_wxyz=[1, 0, 0, 0],
                translation_pytorch3d=scene.centers[name].tolist(),
                silhouette_iou=1.0,
                main_axis_camera=[0, 1, 0],
                main_axis_origin_camera=scene.centers[name].tolist(),
                fixture="synthetic geometry and synthetic metric pose; no SAM3D inference or optimization",
            )
            pose["table_plane_source"] = (
                "base_reference" if reference is not None else "depth_ransac"
            )
            if audit is not None:
                pose["table_plane_initialization_audit"] = audit
            write_json(out / "pose_result.json", pose)
            return NS(
                optimized_mesh_camera_ply=str(camera), table_mesh_camera_ply=str(table)
            )

        def combined(**kwargs):
            kwargs["total_point_samples"] = 3000
            return original_combined(**kwargs)

        def process(command, **kwargs):
            if (
                len(command) < 3
                or command[1] != "-m"
                or command[2]
                not in (
                    "language_affordance_grasp.pipeline.perception",
                    "language_affordance_grasp.pipeline.reconstruction",
                )
            ):
                return original_run(command, **kwargs)
            values = {
                command[i][2:].replace("-", "_"): command[i + 1]
                for i in range(3, len(command), 2)
            }
            with redirect_stdout(kwargs["stdout"]):
                if command[2].endswith("perception"):
                    args = NS(
                        **values,
                        objects_only=False,
                        **{
                            name + "_description": perception.DESCRIPTIONS[name]
                            for name in SINGLE_OBJECTS
                        },
                    )
                    perception.Perception(args).run()
                    path = Path(args.output_dir) / "perception.json"
                    payload = json.loads(path.read_text())
                    payload["backend"] = "self_contained_simulation"
                    write_json(path, payload)
                else:
                    args = NS(
                        **{
                            **values,
                            "cached_mesh_dir": values.get("cached_mesh_dir"),
                            "table_mask": values.get("table_mask", ""),
                        }
                    )
                    args.depth_scale = float(args.depth_scale)
                    args.device = "cpu"
                    reconstruction.run_reconstructions(args)
                    for name in scene.objects:
                        path = (
                            Path(args.output_dir)
                            / "02_sam3d"
                            / name
                            / "pose_result.json"
                        )
                        payload = json.loads(path.read_text())
                        payload["model_source"] = "synthetic_fixture"
                        write_json(path, payload)
            return subprocess.CompletedProcess(command, 0)

        def run_pipeline(manager, workflow, job_id, command):
            job_dir = manager.job_dir(workflow, job_id)
            manager.update(
                workflow, job_id, state="running", command=command, started_at=utc_now()
            )
            try:
                with (job_dir / "worker.log").open("w") as log, redirect_stdout(log):
                    runner.run(runner.parser().parse_args(command[1:]))
                    if scene.corrupt_reference:
                        result_path = job_dir / "output/result.json"
                        result = json.loads(result_path.read_text())
                        result["objects"]["dropper_b"][
                            "model_points_world_artifact"
                        ] = "models/dropper_a_world.ply"
                        write_json(result_path, result)
            except Exception as exc:
                failure = job_dir / "output/failure.json"
                error = (
                    json.loads(failure.read_text())
                    if failure.exists()
                    else dict(code="FIXTURE_FAILED", message=str(exc))
                )
                raise PipelineJobError(error) from exc

        self.stack.enter_context(patch.object(perception, "QwenModel", Qwen))
        self.stack.enter_context(patch.object(perception, "SAM2Model", SAM))
        self.stack.enter_context(patch.object(sam3d, "SAM3DModel", SAM3D))
        self.stack.enter_context(
            patch.object(recovery, "recover_glass_pose_depth_anchor", recover)
        )
        self.stack.enter_context(
            patch.object(
                reconstruction, "export_combined_mesh_and_point_cloud", combined
            )
        )
        self.stack.enter_context(patch.object(runner, "check_gpu", return_value=24000))
        self.stack.enter_context(
            patch.object(runner.subprocess, "run", side_effect=process)
        )
        self.stack.enter_context(
            patch.object(JobManager, "_run_subprocess", run_pipeline)
        )
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)


def simulate(
    destination,
    scene=None,
    minimum_ratio=1.10,
    legacy_defaults=False,
    table_plane_reference=None,
    cached_mesh=False,
):
    scene = scene or FixtureScene()
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    calibration = destination / "calibration.json"
    calibration_transform = np.eye(4)
    if table_plane_reference is not None:
        calibration_transform[:3, :3] = np.diag([1.0, -1.0, -1.0])
        calibration_transform[2, 3] = 0.65
    write_json(
        calibration, dict(status="confirmed", T_ee_cam=calibration_transform.tolist())
    )
    settings = ApiSettings(
        destination / "jobs",
        PROJECT_ROOT / "scripts/run_demo.sh",
        calibration,
        "synthetic-test-only",
    )
    headers = {"Authorization": "Bearer synthetic-test-only"}
    cache_path = destination / "cached_meshes"
    if cached_mesh:
        cache_path.mkdir(exist_ok=True)
        for name, mesh in scene.canonical.items():
            mesh.export(cache_path / (name + ".glb"))
    with (
        patch.dict(
            os.environ,
            {"LAG_SAM3D_CACHED_MESH_DIR": str(cache_path) if cached_mesh else ""},
        ),
        SyntheticBackend(scene) as backend,
        TestClient(create_app(settings)) as client,
    ):
        data = dict(
            capture_id="synthetic_dual_dropper",
            minimum_dropper_size_ratio=str(minimum_ratio),
        )
        if not legacy_defaults:
            data.update(
                requested_objects=json.dumps(scene.objects),
                requested_affordance_regions=json.dumps(affordances_for(scene.objects)),
            )
        if table_plane_reference is not None:
            data["table_plane_reference"] = json.dumps(table_plane_reference)
        with redirect_stdout(io.StringIO()):
            response = client.post(
                "/v1/complex-demo/jobs",
                headers=headers,
                files=scene.uploads(),
                data=data,
            )
        if response.status_code != 202:
            raise AssertionError(response.text)
        job_id = response.json()["job_id"]
        base = f"/v1/complex-demo/jobs/{job_id}"
        for _ in range(1200):
            status = client.get(base, headers=headers).json()
            if status["state"] in ("completed", "failed"):
                break
            time.sleep(0.05)
        else:
            raise TimeoutError("Synthetic API job exceeded 60 seconds")
        result_response = client.get(base + "/result", headers=headers)
        bundle = client.get(base + "/bundle?scope=all", headers=headers)
        if bundle.status_code != 200:
            raise AssertionError(bundle.text)
        with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
            assert archive.testzip() is None
        (destination / "all_bundle.zip").write_bytes(bundle.content)
        if status["state"] == "completed":
            assert result_response.status_code == 200
            result = result_response.json()
            write_json(destination / "result.json", result)
            results_bundle = client.get(base + "/bundle?scope=results", headers=headers)
            assert results_bundle.status_code == 200
        else:
            assert result_response.status_code == 409
            result = None
        record = dict(
            mode="self_contained_simulation",
            neural_inference=False,
            pose_optimization=False,
            job_id=job_id,
            job_dir=str(settings.complex_run_root / job_id),
            state=status["state"],
            error=status.get("error"),
            result=result,
            calls=backend.calls,
            initializations=backend.initializations,
            cached_mesh=cached_mesh,
            upload_status=202,
            result_status=result_response.status_code,
            bundle_status=bundle.status_code,
        )
        write_json(
            destination / "verification.json",
            {k: v for k, v in record.items() if k != "result"},
        )
        return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument(
        "--small-id", choices=["dropper_a", "dropper_b"], default="dropper_a"
    )
    parser.add_argument("--table-plane-reference", type=Path)
    args = parser.parse_args()
    from language_affordance_grasp.table_reference import load_reference

    record = simulate(
        args.destination,
        FixtureScene(small_id=args.small_id),
        table_plane_reference=load_reference(args.table_plane_reference),
    )
    print(json.dumps({k: v for k, v in record.items() if k != "result"}, indent=2))
    raise SystemExit(record["state"] != "completed")
