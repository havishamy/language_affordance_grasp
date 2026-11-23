import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import trimesh

from language_affordance_grasp.config import (
    PROJECT_ROOT,
    interpreter_path,
    project_path,
    resolved_runtime,
)
from language_affordance_grasp.pipeline.runner import parser, run
from language_affordance_grasp.projection import project_affordance_to_mesh
from language_affordance_grasp.geometry import resolve_world_from_opencv_camera


class PipelineTests(unittest.TestCase):
    def test_python_symlink_keeps_virtual_environment_entry_point(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            python = root / "venv/bin/python"
            python.parent.mkdir(parents=True)
            python.symlink_to("/usr/bin/python3")
            self.assertEqual(interpreter_path(python), python)
            self.assertNotEqual(interpreter_path(python), python.resolve())

    def test_relative_paths_do_not_depend_on_working_directory(self):
        self.assertEqual(
            project_path("configs/default.yaml"), PROJECT_ROOT / "configs/default.yaml"
        )
        config = resolved_runtime()
        self.assertEqual(
            Path(config["models"]["sam3d_repo"]), PROJECT_ROOT / "third_party/sam3d"
        )
        self.assertEqual(config["projection"]["expansion_radius"], 0.01)

    def test_dry_run_uses_only_pinned_qwen_sam2_and_sam3d(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = parser().parse_args(
                [
                    "--rgb",
                    "rgb.png",
                    "--depth",
                    "depth.png",
                    "--intrinsics",
                    "camera.json",
                    "--calibration",
                    "calibration.json",
                    "--world-ee",
                    "pose.json",
                    "--capture-id",
                    "test",
                    "--output-dir",
                    tmp,
                    "--gpu",
                    "6",
                    "--dry-run",
                ]
            )
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                result = run(args)
            command = stream.getvalue()
            self.assertTrue(result["dry_run"])
            self.assertIn("pipeline.perception", command)
            self.assertIn("pipeline.reconstruction", command)
            self.assertNotIn("yolo_3D", command)
            self.assertNotIn("FastSAM", command)
            self.assertNotIn("graspnet-baseline", command)

    def test_camera_to_world_chain_preserves_direction(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            a = np.eye(4)
            a[:3, 3] = [0.01, 0.02, 0.03]
            b = np.eye(4)
            b[:3, 3] = [1.0, 2.0, 3.0]
            (p / "a.json").write_text(json.dumps({"T_ee_cam": a.tolist()}))
            (p / "b.json").write_text(json.dumps({"T_world_ee": b.tolist()}))
            actual, _ = resolve_world_from_opencv_camera(p / "a.json", p / "b.json")
            np.testing.assert_allclose(actual, b @ a)

    def test_real_mesh_projection_produces_finite_region(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            mesh = trimesh.creation.icosphere(subdivisions=2, radius=0.1)
            mesh.apply_translation([0, 0, 1])
            mesh.export(p / "mesh.ply")
            heatmap = np.zeros((48, 64), np.float32)
            heatmap[15:34, 20:45] = 1
            np.save(p / "heatmap.npy", heatmap)
            (p / "camera.json").write_text(json.dumps(dict(fx=80, fy=80, cx=32, cy=24)))
            result = project_affordance_to_mesh(
                p / "heatmap.npy",
                p / "mesh.ply",
                p / "camera.json",
                p / "output",
                sample_count=3000,
            )
            with np.load(result.region_npz_path) as data:
                self.assertGreater(len(data["points"]), 0)
                self.assertTrue(np.isfinite(data["points"]).all())
