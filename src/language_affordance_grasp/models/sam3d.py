"""Small adapter around the pinned SAM3D inference implementation."""

import os
import sys
from pathlib import Path


class SAM3DModel:
    def __init__(self, repo, config):
        os.environ.setdefault("LIDRA_SKIP_INIT", "true")
        root = Path(repo).resolve()
        sys.path.insert(0, str(root))
        sys.path.insert(0, str(root / "notebook"))
        from inference import Inference
        import inspect
        from sam3d_objects.pipeline.inference_pipeline_pointmap import (
            InferencePipelinePointMap,
        )

        self.source_paths = {
            "inference": inspect.getfile(Inference),
            "pipeline": inspect.getfile(InferencePipelinePointMap),
        }
        self.inference = Inference(str(config), compile=False)

    def __call__(self, rgb, mask, seed):
        return self.inference(rgb, mask, seed=seed)
