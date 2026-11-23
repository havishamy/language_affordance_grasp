# Copyright (c) Meta Platforms, Inc. and affiliates.
import torch


class DepthModel:
    def __init__(self, model, device="cuda"):
        self.model = model
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Depth model requested CUDA, but no CUDA GPU is available in the current process.")
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

    def __call__(self, image):
        pass
