"""Batch displacement prediction in physical units; no smoothing or data split logic."""

import numpy as np
import torch

from .dataset.representation import point_clouds
from .models.model_a import model_a
from .training.checkpoint import read
from .transforms import transform


def load_model(path, device="cpu", expected_digest=None):
    state = read(path)
    if expected_digest is not None and expected_digest != state["data_sha256"]:
        raise ValueError("Checkpoint and dataset have different manifests")
    model = model_a(**state["config"]["model"])
    model.load_state_dict(state["model"])
    return model.to(device).eval()


class PointMover:
    def __init__(self, model, batch_size=128):
        self.model = model.eval()
        self.batch_size = batch_size

    @torch.inference_mode()
    def __call__(self, xyz, topology):
        centers = topology.movable
        if not len(centers):
            return np.empty((0, 3), dtype=xyz.dtype)
        inputs = point_clouds(xyz, topology.neighbors, centers, self.model.points)
        device = next(self.model.parameters()).device
        x = torch.from_numpy(inputs).to(device)
        predictions = []
        for batch in x.split(self.batch_size):
            features, _, scale = transform(batch)
            predictions.append(self.model(features) * scale)
        return torch.cat(predictions).cpu().numpy().astype(xyz.dtype)
