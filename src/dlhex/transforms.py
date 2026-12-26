"""Torch-side transforms common to training, validation and inference."""

import torch
from torch.nn.functional import normalize


def rotations(n, device, generator):
    """Independent Haar rotations via normalized isotropic Gaussian quaternions."""
    q = normalize(torch.randn(n, 4, device=device, generator=generator), dim=1)
    w, x, y, z = q.unbind(dim=1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).view(n, 3, 3)


def transform(clouds, labels=None, rotation=None):
    """Row vectors. Rotate BOTH inputs and targets, THEN scale per example."""
    if rotation is not None:
        rt = rotation.transpose(1, 2)
        clouds = torch.bmm(clouds, rt)
        if labels is not None:
            labels = torch.bmm(labels[:, None], rt).squeeze(1)
    scale = clouds.abs().amax(dim=(1, 2))[:, None]
    if not (torch.isfinite(scale) & (scale > 0)).all():
        raise ValueError("Zero or nonfinite point-cloud scale")
    return clouds / scale[:, :, None], None if labels is None else labels / scale, scale
