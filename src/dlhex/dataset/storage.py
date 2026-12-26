"""Read/check immutable dataset versions. Accept independent numpy-only clients."""

from pathlib import Path

import numpy as np

from dlhex.common import file_hash, read_json

from .splitting import validate


def manifest(folder):
    info = read_json(Path(folder) / "manifest.json")
    if info["version"] != 1:
        raise ValueError("Incompatible dataset version")
    validate(info["meshes"])
    return info


def checked_npz(folder, record):
    path = Path(folder) / record["path"]
    if file_hash(path) != record["sha256"]:
        raise ValueError(f"Dataset checksum mismatch: {path}")
    return np.load(path, allow_pickle=False)


def load_split(folder, split):
    """Load just this split (no reference coordinates or other splits) for regression."""
    meta = manifest(folder)
    points = meta["points"]
    size = meta["samples"][split]
    x = np.empty((size, points, 3), np.float32)
    y = np.empty((size, 3), np.float32)
    offset = 0
    for mesh in meta["meshes"]:
        if mesh["split"] != split:
            continue
        for pair in mesh["pairs"]:
            with checked_npz(folder, pair) as data:
                end = offset + len(data["centers"])
                x[offset:end] = data["clouds"]
                y[offset:end] = data["labels"]
            offset = end
    if offset != size or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"Invalid {split} arrays")
    return x, y
