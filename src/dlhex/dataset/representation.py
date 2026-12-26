"""Map current coordinates to Liu point clouds. No torch dependency."""

import numpy as np


def point_clouds(xyz, neighbors, centers, width):
    """Eqs. 6,7,11. Rows are common-cell neighbors; no self point; zero-padded."""
    degrees = np.diff(neighbors.indptr)[centers]
    if not len(degrees) or degrees.min() < 1:
        raise ValueError("No movable nodes or empty neighborhood")
    if degrees.max() > width:
        raise ValueError(
            f"{int((degrees > width).sum())} neighborhoods exceed {width}, "
            f"maximum {degrees.max()}. No truncation applied."
        )
    clouds = np.zeros((len(centers), width, 3), np.float32)
    for i in range(0, len(centers), 8192):
        idx = centers[i : i + 8192]
        sub = neighbors[idx]
        row = np.repeat(np.arange(len(idx)), np.diff(sub.indptr))
        rank = np.arange(len(row)) - sub.indptr[row]
        clouds[i + row, rank] = xyz[sub.indices] - xyz[idx[row]]
    return clouds
