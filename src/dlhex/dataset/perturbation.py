"""Construct M0 from M1 (Liu Eqs. 13-15)."""

from hashlib import sha256

import numpy as np

from dlhex.mesh.topology import mean_edge_lengths


def sample_seed(seed, name, repeat):
    # Stable across OS, process, and the order in which files are enumerated.
    token = f"{seed}/{name}/{repeat}".encode("utf-8")
    return int.from_bytes(sha256(token).digest()[:8], "big")


def disturb(xyz, topo, seed, max_scale=1.0, direction="random"):
    if not np.isfinite(max_scale) or max_scale < 0:
        raise ValueError("Expected nonnegative disturbance scale")
    ids = topo.movable
    rng = np.random.default_rng(seed)
    alpha = rng.uniform(0.0, max_scale, len(ids))
    if direction == "random":
        unit = rng.normal(size=(len(ids), 3))
        unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    elif direction == "fixed_x":
        unit = np.broadcast_to([1.0, 0.0, 0.0], (len(ids), 3))
    else:
        raise ValueError(f"Unknown direction {direction}")
    disturbed = xyz.copy()
    disturbed[ids] += unit * (alpha * mean_edge_lengths(xyz, topo)[ids])[:, None]
    return disturbed
