"""Synchronous internal-vertex updates and measurement, independent of torch."""

from time import perf_counter

import numpy as np

from .quality import summarize


def laplacian(xyz, topology):
    ids = topology.movable
    edges = topology.edge_neighbors[ids]
    return (edges @ xyz) / np.diff(edges.indptr)[:, None] - xyz[ids]


def smooth(mesh, topology, mover, steps, stop_on_drop=False):
    """Return the best worst-node iterate (including step 0) and the observed trace.

    No line search, clipping, quality-based ranking or per-move gating in Model A.
    """
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    centers = topology.movable
    xyz = mesh.xyz.copy()
    best_xyz = xyz.copy()
    best_score = -np.inf
    best_step = 0
    history = []
    total = 0.0
    for step in range(steps + 1):
        t = perf_counter()
        shift = np.zeros_like(xyz[centers])
        if step:
            shift = mover(xyz, topology)
            if shift.shape != (len(centers), 3) or not np.isfinite(shift).all():
                raise ValueError("Mover returned invalid displacements")
            xyz[centers] += shift
        update_time = perf_counter() - t
        q = summarize(xyz, mesh.cells)
        score = q["shape_min"]["min"]
        if score > best_score:
            best_step, best_score, best_xyz = step, score, xyz.copy()
        boundary = topology.boundary
        boundary_delta = np.linalg.norm(xyz[boundary] - mesh.xyz[boundary], axis=1)
        move = np.linalg.norm(shift, axis=1)
        elapsed = perf_counter() - t
        total += elapsed
        history.append(
            {
                "iteration": step,
                "update_seconds": update_time,
                "elapsed_seconds": total,
                "max_boundary_shift": float(boundary_delta.max(initial=0.0)),
                "mean_inner_step": float(move.mean()) if len(move) else 0.0,
                "max_inner_step": float(move.max(initial=0.0)),
                "quality": q,
            }
        )
        if step and stop_on_drop and score < history[-2]["quality"]["shape_min"]["min"]:
            break
    return best_xyz, best_step, history
