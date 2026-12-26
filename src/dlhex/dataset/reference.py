"""Optional preparation of M1 only. This is our choice, not Liu's unpublished optimizer."""

import numpy as np
from scipy.optimize import minimize

from dlhex.mesh.topology import CORNERS, mean_edge_lengths
from dlhex.mesh.validity import orientation
from dlhex.quality import corners, nodal_quality


def shape_energy(xyz, cells, floor, target):
    """Smooth corner deficit cost and its exact vertex gradient on the active patch.

    Extend det**(2/3) linearly below a tiny per-corner floor for trial positions
    during the line search. Never use the extension in acceptance or evaluation.
    """
    pts = xyz[cells]
    e = pts[:, CORNERS] - pts[:, :, None, :]
    cof = np.cross(np.roll(e, -1, axis=2), np.roll(e, -2, axis=2))
    det = np.einsum("...i,...i->...", e[:, :, 0], cof[:, :, 0])
    norm = np.maximum(np.einsum("...ij,...ij->...", e, e), np.cbrt(floor) ** 2)
    root = np.cbrt(np.maximum(det, floor))
    num = 3 * root**2 + 2 * (det - np.maximum(det, floor)) / root
    q = num / norm
    deficit = np.maximum(target - q, 0.0)
    cost = ((1 - q) ** 2 + 10 * deficit**2).sum()
    grad_q = (cof / root[:, :, None, None] - e * q[:, :, None, None]) * (2 / norm)[:, :, None, None]
    grad_e = grad_q * (2 * (q - 1) - 20 * deficit)[:, :, None, None]
    grad = np.zeros_like(xyz)
    np.add.at(grad, cells[:, CORNERS], grad_e)
    np.add.at(grad, cells, -grad_e.sum(axis=2))
    return cost, grad


def improve_reference(mesh, topo, threshold=0.20, target=0.35, maxiter=20, bound=0.25):
    """Optimize only interior vertices from poor cells; otherwise keep [45]'s output."""
    xyz, cells = mesh.xyz, mesh.cells
    q = corners(xyz, cells)["shape"]
    poor = q < threshold
    fixed = topo.boundary[cells]
    locked = fixed & fixed[:, CORNERS].all(axis=2)
    info = {
        "poor_corners": int(poor.sum()),
        "locked_poor": int((poor & locked).sum()),
        "active": 0,
        "iterations": 0,
        "accepted_scale": 0.0,
        "max_shift": 0.0,
    }
    active = np.unique(cells[(poor & ~locked).any(axis=1)])
    active = active[~topo.boundary[active]]
    if not len(active) or not maxiter:
        return xyz.copy(), info
    info["active"] = len(active)
    patch = np.unique(topo.incident[active].indices)
    ids, conn = np.unique(cells[patch], return_inverse=True)
    conn = conn.reshape(-1, 8)
    local = np.searchsorted(ids, active)
    original = xyz[ids]
    scale = mean_edge_lengths(xyz, topo)[active, None]
    floor = corners(original, conn)["det"] * 1e-6
    if floor.min() <= 0:
        raise ValueError("Only valid reference meshes are supported")

    def coordinates(delta):
        trial = original.copy()
        trial[local] += scale * delta.reshape(-1, 3)
        return trial

    def objective(delta):
        cost, grad = shape_energy(coordinates(delta), conn, floor, target)
        return cost, (grad[local] * scale).ravel()

    zero = np.zeros(3 * len(active))
    initial = objective(zero)[0]
    res = minimize(
        objective,
        zero,
        jac=True,
        method="L-BFGS-B",
        bounds=[(-bound, bound)] * len(zero),
        options={"maxiter": maxiter},
    )
    info.update(
        iterations=int(res.nit),
        solver_reason=str(res.message),
        initial_cost=float(initial),
        final_cost=float(initial),
    )
    # Check worst and mean of affected nodes, including their other incident cells.
    affected = np.unique(topo.incident[ids].indices)
    region, region_cells = np.unique(cells[affected], return_inverse=True)
    region_cells = region_cells.reshape(-1, 8)

    def quality(p):
        scores = nodal_quality(p[region], region_cells)[0]["shape_min"]
        scores = scores[np.searchsorted(region, ids)]
        return scores.min(), scores.mean()

    worst, avg = quality(xyz)
    for step in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
        delta = step * res.x
        cost = objective(delta)[0]
        candidate = coordinates(delta)
        if cost >= initial or (orientation(candidate, conn) != 1).any():
            continue
        changed = xyz.copy()
        changed[active] = candidate[local]
        new_min, new_avg = quality(changed)
        if new_min >= worst and new_avg >= avg:
            info.update(
                accepted_scale=step,
                final_cost=float(cost),
                max_shift=float(np.linalg.norm(scale * delta.reshape(-1, 3), axis=1).max()),
            )
            return changed, info
    return xyz.copy(), info
