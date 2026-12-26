"""Liu Table I: evaluate at corners, then reduce incident corners at each mesh node."""

import numpy as np

from .mesh.topology import CORNERS

METRICS = ("shape_min", "shape_ave", "skew_min", "skew_ave", "angle_min", "angle_max")


def corners(xyz, cells):
    """Signed shape/skew and raw radian angles. Edges follow right-handed MEDIT order."""
    pts = np.asarray(xyz, dtype=np.float64)[cells]
    edges = pts[:, CORNERS] - pts[:, :, None, :]
    a, b, c = np.moveaxis(edges, -2, 0)
    det = np.einsum("...i,...i->...", np.cross(a, b), c)
    sq = np.einsum("...i,...i->...", edges, edges)
    lengths = np.sqrt(sq)
    factor = np.sign(det) * np.cbrt(det) ** 2
    shape = np.divide(3 * factor, sq.sum(-1), out=np.zeros_like(det), where=sq.sum(-1) > 0)
    denom = lengths.prod(-1)
    sj = np.divide(det, denom, out=np.zeros_like(det), where=denom > 0)
    skew = np.sign(sj) * np.cbrt(sj) ** 2
    unit = np.divide(
        edges, lengths[..., None], out=np.zeros_like(edges), where=lengths[..., None] > 0
    )
    cos = np.einsum("...i,...i->...", unit, np.roll(unit, 1, axis=-2))
    angles = np.arccos(np.clip(cos, -1, 1))
    return {
        "det": det,
        "scaled_jacobian": sj,
        "shape": shape,
        "skew": skew,
        "angle_min": np.where(denom > 0, angles.min(-1), 0.0),
        "angle_max": np.where(denom > 0, angles.max(-1), np.pi),
    }


def nodal_quality(xyz, cells, chunk_size=16384):
    """Use Table I's magnitude harmonic averages, even for inverted corners.

    A zero incident quality gives harmonic mean zero. Minima retain the signs.
    """
    n = len(xyz)
    degree = np.bincount(cells.ravel(), minlength=n)
    if (degree == 0).any():
        raise ValueError("Remove isolated vertices before quality evaluation")
    result = {k: np.full(n, np.inf) for k in ("shape_min", "skew_min", "angle_min")}
    result["angle_max"] = np.zeros(n)
    reciprocal = {k: np.zeros(n) for k in ("shape", "skew")}
    counts = {"negative_corners": 0, "negative_cells": 0, "zero_corners": 0, "zero_cells": 0}
    for start in range(0, len(cells), chunk_size):
        batch = cells[start : start + chunk_size]
        val = corners(xyz, batch)
        for key in ("shape", "skew"):
            q = val[key]
            np.minimum.at(result[key + "_min"], batch, q)
            inv = np.divide(1.0, np.abs(q), out=np.full_like(q, np.inf), where=q != 0)
            np.add.at(reciprocal[key], batch, inv)
        np.minimum.at(result["angle_min"], batch, val["angle_min"])
        np.maximum.at(result["angle_max"], batch, val["angle_max"])
        for label, mask in (("negative", val["det"] < 0), ("zero", val["det"] == 0)):
            counts[label + "_corners"] += int(mask.sum())
            counts[label + "_cells"] += int(mask.any(axis=1).sum())
    for key, values in reciprocal.items():
        result[key + "_ave"] = degree / values
    return result, counts


def summarize(xyz, cells):
    values, counts = nodal_quality(xyz, cells)
    return {
        **counts,
        **{
            k: {"min": float(a.min()), "mean": float(a.mean()), "max": float(a.max())}
            for k, a in values.items()
        },
    }
