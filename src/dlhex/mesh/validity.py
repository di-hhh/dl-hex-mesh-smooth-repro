"""Local orientation checks on linear eight-node hexes, independent of Table I.

det J of a trilinear map has degree <= 2 in EACH variable. Reconstruct its
tensor Bernstein coefficients from 3x3x3 samples. The minimum coefficient
bounds the polynomial from below. Subdivide ambiguous boxes with de Casteljau.
This floating-point screen does not check global self-intersection.
"""

from itertools import product

import numpy as np

from .topology import CUBE

# Given p(0), p(.5), p(1): the middle coefficient is 2p(.5) - (p(0)+p(1))/2.
_TO_BERNSTEIN = np.array([[1.0, 0, 0], [-0.5, 2, -0.5], [0, 0, 1.0]])
_TRANSFORM = np.kron(np.kron(_TO_BERNSTEIN, _TO_BERNSTEIN), _TO_BERNSTEIN)


def _derivatives():
    uvw = np.array(list(product([0.0, 0.5, 1.0], repeat=3)))
    basis = np.where(CUBE[None, :, :] == 1, uvw[:, None, :], 1 - uvw[:, None, :])
    return np.stack(
        [
            (2 * CUBE[:, i] - 1) * basis[:, :, (i + 1) % 3] * basis[:, :, (i + 2) % 3]
            for i in range(3)
        ],
        axis=1,
    )


_DERIV = _derivatives()


def _split(box):
    boxes = [box]
    for axis in range(3):
        children = []
        for coeff in boxes:
            a, b, c = np.moveaxis(coeff, axis, 0)
            mid = (a + 2 * b + c) * 0.25
            children.extend(
                [
                    np.stack((a, (a + b) * 0.5, mid), axis=axis),
                    np.stack((mid, (b + c) * 0.5, c), axis=axis),
                ]
            )
        boxes = children
    return boxes


def _check(box, tol, depth):
    if box.min() > tol:
        return 1
    if box[::2, ::2, ::2].min() <= 0:
        return -1
    if depth == 0 or box.max() <= tol:
        return 0
    status = 1
    for b in _split(box):
        status = min(status, _check(b, tol, depth - 1))
        if status < 0:
            break
    return status


def orientation(xyz, cells, max_depth=5, chunk_size=4096):
    """Return per-cell +1 (positive bound), -1 (nonpositive sample), 0 (unresolved)."""
    status = np.zeros(len(cells), np.int8)
    for start in range(0, len(cells), chunk_size):
        c = cells[start : start + chunk_size]
        p = xyz[c].astype(np.float64)
        p -= p[:, :1].copy()
        j = np.einsum("sdi,nij->nsdj", _DERIV, p)
        det = np.einsum("nsi,nsi->ns", np.cross(j[:, :, 0], j[:, :, 1]), j[:, :, 2])
        coeff = det @ _TRANSFORM.T
        scale = np.max(np.abs(p), axis=(1, 2))
        tol = 1e-12 * scale**3
        values = status[start : start + len(c)]
        values[coeff.min(1) > tol] = 1
        values[det.min(1) <= 0] = -1
        for i in np.flatnonzero(values == 0):
            values[i] = _check(coeff[i].reshape(3, 3, 3), tol[i], max_depth)
    return status
