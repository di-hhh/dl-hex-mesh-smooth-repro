"""Three distinct incidence relations: edge, common cell, incident cells."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from .io import HexMesh

# Standard unit cube, bottom and top both CCW when viewed from +z.
CUBE = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    dtype=np.float64,
)
# Outgoing edge triplets with positive determinant on CUBE.
CORNERS = np.array(
    [[1, 3, 4], [2, 0, 5], [3, 1, 6], [0, 2, 7], [7, 5, 0], [4, 6, 1], [5, 7, 2], [6, 4, 3]]
)
FACES = np.array(
    [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
)


@dataclass(frozen=True)
class Topology:
    boundary: np.ndarray
    incident: csr_matrix
    neighbors: csr_matrix
    edge_neighbors: csr_matrix

    @property
    def movable(self):
        return np.flatnonzero(~self.boundary)


def _boundary(cells, n):
    faces = cells[:, FACES].reshape(-1, 4)
    _, inverse, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    if (counts > 2).any():
        raise ValueError("Nonmanifold face with more than two incident cells")
    inverse = inverse.ravel()
    shared = np.flatnonzero(counts[inverse] == 2)
    pairs = faces[shared[np.argsort(inverse[shared])]]
    # Each interior face must be a reversed cyclic permutation of its mate.
    start = np.argmin(pairs, axis=1)
    aligned = np.take_along_axis(pairs, (start[:, None] + np.arange(4)) % 4, axis=1)
    if not np.array_equal(aligned[::2], aligned[1::2, [0, 3, 2, 1]]):
        raise ValueError("Inconsistent face orientation or connectivity")
    boundary = np.zeros(n, dtype=bool)
    boundary[faces[counts[inverse] == 1]] = True
    return boundary


def build_topology(mesh: HexMesh) -> Topology:
    n = len(mesh.xyz)
    c = mesh.cells
    boundary = _boundary(c, n)
    incident = csr_matrix(
        (np.ones(c.size, dtype=bool), (c.ravel(), np.repeat(np.arange(len(c)), 8))),
        shape=(n, len(c)),
    )
    if (np.diff(incident.indptr) == 0).any():
        raise ValueError("Isolated vertices")
    neighbors = incident @ incident.T
    neighbors.setdiag(False)
    neighbors.eliminate_zeros()
    neighbors.sort_indices()
    edges = csr_matrix(
        (np.ones(c.size * 3, dtype=bool), (np.repeat(c.ravel(), 3), c[:, CORNERS].ravel())),
        shape=(n, n),
    )
    return Topology(boundary, incident, neighbors, edges)


def mean_edge_lengths(xyz, topo: Topology):
    """Eq. 13 uses unique incident edges, NOT all common-cell neighbors."""
    edges = topo.edge_neighbors
    sizes = np.diff(edges.indptr)
    pairs = xyz[edges.indices] - np.repeat(xyz, sizes, axis=0)
    return np.add.reduceat(np.linalg.norm(pairs, axis=1), edges.indptr[:-1]) / sizes
