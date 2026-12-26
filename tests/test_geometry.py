import numpy as np
import pytest

from dlhex.dataset.reference import improve_reference, shape_energy
from dlhex.mesh.io import HexMesh, compact, read_mesh, write_mesh
from dlhex.mesh.topology import CUBE, build_topology, mean_edge_lengths
from dlhex.mesh.validity import orientation
from dlhex.quality import corners, nodal_quality, summarize

CELL = np.arange(8)[None, :]


def test_incidence_and_io(grid, tmp_path):
    m, t = grid
    np.testing.assert_equal(t.movable, [13])
    assert t.boundary.sum() == 26
    assert t.edge_neighbors[13].nnz == 6
    assert t.neighbors[13].nnz == 26
    assert t.incident[13].nnz == 8
    np.testing.assert_allclose(mean_edge_lengths(m.xyz, t), 1.0)
    path = tmp_path / "六面体.mesh"
    write_mesh(path, m)
    copy = read_mesh(path)
    np.testing.assert_equal(copy.xyz, m.xyz)
    np.testing.assert_equal(copy.cells, m.cells)
    with pytest.raises(ValueError, match="Unsupported"):
        path.write_text("Tetrahedra\n1\n1 2 3 4 1", encoding="utf-8")
        read_mesh(path)


def test_invalid_connectivity(grid):
    m, _ = grid
    with pytest.raises(ValueError, match="Duplicate"):
        HexMesh(m.xyz, np.vstack((m.cells, m.cells)))
    broken = m.cells.copy()
    broken[0] = broken[0, [1, 0, 3, 2, 5, 4, 7, 6]]
    with pytest.raises(ValueError, match="orientation"):
        build_topology(HexMesh(m.xyz, broken))
    orphan = HexMesh(np.vstack(([11.0, 12.0, 13.0], m.xyz)), m.cells + 1)
    with pytest.raises(ValueError, match="Isolated"):
        build_topology(orphan)
    restored, ids = compact(orphan)
    np.testing.assert_equal(restored.cells, m.cells)
    np.testing.assert_equal(ids, np.arange(1, 28))


def test_table_i(grid):
    m, _ = grid
    q, counts = nodal_quality(m.xyz, m.cells, chunk_size=1)
    assert sum(counts.values()) == 0
    for key, values in q.items():
        np.testing.assert_allclose(values, np.pi / 2 if key.startswith("angle") else 1.0)
    box = CUBE * [2.0, 1.0, 1.0]
    q = corners(box, CELL)
    np.testing.assert_allclose(q["det"], 2.0)
    np.testing.assert_allclose(q["skew"], 1.0)
    np.testing.assert_allclose(q["shape"], 3 * 2 ** (2 / 3) / 6)
    changed = m.xyz.copy()
    changed[13] += [0.1, 0.3, -0.2]
    q, _ = nodal_quality(changed, m.cells)
    for key in ("shape", "skew"):
        individual = corners(changed, m.cells)[key][m.cells == 13]
        np.testing.assert_allclose(q[key + "_ave"][13], 8 / (1 / individual).sum())
        assert q[key + "_min"][13] == individual.min()


def test_reflected_and_flat():
    reflected = CUBE * [1, 1, -1]
    s = summarize(reflected, CELL)
    assert s["negative_corners"] == 8 and s["negative_cells"] == 1
    assert s["shape_min"]["min"] == s["skew_min"]["min"] == -1.0
    assert s["shape_ave"]["mean"] == 1.0
    flat = CUBE * [1, 1, 0]
    s = summarize(flat, CELL)
    assert s["zero_corners"] == 8 and s["zero_cells"] == 1
    assert s["shape_ave"]["min"] == s["skew_min"]["min"] == 0.0
    assert orientation(flat, CELL)[0] == -1


def test_positive_corners_can_hide_foldover():
    xyz = (
        np.array(
            [
                [1, -3, -1],
                [4, -1, 3],
                [7, 6, -2],
                [-3, 1, -3],
                [2, 2, 4],
                [4, -2, 6],
                [4, 7, 7],
                [3, 5, 7],
            ]
        )
        / 4
    )
    assert corners(xyz, CELL)["det"].min() > 0
    assert orientation(xyz, CELL)[0] == -1
    assert orientation(CUBE, CELL)[0] == 1


def test_reference_gradient_and_constraints(grid):
    m, t = grid
    xyz = m.xyz.copy()
    xyz[13] += [0.55, 0.1, -0.1]
    floor = corners(xyz, m.cells)["det"] * 1e-6
    delta = np.random.default_rng(54).normal(size=xyz.shape)
    _, g = shape_energy(xyz, m.cells, floor, 0.7)

    def f(a):
        return shape_energy(xyz + delta * a, m.cells, floor, 0.7)[0]

    np.testing.assert_allclose((f(1e-6) - f(-1e-6)) / 2e-6, (g * delta).sum(), rtol=1e-6)
    better, info = improve_reference(HexMesh(xyz, m.cells), t, threshold=0.99)
    assert info["accepted_scale"] > 0
    assert orientation(better, m.cells).min() == 1
    np.testing.assert_equal(better[t.boundary], xyz[t.boundary])
    assert corners(better, m.cells)["shape"].min() > corners(xyz, m.cells)["shape"].min()
