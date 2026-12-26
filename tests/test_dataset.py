import numpy as np
import pytest

from dlhex.dataset.labels import relative_recovery
from dlhex.dataset.perturbation import disturb, sample_seed
from dlhex.dataset.representation import point_clouds
from dlhex.dataset.splitting import validate


def test_motion_and_cloud(grid):
    m, t = grid
    x = disturb(m.xyz, t, 8, direction="fixed_x")
    np.testing.assert_equal(x[t.boundary], m.xyz[t.boundary])
    assert 1 < x[13, 0] < 2
    np.testing.assert_equal(x[:, 1:], m.xyz[:, 1:])
    label = relative_recovery(x, m.xyz, t.neighbors)
    np.testing.assert_allclose(label[13], (m.xyz[13] - x[13]) * 26 / 27)
    # Adding the same translation to every recovery vector cancels out.
    np.testing.assert_allclose(label, relative_recovery(x, m.xyz + 4, t.neighbors), atol=1e-13)
    cloud = point_clouds(x, t.neighbors, t.movable, 50)
    assert cloud.shape == (1, 50, 3)
    np.testing.assert_allclose(cloud[0, :26], x[t.neighbors[13].indices] - x[13])
    np.testing.assert_equal(cloud[0, 26:], 0)
    with pytest.raises(ValueError, match="truncation"):
        point_clouds(x, t.neighbors, t.movable, 25)


def test_disturbance_seeds(grid):
    m, t = grid

    def draw(key):
        return disturb(m.xyz, t, sample_seed(123, "cube", key))

    np.testing.assert_equal(draw(0), draw(0))
    assert not np.array_equal(draw(0), draw(1))
    assert np.linalg.norm(draw(0) - m.xyz) <= 1
    np.testing.assert_equal(disturb(m.xyz, t, 10, max_scale=0), m.xyz)


def test_entity_split():
    plan = [{"name": s, "entity": s, "split": s} for s in ["train", "val", "test"]]
    assert validate(plan) == {"train": 1, "val": 1, "test": 1}
    with pytest.raises(ValueError, match="leakage"):
        validate(plan + [{"name": "train_stresstest", "entity": "train", "split": "test"}])
