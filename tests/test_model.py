import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dlhex.inference import PointMover
from dlhex.models.model_a import model_a
from dlhex.smoothing import laplacian, smooth
from dlhex.tracking import tracking
from dlhex.training.losses import displacement_mse
from dlhex.transforms import rotations, transform


def test_pointnet_architecture():
    torch.manual_seed(23)
    m = model_a()
    assert sum(p.numel() for p in m.parameters()) == 810115
    x = torch.randn(4, 50, 3)
    x[:, 28:] = 0
    assert m.encoder(x).shape == (4, 50, 1024)
    assert m(x).shape == (4, 3)
    torch.testing.assert_close(m(x), m(x[:, torch.randperm(50)]), rtol=1e-5, atol=1e-6)
    # Normalization of one point is independent of another point.
    torch.testing.assert_close(
        m.encoder(x)[:, 0], m.encoder(x.clone().index_fill_(1, torch.tensor([5]), 10))[:, 0]
    )
    with pytest.raises(ValueError):
        m(x[:, :49])


def test_rotation_and_normalization():
    x = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 6.0, 8.0], [0.0, 0.0, 0.0]]]).repeat(8, 1, 1)
    y = x[:, 0]
    r = rotations(8, "cpu", torch.Generator().manual_seed(1234))
    torch.testing.assert_close(r @ r.mT, torch.eye(3).expand_as(r))
    torch.testing.assert_close(torch.det(r), torch.ones(8))
    assert not torch.equal(r[0], r[1])
    z, t, s = transform(x, y, r)
    torch.testing.assert_close(z[:, 0], t)
    torch.testing.assert_close(z.abs().amax((1, 2)), torch.ones(8))
    torch.testing.assert_close((z * s[:, :, None]) @ r, x)
    torch.testing.assert_close(transform(5 * x, 5 * y, r)[1], t)
    assert torch.equal(z[:, -1], torch.zeros_like(t))
    with pytest.raises(ValueError):
        transform(torch.zeros_like(x))
    assert displacement_mse(torch.ones(2, 3), torch.zeros(2, 3)).item() == 3.0


def test_smoothing_and_baseline(grid):
    m, t = grid
    point = PointMover(model_a())
    pred = point(m.xyz, t)
    np.testing.assert_allclose(point(m.xyz * 2 + 4, t), pred * 2, atol=1e-6)

    # Moving away from the cube worsens its worst quality and should stop at step one.
    def bad(xyz, topo):
        return np.array([[0.2, 0, 0]])

    best, k, history = smooth(m, t, bad, 3, stop_on_drop=True)
    assert k == 0 and len(history) == 2
    np.testing.assert_equal(best, m.xyz)
    assert history[1]["max_boundary_shift"] == 0
    m.xyz[13, 0] += 0.3
    best, k, history = smooth(m, t, laplacian, 3)
    assert k == 1 and len(history) == 4
    np.testing.assert_allclose(best[13], [1.0, 1.0, 1.0])
    np.testing.assert_equal(best[t.boundary], m.xyz[t.boundary])


@pytest.mark.parametrize("mode", ["online", "offline", "local"])
def test_optional_logger_without_network(mode, tmp_path, monkeypatch):
    calls = []

    class Run:
        def log(self, data, step):
            calls.append((data, step))

        def finish(self):
            calls.append("finish")

    def start(**kwargs):
        calls.append(kwargs["mode"])
        return Run()

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=start, Settings=lambda **kw: kw))
    config = {
        "training": {},
        "model": {},
        "tracking": {"project": "dummy", "mode": mode},
        "seed": 1,
    }
    with tracking(tmp_path, config, {"data_sha256": "a"}) as log:
        log(1, {"score": 2.5})
    assert (tmp_path / "metrics.csv").read_text(encoding="utf-8").splitlines()[1] == "1,2.5"
    assert calls == ([] if mode == "local" else [mode, ({"score": 2.5}, 1), "finish"])
