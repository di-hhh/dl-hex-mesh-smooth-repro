"""Small synthetic CPU test with a temporary dataset and a simulated interruption."""

import csv
from pathlib import Path

import pytest
import torch

from dlhex.common import read_config, read_json
from dlhex.dataset.pipeline import produce
from dlhex.evaluate import evaluate
from dlhex.mesh.io import write_mesh
from dlhex.train import fit
from dlhex.training import checkpoint


def test_fit_resume_eval_and_integrity(grid, tmp_path, monkeypatch):
    m, _t = grid
    files = []
    cfg = read_config("configs/dataset/livesu.yaml")
    cfg["source"] = "synthetic"
    cfg["groups"] = {}
    for split, entity in [("train", "a"), ("val", "b"), ("test", "c")]:
        path = tmp_path / f"{entity}_out.mesh"
        cfg["groups"][entity] = {"type": "synthetic", "split": split}
        write_mesh(path, m)
        files.append(path)
    folder = tmp_path / "data"
    cfg["output"] = str(folder)
    produce(cfg, files)
    with pytest.raises(FileExistsError):
        produce(cfg, files)
    config = read_config("configs/training/model_a.yaml")
    config.update(data=str(folder), output=str(tmp_path / "runs"), device="cpu")
    config["training"].update(epochs=2, batch_size=1)
    config["model"].update(point_widths=[8, 16], hidden=[8])
    # Test split is unavailable during fitting. Only the CLI evaluation opens it.
    held = next((folder / "test").glob("*.npz"))
    untouched = held.read_bytes()
    held.write_bytes(b"unavailable")
    full = fit(config, subset=1)
    real_save = checkpoint.save

    def save_and_pause(path, *args):
        real_save(path, *args)
        if path.name == "last.pt":
            raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint, "save", save_and_pause)
        with pytest.raises(InterruptedError):
            fit(config, subset=1)
    previous = next(p for p in Path(config["output"]).iterdir() if p != full)
    continued = fit(config, resume=previous / "checkpoints/last.pt", subset=1)
    expected = checkpoint.read(full / "checkpoints/last.pt")
    actual = checkpoint.read(continued / "checkpoints/last.pt")
    assert expected["best"] == actual["best"]
    for key, w in expected["model"].items():
        torch.testing.assert_close(actual["model"][key], w, atol=0, rtol=0)
    assert len((continued / "metrics.csv").read_text(encoding="utf-8").splitlines()) == 3
    best = continued / "checkpoints/best.pt"
    with pytest.raises(ValueError, match="checksum"):
        evaluate(best, folder, "test", tmp_path / "bad", "cpu", 1)
    held.write_bytes(untouched)
    output = tmp_path / "eval"
    evaluate(best, folder, "test", output, "cpu", 2, False, True, True)
    with (output / "smoothing.csv").open(encoding="utf-8") as f:
        results = list(csv.DictReader(f))
    assert len(results) == 8
    assert all(float(r["max_boundary_shift"]) == 0 for r in results)
    assert read_json(output / "regression_summary.json")["loss"]["equal_mesh_draw"] >= 0
    assert len(list(output.rglob("best.mesh"))) == 8
