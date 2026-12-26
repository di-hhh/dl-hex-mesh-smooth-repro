"""Disposable Model A test only. No full run, test split or online tracking."""

import argparse
import tempfile
from pathlib import Path

import torch

from .common import file_hash, read_config, read_json
from .dataset.storage import load_split
from .inference import load_model
from .train import device_for, fit, initialize
from .training.checkpoint import resume
from .transforms import transform


def check(cfg):
    # 128 examples, 2 epochs, 2 updates per epoch. Reset from scratch each invocation.
    with tempfile.TemporaryDirectory(prefix="dlhex-smoke-") as tmp:
        cfg["output"] = tmp
        cfg["tracking"]["mode"] = "local"
        cfg["training"].update(epochs=2, batch_size=64)
        run = fit(cfg, subset=128)
        last = run / "checkpoints/last.pt"
        device = device_for(cfg["device"])
        model, optimizer = initialize(cfg, device)
        digest = file_hash(Path(cfg["data"]) / "manifest.json")
        step, _, history = resume(last, model, optimizer, cfg, digest)
        assert step == 2 and len(history) == 2 and optimizer.state
        assert all(int(v["step"]) == 4 for v in optimizer.state.values())
        assert (run / "curves.png").stat().st_size > 0
        assert len((run / "metrics.csv").read_text(encoding="utf-8").splitlines()) == 3
        snapshot = load_model(last, device, digest)
        assert read_json(run / "environment.json")["smoke"]
        x, _ = load_split(cfg["data"], "val")
        z, _, _ = transform(torch.tensor(x[:16], device=device))
        with torch.inference_mode():
            out = snapshot(z)
            torch.testing.assert_close(out, model.eval()(z))
            torch.testing.assert_close(out, snapshot(z.flip(1)), atol=2e-5, rtol=2e-5)
        print(
            f"Smoke OK: {step} temporary epochs, 4 updates. "
            f"Peak torch allocation {max(h['peak_vram_mib'] for h in history):.1f} MiB"
        )
    assert not Path(tmp).exists()
    print("Temporary files removed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/training/model_a.yaml")
    check(read_config(parser.parse_args().config))
