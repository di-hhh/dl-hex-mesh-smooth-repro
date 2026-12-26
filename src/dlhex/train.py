"""Explicit manual entry point. Importing this module never launches training."""

import argparse
import platform
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import torch

from .common import file_hash, read_config, write_json
from .dataset.storage import load_split, manifest
from .models.model_a import model_a
from .tracking import plot_history, tracking
from .training import checkpoint
from .training.engine import epoch, load_tensors


def git_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, encoding="utf-8", stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def device_for(name):
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available. Check dlhex and the PyTorch wheel.")
    return device


def initialize(config, device):
    torch.manual_seed(config["seed"])
    model = model_a(**config["model"]).to(device)
    hp = config["training"]
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], eps=hp["adam_eps"])
    return model, opt


def fit(config, *, resume=None, subset=None):
    """Run configured training. subset is reserved for bounded, temporary smoke tests."""
    dataset = Path(config["data"])
    info = manifest(dataset)
    digest = file_hash(dataset / "manifest.json")
    if config["model"]["points"] != info["points"]:
        raise ValueError("Model width does not match dataset")
    hp = config["training"]
    device = device_for(config["device"])
    if min(hp["epochs"], hp["batch_size"]) < 1:
        raise ValueError("Batch size and epoch count must be positive")
    if subset is not None and (
        subset > 512 or hp["epochs"] > 3 or config["tracking"]["mode"] != "local"
    ):
        raise ValueError("Smoke run must use small local-only limits")
    model, opt = initialize(config, device)
    start, best, history = 0, float("inf"), []
    if resume is not None:
        start, best, history = checkpoint.resume(resume, model, opt, config, digest)
        if start >= hp["epochs"]:
            raise ValueError("Checkpoint is already complete")
        prior_best = (
            Path(resume) if history[-1]["val/loss"] == best else Path(resume).with_name("best.pt")
        )
        prior = checkpoint.read(prior_best)
        if (
            prior["history"] != history[: prior["epoch"]]
            or prior["history"][-1]["val/loss"] != best
        ):
            raise ValueError("Missing or mismatched best checkpoint for this training history")

    def data(split):
        x, y = load_split(dataset, split)
        if subset is not None:
            ids = torch.randperm(len(x), generator=torch.Generator().manual_seed(config["seed"]))[
                :subset
            ].numpy()
            x, y = x[ids], y[ids]
        return load_tensors((x, y), device)

    train, val = data("train"), data("val")
    metadata = {
        "git": git_revision(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "data_sha256": digest,
        "samples": {"train": len(train[0]), "val": len(val[0])},
        "resume": str(resume) if resume else None,
        "smoke": subset is not None,
    }
    root = Path(config["output"]) / datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
    root.mkdir(exist_ok=False, parents=True)
    if resume is not None:
        (root / "checkpoints").mkdir()
        shutil.copyfile(prior_best, root / "checkpoints/best.pt")
    write_json(root / "dataset_manifest.json", info)
    print(
        f"Run {root} | {metadata['device']} | params={metadata['parameters']} | "
        f"train={len(train[0])} val={len(val[0])} | tracking={config['tracking']['mode']}",
        flush=True,
    )
    print("Training from epoch", start + 1, "of", hp["epochs"], flush=True)
    with tracking(root, config, metadata) as log:
        for row in history:
            # New run, retain the inherited history for local comparisons.
            log(row["epoch"], {k: v for k, v in row.items() if k != "epoch"}, replay=True)
        for step in range(start + 1, hp["epochs"] + 1):
            t = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            train_m = epoch(
                model,
                train,
                hp["batch_size"],
                optimizer=opt,
                rotate=hp["rotate"],
                seed=config["seed"] + step,
            )
            val_m = epoch(model, val, hp["batch_size"])
            improved = val_m["loss"] < best
            best = min(best, val_m["loss"])
            memory = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
            stats = {
                "lr": opt.param_groups[0]["lr"],
                "val_best": best,
                "peak_vram_mib": memory / (1 << 20),
                "epoch_seconds": time.perf_counter() - t,
                **{"train/" + k: v for k, v in train_m.items()},
                **{"val/" + k: v for k, v in val_m.items()},
            }
            log(step, stats)
            history.append({"epoch": step, **stats})
            for label in ["best", "last"] if improved else ["last"]:
                checkpoint.save(
                    root / "checkpoints" / (label + ".pt"),
                    step,
                    model,
                    opt,
                    config,
                    digest,
                    best,
                    history,
                )
            print(
                f"{step:3d}/{hp['epochs']}  train={train_m['loss']:.7f}  val={val_m['loss']:.7f}  "
                f"best={best:.7f}  {stats['epoch_seconds']:.2f}s",
                flush=True,
            )
    plot_history(history, root / "curves.png")
    write_json(
        root / "summary.json",
        {
            "best_val": best,
            "epochs": len(history),
            "best_epoch": min(history, key=lambda r: r["val/loss"])["epoch"],
        },
    )
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/training/model_a.yaml")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--tracking", choices=("local", "offline", "online"))
    args = parser.parse_args()
    config = read_config(args.config)
    if args.tracking:
        config["tracking"]["mode"] = args.tracking
    fit(config, resume=args.resume)


if __name__ == "__main__":
    main()
