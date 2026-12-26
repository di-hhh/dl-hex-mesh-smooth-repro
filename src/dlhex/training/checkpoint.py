import os
from pathlib import Path

import torch


def save(path, epoch, model, optimizer, config, manifest_hash, best, history):
    """Replace atomically so interruption never truncates the previous checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config,
            "data_sha256": manifest_hash,
            "best": best,
            "history": history,
        },
        tmp,
    )
    os.replace(tmp, path)


def read(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def resume(path, model, optimizer, config, manifest_hash):
    state = read(path)
    if manifest_hash != state["data_sha256"]:
        raise ValueError("Resume refused: dataset manifest changed")
    for key in ("seed", "model", "training"):
        if state["config"][key] != config[key]:
            raise ValueError(f"Resume refused: different {key}")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    return state["epoch"], state["best"], state["history"]
