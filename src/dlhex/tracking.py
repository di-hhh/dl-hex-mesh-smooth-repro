"""CSV + JSONL always. W&B is optional and never imported in local mode."""

import csv
import json
from contextlib import contextmanager
from pathlib import Path

from .common import write_json


class LocalLogger:
    def __init__(self, root):
        self.root = Path(root)

    def log(self, step, metrics):
        row = {"epoch": step, **metrics}
        dest = self.root / "metrics.csv"
        first = not dest.exists()
        with dest.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if first:
                writer.writeheader()
            writer.writerow(row)
        with (self.root / "metrics.jsonl").open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")


@contextmanager
def tracking(root, config, metadata):
    local = LocalLogger(root)
    write_json(root / "config.json", config)
    write_json(root / "environment.json", metadata)
    wandb_run = None
    mode = config["tracking"]["mode"]
    if mode not in ("local", "offline", "online"):
        raise ValueError("Unsupported tracking mode")
    if mode != "local":
        import wandb

        wandb_run = wandb.init(
            project=config["tracking"]["project"],
            name=root.name,
            dir=str(root.resolve()),
            mode=mode,
            settings=wandb.Settings(disable_git=True, disable_code=True, console="off"),
            config={
                "training": config["training"],
                "model": config["model"],
                "seed": config["seed"],
                "dataset": metadata["data_sha256"],
            },
        )

    def log(step, metrics, *, replay=False):
        local.log(step, metrics)
        if wandb_run is not None and not replay:
            wandb_run.log(metrics, step=step)

    try:
        yield log
    except BaseException:
        if wandb_run is not None:
            wandb_run.finish(exit_code=1)
        raise
    else:
        if wandb_run is not None:
            wandb_run.finish()


def plot_history(history, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for axis, key, title in zip(
        axes,
        ("loss", "mae_component"),
        ("Squared displacement error (Eq. 12)", "Mean absolute error per component"),
        strict=True,
    ):
        for phase in ("train", "val"):
            axis.plot(
                [row["epoch"] for row in history],
                [row[phase + "/" + key] for row in history],
                marker="." if len(history) < 3 else None,
                label=phase,
            )
        axis.set(title=title, xlabel="Epoch", ylabel="Normalized error")
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)
