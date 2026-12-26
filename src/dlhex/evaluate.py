"""Manual post-training regression and mesh-level evaluation. No weight updates."""

import argparse
import csv
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .common import file_hash, write_json
from .dataset.perturbation import disturb, sample_seed
from .dataset.storage import checked_npz, manifest
from .inference import PointMover, load_model
from .mesh.io import HexMesh, write_mesh
from .mesh.topology import build_topology
from .mesh.validity import orientation
from .quality import nodal_quality, summarize
from .smoothing import laplacian, smooth
from .training.engine import epoch, load_tensors


def _write_csv(dest, rows):
    with dest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _flatten(row):
    q = row["quality"]
    out = {k: v for k, v in row.items() if k != "quality"}
    for k, v in q.items():
        if isinstance(v, dict):
            out.update({f"{k}_{stat}": x for stat, x in v.items()})
        else:
            out[k] = v
    return out


def _trace(dest, initial, cells, topo, mover, steps, stop_on_drop):
    dest.mkdir(parents=True, exist_ok=False)
    mesh = HexMesh(initial, cells)
    best, k, rows = smooth(mesh, topo, mover, steps, stop_on_drop)
    _write_csv(dest / "iterations.csv", [_flatten(row) for row in rows])
    write_mesh(dest / "best.mesh", HexMesh(best, cells))
    np.savez(dest / "best_quality.npz", **nodal_quality(best, cells)[0])
    validity = orientation(best, cells)
    return {
        "step": k,
        "evaluated_steps": len(rows) - 1,
        "worst_shape": rows[k]["quality"]["shape_min"]["min"],
        "mean_shape": rows[k]["quality"]["shape_min"]["mean"],
        "negative_cells": rows[k]["quality"]["negative_cells"],
        "nonpositive_sample_cells": int((validity < 0).sum()),
        "unresolved_cells": int((validity == 0).sum()),
        "max_boundary_shift": max(r["max_boundary_shift"] for r in rows),
        "max_shift_from_input": float(np.linalg.norm(best - initial, axis=1).max()),
        "seconds_to_best": rows[k]["elapsed_seconds"],
        "seconds_total": rows[-1]["elapsed_seconds"],
    }


def evaluate(
    checkpoint,
    folder,
    split,
    output,
    device="cuda",
    steps=10,
    stop_on_drop=False,
    generalization=False,
    compare_laplacian=False,
):
    digest = file_hash(folder / "manifest.json")
    meta = manifest(folder)
    model = load_model(checkpoint, device, expected_digest=digest)
    movers = {"model_a": PointMover(model)}
    if compare_laplacian:
        movers["laplacian"] = laplacian
    output.mkdir(exist_ok=False, parents=True)
    options = {
        "checkpoint_sha256": file_hash(checkpoint),
        "data_sha256": digest,
        "split": split,
        "device": device,
        "methods": list(movers),
        "steps": steps,
        "stop_on_drop": stop_on_drop,
        "generalization": generalization,
    }
    write_json(output / "evaluation.json", options)
    comparison = []
    regression = []
    for rec in meta["meshes"]:
        if rec["split"] != split:
            continue
        with checked_npz(folder, rec["reference"]) as ref:
            xyz, cells = ref["xyz"], ref["cells"]
        topo = build_topology(HexMesh(xyz, cells))
        name = rec["name"]
        write_json(output / name / "reference.json", summarize(xyz, cells))
        np.savez(output / name / "reference_quality.npz", **nodal_quality(xyz, cells)[0])
        for pair in rec["pairs"]:
            r = pair["repeat"]
            with checked_npz(folder, pair) as batch:
                original = batch["initial"]
                tensors = load_tensors((batch["clouds"], batch["labels"]), device)
            result = epoch(model, tensors, 128)
            regression.append({"mesh": name, "draw": r, "n": len(tensors[0]), **result})
            del tensors
            scenarios = {"original": original}
            if generalization:
                # Keep alpha's random fraction paired across scales/directions.
                seed = sample_seed(meta["config"]["seed"], name, r)
                for label, scale, direction in [
                    ("small", 0.5, "random"),
                    ("large", 1.5, "random"),
                    ("fixed-x", 1.0, "fixed_x"),
                ]:
                    scenarios[label] = disturb(xyz, topo, seed, scale, direction)
            for label, initial in scenarios.items():
                base = output / name / f"{r}-{label}"
                base.mkdir()
                np.savez(base / "input_quality.npz", **nodal_quality(initial, cells)[0])
                for method, mover in movers.items():
                    stats = _trace(base / method, initial, cells, topo, mover, steps, stop_on_drop)
                    comparison.append(
                        {"mesh": name, "draw": r, "case": label, "method": method, **stats}
                    )
                    print(
                        f"{name} {label} {method}: best={stats['step']} "
                        f"worst={stats['worst_shape']:.6f} negative={stats['negative_cells']}",
                        flush=True,
                    )
    _write_csv(output / "regression.csv", regression)
    _write_csv(output / "smoothing.csv", comparison)
    write_json(
        output / "regression_summary.json",
        {
            field: {
                "sample_weighted": float(
                    np.average(
                        [row[field] for row in regression], weights=[row["n"] for row in regression]
                    )
                ),
                "equal_mesh_draw": float(np.mean([row[field] for row in regression])),
            }
            for field in ("loss", "mse_component", "mae_component", "mean_l2_original_units")
        },
    )
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/processed/liu-a-v1"))
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stop-on-drop", action="store_true")
    parser.add_argument("--generalization", action="store_true")
    parser.add_argument("--compare-laplacian", action="store_true")
    args = parser.parse_args()
    output = Path("runs/evaluation") / datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
    evaluate(
        args.checkpoint,
        args.data,
        args.split,
        output,
        args.device,
        args.steps,
        args.stop_on_drop,
        args.generalization,
        args.compare_laplacian,
    )


if __name__ == "__main__":
    main()
