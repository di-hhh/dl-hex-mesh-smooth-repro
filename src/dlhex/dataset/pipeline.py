"""Produce a reusable versioned dataset without importing PyTorch."""

import argparse
import platform
from collections import Counter
from pathlib import Path

import numpy as np
import scipy

from dlhex.common import file_hash, read_config, write_json
from dlhex.mesh.io import compact, read_mesh
from dlhex.mesh.topology import build_topology
from dlhex.mesh.validity import orientation
from dlhex.quality import summarize

from .labels import relative_recovery
from .perturbation import disturb, sample_seed
from .reference import improve_reference
from .representation import point_clouds
from .sources import DIGEST, URL, livesu2015
from .splitting import assign, validate


def _save(root, path, **arrays):
    dest = root / path
    dest.parent.mkdir(exist_ok=True, parents=True)
    np.savez(dest, **arrays)
    return {"path": path, "sha256": file_hash(dest)}


def _orientation_check(xyz, cells, name):
    codes = orientation(xyz, cells)
    if (codes != 1).any():
        raise ValueError(
            f"{name}: {(codes < 0).sum()} nonpositive, {(codes == 0).sum()} unresolved. "
            "Inspect before making training labels."
        )


def process_one(src, record, cfg, root):
    name = record["name"]
    raw = read_mesh(src)
    mesh, ids = compact(raw)
    cells = mesh.cells
    topo = build_topology(mesh)
    centers = topo.movable
    degrees = np.diff(topo.neighbors.indptr)[centers]
    record.update(
        raw=src.name,
        raw_sha256=file_hash(src),
        vertices=len(ids),
        cells=len(cells),
        orphan_points=len(raw.xyz) - len(ids),
        interior=len(centers),
        neighbors={str(k): int(v) for k, v in sorted(Counter(degrees).items())},
        overflow=int((degrees > cfg["points"]).sum()),
    )
    if record["overflow"]:
        raise ValueError(f"{name}: {record['overflow']} over width, max={degrees.max()}")
    _orientation_check(mesh.xyz, cells, name)
    record["before"] = summarize(mesh.xyz, cells)
    ref, report = improve_reference(mesh, topo, **cfg["reference"])
    if not np.array_equal(mesh.xyz[topo.boundary], ref[topo.boundary]):
        raise ValueError("Reference pass moved boundary")
    if report["accepted_scale"]:
        _orientation_check(ref, cells, name)
    record["optimization"] = report
    record["after"] = summarize(ref, cells)
    graph = {}
    for key in ("incident", "neighbors", "edge_neighbors"):
        csr = getattr(topo, key)
        graph[key + "_ids"] = csr.indices
        graph[key + "_ptr"] = csr.indptr
    record["reference"] = _save(
        root,
        f"reference/{name}.npz",
        xyz=ref,
        source_xyz=mesh.xyz,
        source_ids=ids,
        cells=cells,
        boundary=topo.boundary,
        **graph,
    )
    disturbance = cfg["disturbance"].copy()
    repeats = disturbance.pop("repeats")
    if repeats < 1:
        raise ValueError("At least one draw required")
    pairs = []
    for r in range(repeats):
        seed = sample_seed(cfg["seed"], name, r)
        initial = disturb(ref, topo, seed, **disturbance)
        labels = relative_recovery(initial, ref, topo.neighbors)[centers].astype(np.float32)
        clouds = point_clouds(initial, topo.neighbors, centers, cfg["points"])
        if (
            not np.isfinite(labels).all()
            or not np.isfinite(clouds).all()
            or (np.abs(clouds).max((1, 2)) == 0).any()
        ):
            raise ValueError(f"Nonfinite or degenerate point cloud: {name}")
        pair = _save(
            root,
            f"{record['split']}/{name}-{r}.npz",
            initial=initial,
            clouds=clouds,
            labels=labels,
            centers=centers,
        )
        # Keep inverted disturbed examples. Never use their shape as regression label.
        pair.update(seed=seed, repeat=r, quality=summarize(initial, cells))
        pairs.append(pair)
    record["pairs"] = pairs
    print(
        f"{name:24s} {record['split']:6s} n={len(centers):6d} "
        f"max_nbr={degrees.max():2d} min_shape={record['before']['shape_min']['min']:.5f}"
        f" -> {record['after']['shape_min']['min']:.5f}",
        flush=True,
    )


def produce(cfg, paths):
    plan = assign(paths, cfg["groups"])
    root = Path(cfg["output"])
    if root.exists():
        raise FileExistsError(f"Dataset already exists: {root}. Choose a new output version.")
    staging = root.with_name(root.name + ".building")
    staging.mkdir(parents=True, exist_ok=False)
    for src, record in zip(sorted(paths), plan, strict=True):
        process_one(src, record, cfg, staging)
    counts = Counter()
    for mesh in plan:
        counts[mesh["split"]] += mesh["interior"] * len(mesh["pairs"])
    info = {
        "version": 1,
        "source_url": URL,
        "source_zip_sha256": DIGEST,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "config": cfg,
        "meshes": plan,
        "samples": dict(counts),
        "entities": validate(plan),
        "points": cfg["points"],
    }
    write_json(staging / "manifest.json", info)
    staging.rename(root)
    print(f"Dataset ready: {root}, {sum(counts.values())} pairs, {dict(counts)}")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dataset/livesu.yaml")
    args = parser.parse_args()
    config = read_config(args.config)
    sources = {"livesu2015": livesu2015}
    paths = sources[config["source"]](Path("data/raw"))
    produce(config, paths)


if __name__ == "__main__":
    main()
