"""Re-check published local arrays against source, graph and the paper's definitions."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from dlhex.common import file_hash
from dlhex.mesh.io import HexMesh, compact, read_mesh
from dlhex.mesh.topology import build_topology
from dlhex.mesh.validity import orientation

from .perturbation import disturb, sample_seed
from .storage import checked_npz, manifest


def verify(folder):
    root = Path(folder)
    doc = manifest(root)
    cfg = doc["config"]
    samples = Counter()
    for rec in doc["meshes"]:
        name = rec["name"]
        src = Path("data/raw/models") / rec["raw"]
        if file_hash(src) != rec["raw_sha256"]:
            raise ValueError(f"Source mismatch: {src}")
        mesh, ids = compact(read_mesh(src))
        with checked_npz(root, rec["reference"]) as ref:
            np.testing.assert_array_equal(ids, ref["source_ids"])
            np.testing.assert_array_equal(mesh.cells, ref["cells"])
            np.testing.assert_array_equal(mesh.xyz, ref["source_xyz"])
            xyz = ref["xyz"]
            topo = build_topology(HexMesh(xyz, mesh.cells))
            fixed = topo.boundary
            np.testing.assert_array_equal(ref["boundary"], fixed)
            np.testing.assert_array_equal(xyz[fixed], mesh.xyz[fixed])
            for key in ("neighbors", "incident", "edge_neighbors"):
                np.testing.assert_array_equal(getattr(topo, key).indices, ref[key + "_ids"])
                np.testing.assert_array_equal(getattr(topo, key).indptr, ref[key + "_ptr"])
            np.testing.assert_array_equal(orientation(xyz, mesh.cells), 1)
        for pair in rec["pairs"]:
            seed = sample_seed(cfg["seed"], name, pair["repeat"])
            noise = cfg["disturbance"]
            with checked_npz(root, pair) as batch:
                centers = batch["centers"]
                initial = batch["initial"]
                clouds = batch["clouds"]
                labels = batch["labels"]
                np.testing.assert_equal(pair["seed"], seed)
                np.testing.assert_array_equal(centers, topo.movable)
                np.testing.assert_array_equal(initial[fixed], xyz[fixed])
                np.testing.assert_allclose(
                    initial,
                    disturb(xyz, topo, seed, noise["max_scale"], noise["direction"]),
                    rtol=1e-13,
                    atol=1e-13,
                )
                np.testing.assert_equal(clouds.shape, (len(centers), doc["points"], 3))
                # Independent vectorized reconstruction via neighbor rows.
                v = xyz - initial
                for offset in range(0, len(centers), 4096):
                    sl = slice(offset, offset + 4096)
                    c = centers[sl]
                    sub = topo.neighbors[c].tocoo()
                    cnt = np.bincount(sub.row)
                    expected = np.zeros_like(clouds[sl])
                    cols = np.arange(len(sub.row)) - np.repeat(cnt.cumsum() - cnt, cnt)
                    expected[sub.row, cols] = initial[sub.col] - initial[c[sub.row]]
                    np.testing.assert_array_equal(clouds[sl], expected)
                    sums = v[c].copy()
                    np.add.at(sums, sub.row, v[sub.col])
                    np.testing.assert_allclose(
                        labels[sl], v[c] - sums / (cnt[:, None] + 1), rtol=1e-6, atol=1e-7
                    )
                samples[rec["split"]] += len(centers)
        print(name, "verified", flush=True)
    np.testing.assert_equal(dict(samples), doc["samples"])
    print("Complete:", dict(samples))


def summary(folder):
    root = Path(folder)
    doc = manifest(root)
    rows = [
        "# Model A 数据审计",
        "",
        (
            "来源为 Livesu 等人 2015 年的公开输出。"
            "表中 Shape 是全体节点的最小角点形状指标再取全网最差值。"
            "负角单元表示至少有一个角点行列式为负的单元。扰动后的负角单元保留为输入。"
        ),
        "",
        f"清单 SHA-256 为 `{file_hash(root / 'manifest.json')}`。",
        "",
        "|网格|集合|单元|样本|最大邻居|剔除孤点|原 Shape|参考 Shape|扰动后负角单元|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in doc["meshes"]:
        bad = sum(p["quality"]["negative_cells"] for p in m["pairs"])
        rows.append(
            f"|{m['name']}|{m['split']}|{m['cells']}|{m['interior'] * len(m['pairs'])}|"
            f"{max(map(int, m['neighbors']))}|{m['orphan_points']}|"
            f"{m['before']['shape_min']['min']:.6f}|{m['after']['shape_min']['min']:.6f}|{bad}|"
        )
    rows += ["", "|集合|几何实体|样本|样本占比|", "|---|---:|---:|---:|"]
    for split in ("train", "val", "test"):
        n = doc["samples"][split]
        rows.append(
            f"|{split}|{doc['entities'][split]}|{n}|{n / sum(doc['samples'].values()):.2%}|"
        )
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    verify(args.folder)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(summary(args.folder), encoding="utf-8", newline="\n")
