"""ASCII MEDIT .mesh reader/writer, linear hex-only, VTK/MEDIT corner order."""

import re
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class HexMesh:
    xyz: np.ndarray
    cells: np.ndarray

    def __post_init__(self):
        xyz, cells = self.xyz, self.cells
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
            raise ValueError("Expected finite (V,3) coordinates")
        if cells.ndim != 2 or cells.shape[1] != 8 or not len(cells):
            raise ValueError("Expected nonempty (C,8) hexahedra")
        if not np.issubdtype(cells.dtype, np.integer) or cells.min() < 0 or cells.max() >= len(xyz):
            raise ValueError("Cell index out of bounds")
        ordered = np.sort(cells, axis=1)
        if (np.diff(ordered, axis=1) == 0).any():
            raise ValueError("Repeated vertex within cell")
        if len(np.unique(ordered, axis=0)) != len(cells):
            raise ValueError("Duplicated hexahedra")


def read_mesh(path: Path | str) -> HexMesh:
    """Read geometry/connectivity only. Rebuild boundary from hex faces, not file tags."""
    text = Path(path).read_text(encoding="utf-8-sig")
    text = re.sub(r"#[^\n]*", "", text)
    sections = re.split(r"(?m)^\s*([A-Za-z]+)\b", text)
    data = {}
    formats = {"Vertices": (4, np.float64), "Hexahedra": (9, np.int64)}
    for name, block in zip(sections[1::2], sections[2::2], strict=True):
        if name in ("MeshVersionFormatted", "End"):
            continue
        if name == "Dimension" and block.strip() == "3":
            continue
        if name in ("Edges", "Quadrilaterals", "Corners", "RequiredVertices", "Ridges"):
            continue
        if name not in formats or name in data:
            raise ValueError(f"Unsupported or duplicate MEDIT section: {name}")
        width, dtype = formats[name]
        count, rows = block.split(maxsplit=1)
        arr = np.loadtxt(StringIO(rows), dtype=dtype, ndmin=2)
        if arr.shape != (int(count), width):
            raise ValueError(f"Unexpected size in {name}: {arr.shape}")
        data[name] = arr[:, :-1].copy()
    if data.keys() != formats.keys():
        raise ValueError("Missing Vertices or Hexahedra")
    return HexMesh(data["Vertices"], data["Hexahedra"] - 1)


def compact(mesh: HexMesh) -> tuple[HexMesh, np.ndarray]:
    """Drop only unreferenced points. Return new-to-original zero-based vertex IDs."""
    ids, inverse = np.unique(mesh.cells, return_inverse=True)
    return HexMesh(mesh.xyz[ids], inverse.reshape(-1, 8)), ids


def write_mesh(path: Path | str, mesh: HexMesh):
    with Path(path).open("w", encoding="utf-8", newline="\n") as f:
        f.write(f"MeshVersionFormatted 2\nDimension 3\nVertices\n{len(mesh.xyz)}\n")
        np.savetxt(f, mesh.xyz, fmt="%.17g %.17g %.17g 0")
        f.write(f"Hexahedra\n{len(mesh.cells)}\n")
        np.savetxt(f, mesh.cells + 1, fmt=" ".join(["%d"] * 8 + ["1"]))
        f.write("End\n")
