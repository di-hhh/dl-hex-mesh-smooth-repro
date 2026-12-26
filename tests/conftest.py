import numpy as np
import pytest

from dlhex.mesh.io import HexMesh
from dlhex.mesh.topology import CUBE, build_topology


@pytest.fixture
def grid():
    xyz = np.indices((3, 3, 3)).reshape(3, -1).T.astype(float)
    origins = np.indices((2, 2, 2)).reshape(3, -1).T
    conn = (origins[:, None] + CUBE.astype(int)) @ np.array([9, 3, 1])
    m = HexMesh(xyz, conn)
    return m, build_topology(m)
