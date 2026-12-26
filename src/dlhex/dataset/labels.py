"""Regression targets, in original length units."""

import numpy as np


def relative_recovery(initial, reference, neighbors):
    """Eqs. 5,8,9. Count the center exactly once, include fixed neighbors."""
    recovery = reference - initial
    count = np.diff(neighbors.indptr)[:, None]
    return recovery - (recovery + neighbors @ recovery) / (count + 1)
