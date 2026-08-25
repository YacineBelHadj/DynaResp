"""Validation for caller-owned numerical axes."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from dynaresp.types import FloatArray


def validate_time(time: ArrayLike) -> FloatArray:
    """Return a protected finite, increasing, uniformly sampled time copy.

    Uniform sampling is required by the zero-order-hold state-space solver.
    At least two samples are required to define the sampling interval.
    """
    values = np.asarray(time, dtype=np.float64)
    if values.ndim != 1 or values.size < 2 or not np.all(np.isfinite(values)):
        raise ValueError("time must be a finite vector with at least two samples")
    steps = np.diff(values)
    if np.any(steps <= 0.0) or not np.allclose(steps, steps[0]):
        raise ValueError("time must be strictly increasing and equally spaced")
    return values.copy()


def validate_positions(positions: ArrayLike) -> FloatArray:
    """Return a protected finite, strictly increasing position-axis copy.

    Beam positions are physical coordinates. MDOF positions are discrete DOF
    indices and undergo additional validation by the system.
    """
    values = np.asarray(positions, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("positions must be a non-empty finite vector")
    if np.any(np.diff(values) <= 0.0):
        raise ValueError("positions must be strictly increasing")
    return values.copy()
