"""Process-wide axis settings shared by loads, simulations, and datasets."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from dynaresp.types import FloatArray

_time_axis: FloatArray | None = None
_position_axis: FloatArray | None = None


def validate_time(time: ArrayLike) -> FloatArray:
    """Return a finite, increasing, uniformly sampled time axis."""
    values = np.asarray(time, dtype=np.float64)
    if values.ndim != 1 or values.size < 2 or not np.all(np.isfinite(values)):
        raise ValueError("time must be a finite vector with at least two samples")
    steps = np.diff(values)
    if np.any(steps <= 0.0) or not np.allclose(steps, steps[0]):
        raise ValueError("time must be strictly increasing and equally spaced")
    return values.copy()


def validate_positions(positions: ArrayLike) -> FloatArray:
    """Return a finite, strictly increasing position axis."""
    values = np.asarray(positions, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("positions must be a non-empty finite vector")
    if np.any(np.diff(values) <= 0.0):
        raise ValueError("positions must be strictly increasing")
    return values.copy()


def set_time_axis(time: ArrayLike) -> None:
    """Set the process-wide time axis used when a call omits ``time``."""
    global _time_axis
    _time_axis = validate_time(time)


def set_position_axis(positions: ArrayLike) -> None:
    """Set the process-wide position axis used when a call omits ``positions``."""
    global _position_axis
    _position_axis = validate_positions(positions)


def resolve_time_axis(time: ArrayLike | None) -> FloatArray:
    """Resolve an explicit time axis or the caller-configured default."""
    if time is not None:
        return validate_time(time)
    if _time_axis is None:
        raise RuntimeError(
            "time axis is not set; pass time=... or call dynaresp.set_time_axis(...)"
        )
    return _time_axis.copy()


def resolve_position_axis(positions: ArrayLike | None) -> FloatArray:
    """Resolve an explicit position axis or the caller-configured default."""
    if positions is not None:
        return validate_positions(positions)
    if _position_axis is None:
        raise RuntimeError(
            "position axis is not set; pass positions=... or call "
            "dynaresp.set_position_axis(...)"
        )
    return _position_axis.copy()
