"""Small validation helpers shared across component boundaries."""

from __future__ import annotations

import numpy as np


def finite_float(name: str, value: object) -> float:
    """Return a scalar value as a finite float."""
    try:
        converted = float(np.asarray(value, dtype=np.float64).item())
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be a scalar number") from error
    if not np.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    return converted


def positive_float(
    name: str,
    value: object,
    *,
    allow_zero: bool = False,
) -> float:
    """Return a finite float that is positive, optionally including zero."""
    converted = finite_float(name, value)
    if converted < 0.0 or (converted == 0.0 and not allow_zero):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {qualifier}")
    return converted
