"""Shared numerical types and narrow component protocols."""

from __future__ import annotations

from typing import Any, Protocol, TypeAlias

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
NumericArray = NDArray[np.integer[Any] | np.floating[Any]]
CaseValue: TypeAlias = int | float | NumericArray


class ObservationModel(Protocol):
    """System capability required by position-based sensors."""

    def observation_vector(self, position: float) -> FloatArray:
        """Map a physical position to generalized coordinates."""
