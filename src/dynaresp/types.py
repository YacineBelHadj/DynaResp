"""Shared numerical types and narrow component protocols."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
Shape = tuple[int, ...]


class ExcitationModel(Protocol):
    """System capability required by spatially distributed loads."""

    @property
    def excitation_coordinates(self) -> FloatArray:
        """Coordinates on which a load may be applied."""


class ObservationModel(Protocol):
    """System capability required by position-based sensors."""

    def observation_vector(self, position: float) -> FloatArray:
        """Map a physical position to generalized coordinates."""
