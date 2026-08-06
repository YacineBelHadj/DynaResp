"""Position-based response sensors."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from dynaresp.model import Beam
from dynaresp.simulation import Response

FloatArray = NDArray[np.float64]


class Sensor:
    """Measure acceleration, velocity, or displacement at one location."""

    def __init__(
        self,
        quantity: str,
        *,
        location: float,
    ) -> None:
        if quantity not in {"acc", "vel", "dis"}:
            raise ValueError("quantity must be acc, vel, or dis")
        converted_location = float(location)
        if not np.isfinite(converted_location):
            raise ValueError("location must be finite")

        self.quantity = quantity
        self.location = converted_location

    def measure(self, response: Response) -> FloatArray:
        """Return one response history at the sensor location."""
        quantity_name = {
            "acc": "acceleration",
            "vel": "velocity",
            "dis": "displacement",
        }[self.quantity]

        if isinstance(response.model, Beam):
            values = response.at_positions(
                [self.location],
                quantity=quantity_name,
            )
            return np.asarray(values[0], dtype=np.float64).copy()

        if not self.location.is_integer():
            raise ValueError("an MDOF sensor location must be an integer DOF index")
        dof = int(self.location)
        if dof < 0 or dof >= response.model.ndof:
            raise ValueError("the sensor DOF index is outside the model")
        values = np.asarray(getattr(response, quantity_name), dtype=np.float64)
        return np.asarray(values[dof], dtype=np.float64).copy()
