"""Position-based physical sensors."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from dynaresp.types import FloatArray, ObservationModel

from .effects import MeasurementEffect


class Sensor:
    """Measure one kinematic quantity at one physical location or DOF."""

    quantity = "acceleration"

    def __init__(
        self,
        *,
        position: float,
        noise: MeasurementEffect | None = None,
        effects: Sequence[MeasurementEffect] = (),
    ) -> None:
        self.position = float(position)
        if not np.isfinite(self.position):
            raise ValueError("position must be finite")
        resolved = tuple(effects)
        if noise is not None:
            resolved = (*resolved, noise)
        if any(not isinstance(effect, MeasurementEffect) for effect in resolved):
            raise TypeError("effects must contain MeasurementEffect instances")
        self.effects = resolved

    def measure_clean(
        self,
        system: ObservationModel,
        response: FloatArray,
    ) -> FloatArray:
        """Sample a generalized response without measurement effects."""
        vector = system.observation_vector(self.position)
        return np.asarray(vector @ response, dtype=np.float64)

    def apply_effects(
        self,
        clean_signal: FloatArray,
        rng: np.random.Generator,
    ) -> FloatArray:
        """Apply effects in their declared order."""
        measured = clean_signal.copy()
        effect_seeds = rng.integers(
            0,
            np.iinfo(np.uint64).max,
            len(self.effects),
            dtype=np.uint64,
        )
        for effect, seed in zip(self.effects, effect_seeds, strict=True):
            measured = effect.apply(measured, np.random.default_rng(int(seed)))
        return measured

    def to_config(self) -> dict[str, object]:
        return {
            "type": type(self).__name__,
            "quantity": self.quantity,
            "position": self.position,
            "effects": [effect.to_config() for effect in self.effects],
        }


class Accelerometer(Sensor):
    """Measure physical acceleration."""

    quantity = "acceleration"


class VelocitySensor(Sensor):
    """Measure physical velocity."""

    quantity = "velocity"


class DisplacementSensor(Sensor):
    """Measure physical displacement."""

    quantity = "displacement"
