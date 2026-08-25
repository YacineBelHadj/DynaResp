"""Position-based physical sensors."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from dynaresp.types import FloatArray, ObservationModel

from .effects import MeasurementEffect


class Sensor:
    """Measure one kinematic quantity at one physical location or DOF.

    Args:
        position: Physical coordinate for a continuous system, or an
            integer-valued DOF index for a discrete system.
        noise: Optional noise effect appended *after* every item in ``effects``.
            This is a convenience argument; noise may also be placed explicitly
            in ``effects`` when another ordering is required.
        effects: Measurement effects applied left-to-right after the clean
            structural response has been sampled.

    Effects alter only the reported measurement, never the solved structural
    response.
    """

    quantity = "acceleration"

    def __init__(
        self,
        *,
        position: float,
        noise: MeasurementEffect | None = None,
        effects: Sequence[MeasurementEffect] = (),
    ) -> None:
        resolved_position = float(position)
        if not np.isfinite(resolved_position):
            raise ValueError("position must be finite")
        resolved = tuple(effects)
        if noise is not None:
            resolved = (*resolved, noise)
        if any(not isinstance(effect, MeasurementEffect) for effect in resolved):
            raise TypeError("effects must contain MeasurementEffect instances")
        self.position = resolved_position
        self.effects = resolved

    def measure_clean(
        self,
        system: ObservationModel,
        response: FloatArray,
    ) -> FloatArray:
        """Map a generalized response to one clean physical signal.

        ``response`` must have shape ``(system.ndof, n_time)``. The returned
        signal has shape ``(n_time,)`` and is not passed through measurement
        effects.
        """
        vector = system.observation_vector(self.position)
        return np.asarray(vector @ response, dtype=np.float64)

    def apply_effects(
        self,
        clean_signal: FloatArray,
        rng: np.random.Generator,
    ) -> FloatArray:
        """Apply configured effects in order to a copy of ``clean_signal``.

        One deterministic child stream is derived from ``rng`` for each effect,
        so stochastic effects do not share generator state. The supplied
        generator advances, while the input signal remains unchanged.
        """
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
        """Return a JSON-compatible sensor and effect description."""
        return {
            "type": type(self).__name__,
            "quantity": self.quantity,
            "position": self.position,
            "effects": [effect.to_config() for effect in self.effects],
        }


class Accelerometer(Sensor):
    """Measure physical acceleration in system position units per second²."""

    quantity = "acceleration"


class VelocitySensor(Sensor):
    """Measure physical velocity in system position units per second."""

    quantity = "velocity"


class DisplacementSensor(Sensor):
    """Measure physical displacement in the system's position units."""

    quantity = "displacement"
