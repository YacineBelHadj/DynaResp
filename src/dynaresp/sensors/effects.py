"""Composable measurement effects applied after clean sensor sampling."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, is_dataclass
from operator import index

import numpy as np

from dynaresp.types import FloatArray
from dynaresp.validation import finite_float, positive_float


class MeasurementEffect(ABC):
    """Transform a clean sensor signal without altering structural response.

    Implementations receive a one-dimensional ``(n_time,)`` signal and a
    dedicated NumPy generator, and must return a signal of the same shape.
    Effects should not mutate their input. A :class:`~dynaresp.sensors.Sensor`
    composes them in declaration order.
    """

    @abstractmethod
    def apply(
        self,
        signal: FloatArray,
        rng: np.random.Generator,
    ) -> FloatArray:
        """Return the transformed signal, using ``rng`` if stochastic."""

    def to_config(self) -> dict[str, object]:
        """Return a JSON-compatible effect description."""
        if not is_dataclass(self):
            return {"type": type(self).__name__}
        return {
            "type": type(self).__name__,
            **asdict(self),
        }


@dataclass(frozen=True)
class GaussianNoise(MeasurementEffect):
    """Add independent zero-mean Gaussian measurement noise.

    Args:
        snr_db: Desired signal-to-noise amplitude ratio in decibels. Noise
            standard deviation is ``rms(signal) / 10**(snr_db / 20)``.
        standard_deviation: Absolute noise standard deviation in the signal's
            units.

    Exactly one argument is required. SNR mode adapts to each clean signal; a
    zero signal consequently receives zero noise. Random samples come from the
    generator supplied by the sensor.
    """

    snr_db: float | None = None
    standard_deviation: float | None = None

    def __post_init__(self) -> None:
        if (self.snr_db is None) == (self.standard_deviation is None):
            raise ValueError("provide exactly one of snr_db or standard_deviation")
        if self.snr_db is not None:
            object.__setattr__(
                self,
                "snr_db",
                finite_float("snr_db", self.snr_db),
            )
        if self.standard_deviation is not None:
            object.__setattr__(
                self,
                "standard_deviation",
                positive_float(
                    "standard_deviation",
                    self.standard_deviation,
                    allow_zero=True,
                ),
            )

    def apply(self, signal: FloatArray, rng: np.random.Generator) -> FloatArray:
        """Return a noisy copy using absolute or signal-relative scale."""
        if self.standard_deviation is None:
            rms = float(np.sqrt(np.mean(np.square(signal))))
            assert self.snr_db is not None
            standard_deviation = rms / (10.0 ** (self.snr_db / 20.0))
        else:
            standard_deviation = self.standard_deviation
        return np.asarray(
            signal + rng.normal(0.0, standard_deviation, signal.shape),
            dtype=np.float64,
        )


@dataclass(frozen=True)
class Bias(MeasurementEffect):
    """Add a constant offset in the measured signal's units.

    Args:
        value: Offset added to every sample.
    """

    value: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", finite_float("value", self.value))

    def apply(self, signal: FloatArray, rng: np.random.Generator) -> FloatArray:
        """Return a copy with ``value`` added to every sample."""
        del rng
        return np.asarray(signal + self.value, dtype=np.float64)


@dataclass(frozen=True)
class Sensitivity(MeasurementEffect):
    """Apply a dimensionless multiplicative calibration factor.

    Args:
        factor: Value by which every sample is multiplied.
    """

    factor: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "factor", finite_float("factor", self.factor))

    def apply(self, signal: FloatArray, rng: np.random.Generator) -> FloatArray:
        """Return a copy scaled by the calibration ``factor``."""
        del rng
        return np.asarray(signal * self.factor, dtype=np.float64)


@dataclass(frozen=True)
class Clipping(MeasurementEffect):
    """Clip measurements to a closed sensor range.

    Args:
        minimum: Lower limit in the measured signal's units.
        maximum: Upper limit in the measured signal's units; it must be greater
            than ``minimum``.
    """

    minimum: float
    maximum: float

    def __post_init__(self) -> None:
        minimum = finite_float("minimum", self.minimum)
        maximum = finite_float("maximum", self.maximum)
        if maximum <= minimum:
            raise ValueError("maximum must be greater than minimum")
        object.__setattr__(self, "minimum", minimum)
        object.__setattr__(self, "maximum", maximum)

    def apply(self, signal: FloatArray, rng: np.random.Generator) -> FloatArray:
        """Return a copy limited to ``[minimum, maximum]``."""
        del rng
        return np.asarray(np.clip(signal, self.minimum, self.maximum), dtype=np.float64)


@dataclass(frozen=True)
class Quantization(MeasurementEffect):
    """Uniformly quantize a clipped, symmetric full-scale range.

    Args:
        bits: Positive converter bit depth, producing ``2**bits`` levels.
        full_scale: Positive magnitude of the symmetric range
            ``[-full_scale, full_scale]`` in signal units.
    """

    bits: int
    full_scale: float

    def __post_init__(self) -> None:
        if isinstance(self.bits, (bool, np.bool_)):
            raise TypeError("bits must be a positive integer")
        try:
            bits = index(self.bits)
        except TypeError as error:
            raise TypeError("bits must be a positive integer") from error
        if bits < 1:
            raise ValueError("bits must be a positive integer")
        object.__setattr__(self, "bits", bits)
        object.__setattr__(
            self,
            "full_scale",
            positive_float("full_scale", self.full_scale),
        )

    def apply(self, signal: FloatArray, rng: np.random.Generator) -> FloatArray:
        """Return the uniformly quantized, full-scale-clipped signal."""
        del rng
        levels = 2**self.bits - 1
        clipped = np.clip(signal, -self.full_scale, self.full_scale)
        normalized = (clipped + self.full_scale) / (2.0 * self.full_scale)
        quantized = np.round(normalized * levels) / levels
        return np.asarray(
            quantized * (2.0 * self.full_scale) - self.full_scale,
            dtype=np.float64,
        )


@dataclass(frozen=True)
class Dropout(MeasurementEffect):
    """Replace independently selected samples by a configured value.

    Args:
        probability: Per-sample replacement probability in ``[0, 1]``.
        value: Replacement value in signal units. ``NaN`` is accepted to mark
            missing data; infinities are rejected.

    Selection uses the generator assigned to this effect by the sensor.
    """

    probability: float
    value: float = 0.0

    def __post_init__(self) -> None:
        probability = finite_float("probability", self.probability)
        if not 0.0 <= probability <= 1.0:
            raise ValueError("probability must be between zero and one")
        try:
            value = float(np.asarray(self.value, dtype=np.float64).item())
        except (TypeError, ValueError) as error:
            raise TypeError("value must be a scalar number") from error
        if np.isinf(value):
            raise ValueError("value must be finite or NaN")
        object.__setattr__(self, "probability", probability)
        object.__setattr__(self, "value", value)

    def apply(self, signal: FloatArray, rng: np.random.Generator) -> FloatArray:
        """Return a copy with independently selected samples replaced."""
        measured = signal.copy()
        measured[rng.random(signal.shape) < self.probability] = self.value
        return measured
