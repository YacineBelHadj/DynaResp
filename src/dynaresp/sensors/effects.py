"""Composable measurement effects applied after clean sensor sampling."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass

import numpy as np

from dynaresp.types import FloatArray


class MeasurementEffect(ABC):
    """Transform a clean measurement without altering structural response."""

    @abstractmethod
    def apply(
        self,
        signal: FloatArray,
        rng: np.random.Generator,
    ) -> FloatArray:
        """Apply the measurement effect."""

    def to_config(self) -> dict[str, object]:
        return {
            "type": type(self).__name__,
            **asdict(self),  # type: ignore[call-overload]
        }


@dataclass(frozen=True)
class GaussianNoise(MeasurementEffect):
    """Add Gaussian noise specified by SNR or absolute standard deviation."""

    snr_db: float | None = None
    standard_deviation: float | None = None

    def __post_init__(self) -> None:
        if (self.snr_db is None) == (self.standard_deviation is None):
            raise ValueError("provide exactly one of snr_db or standard_deviation")
        if self.snr_db is not None and not np.isfinite(self.snr_db):
            raise ValueError("snr_db must be finite")
        if self.standard_deviation is not None and (
            not np.isfinite(self.standard_deviation) or self.standard_deviation < 0.0
        ):
            raise ValueError("standard_deviation must be finite and non-negative")

    def apply(self, signal: FloatArray, rng: np.random.Generator) -> FloatArray:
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
    """Add a constant sensor offset."""

    value: float

    def apply(self, signal: FloatArray, rng: np.random.Generator) -> FloatArray:
        del rng
        return np.asarray(signal + self.value, dtype=np.float64)


@dataclass(frozen=True)
class Sensitivity(MeasurementEffect):
    """Apply a multiplicative sensor calibration factor."""

    factor: float

    def apply(self, signal: FloatArray, rng: np.random.Generator) -> FloatArray:
        del rng
        return np.asarray(signal * self.factor, dtype=np.float64)


@dataclass(frozen=True)
class Clipping(MeasurementEffect):
    """Clip measurements to a finite sensor range."""

    minimum: float
    maximum: float

    def __post_init__(self) -> None:
        if self.maximum <= self.minimum:
            raise ValueError("maximum must be greater than minimum")

    def apply(self, signal: FloatArray, rng: np.random.Generator) -> FloatArray:
        del rng
        return np.asarray(np.clip(signal, self.minimum, self.maximum), dtype=np.float64)


@dataclass(frozen=True)
class Quantization(MeasurementEffect):
    """Uniformly quantize measurements inside a full-scale range."""

    bits: int
    full_scale: float

    def __post_init__(self) -> None:
        if (
            isinstance(self.bits, bool)
            or not isinstance(self.bits, int)
            or self.bits < 1
        ):
            raise ValueError("bits must be a positive integer")
        if not np.isfinite(self.full_scale) or self.full_scale <= 0.0:
            raise ValueError("full_scale must be finite and positive")

    def apply(self, signal: FloatArray, rng: np.random.Generator) -> FloatArray:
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
    """Replace independently selected samples by a configurable value."""

    probability: float
    value: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("probability must be between zero and one")

    def apply(self, signal: FloatArray, rng: np.random.Generator) -> FloatArray:
        measured = signal.copy()
        measured[rng.random(signal.shape) < self.probability] = self.value
        return measured
