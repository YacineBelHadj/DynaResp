"""Small, reproducible parameter distributions used by dataset recipes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, TypeAlias, runtime_checkable

import numpy as np

from .types import FloatArray, Shape


@runtime_checkable
class Distribution(Protocol):
    """Protocol implemented by parameter distributions."""

    def sample(
        self,
        rng: np.random.Generator,
        size: Shape = (),
    ) -> float | FloatArray:
        """Draw one scalar or array-valued realization."""

    def to_config(self) -> dict[str, object]:
        """Return a JSON-compatible description."""


@dataclass(frozen=True)
class Uniform:
    """Uniform distribution on the half-open interval ``[low, high)``."""

    low: float
    high: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.low) or not np.isfinite(self.high):
            raise ValueError("low and high must be finite")
        if self.high <= self.low:
            raise ValueError("high must be greater than low")

    def sample(
        self,
        rng: np.random.Generator,
        size: Shape = (),
    ) -> float | FloatArray:
        values = rng.uniform(self.low, self.high, size=size or None)
        return float(values) if size == () else np.asarray(values, dtype=np.float64)

    def to_config(self) -> dict[str, object]:
        return {"type": "uniform", "low": self.low, "high": self.high}


@dataclass(frozen=True)
class LogUniform:
    """Log-uniform distribution between two strictly positive bounds."""

    low: float
    high: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.low) or not np.isfinite(self.high):
            raise ValueError("low and high must be finite")
        if self.low <= 0.0 or self.high <= self.low:
            raise ValueError("LogUniform requires 0 < low < high")

    def sample(
        self,
        rng: np.random.Generator,
        size: Shape = (),
    ) -> float | FloatArray:
        values = np.exp(
            rng.uniform(np.log(self.low), np.log(self.high), size=size or None)
        )
        return float(values) if size == () else np.asarray(values, dtype=np.float64)

    def to_config(self) -> dict[str, object]:
        return {"type": "log_uniform", "low": self.low, "high": self.high}


@dataclass(frozen=True)
class Normal:
    """Normal distribution with a mean and standard deviation."""

    mean: float
    standard_deviation: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.mean):
            raise ValueError("mean must be finite")
        if not np.isfinite(self.standard_deviation):
            raise ValueError("standard_deviation must be finite")
        if self.standard_deviation < 0.0:
            raise ValueError("standard_deviation must be non-negative")

    def sample(
        self,
        rng: np.random.Generator,
        size: Shape = (),
    ) -> float | FloatArray:
        values = rng.normal(self.mean, self.standard_deviation, size=size or None)
        return float(values) if size == () else np.asarray(values, dtype=np.float64)

    def to_config(self) -> dict[str, object]:
        return {
            "type": "normal",
            "mean": self.mean,
            "standard_deviation": self.standard_deviation,
        }


@dataclass(frozen=True)
class Choice:
    """Choose one member of a finite population for each sample."""

    values: Sequence[object]

    def __post_init__(self) -> None:
        if len(self.values) == 0:
            raise ValueError("values must not be empty")

    def sample(
        self,
        rng: np.random.Generator,
        size: Shape = (),
    ) -> float | FloatArray:
        selected = self.values[int(rng.integers(0, len(self.values)))]
        values = np.asarray(selected, dtype=np.float64)
        if values.shape != size:
            if size == () and values.ndim == 0:
                return float(values)
            raise ValueError(
                f"selected population member has shape {values.shape}, expected {size}"
            )
        return float(values) if size == () else values.copy()

    def to_config(self) -> dict[str, object]:
        return {"type": "choice", "values": np.asarray(self.values).tolist()}


Variable: TypeAlias = Distribution | Sequence[object] | float


def sample_variable(
    variable: object,
    rng: np.random.Generator,
    shape: Shape = (),
) -> float | FloatArray:
    """Sample built-in, SciPy-like, callable, constant, or population specs."""
    if isinstance(variable, Distribution):
        return variable.sample(rng, shape)

    rvs = getattr(variable, "rvs", None)
    if callable(rvs):
        raw = rvs(size=shape or None, random_state=rng)
    elif callable(variable):
        try:
            raw = variable(rng, shape)
        except TypeError:
            raw = variable(rng)
    elif isinstance(variable, Sequence) and not isinstance(variable, (str, bytes)):
        raw = Choice(variable).sample(rng, shape)
    else:
        raw = variable

    values = np.asarray(raw, dtype=np.float64)
    if values.shape != shape:
        if shape and values.ndim == 0:
            values = np.full(shape, float(values), dtype=np.float64)
        else:
            raise ValueError(
                f"sampled value has shape {values.shape}, expected {shape}"
            )
    if not np.all(np.isfinite(values)):
        raise ValueError("sampled values must be finite")
    return float(values) if shape == () else values.copy()


def describe_variable(variable: object) -> dict[str, object]:
    """Return a best-effort, JSON-compatible variable description."""
    if isinstance(variable, Distribution):
        return variable.to_config()
    if isinstance(variable, Sequence) and not isinstance(variable, (str, bytes)):
        return Choice(variable).to_config()
    if callable(variable):
        return {
            "type": "callable",
            "name": getattr(variable, "__qualname__", type(variable).__qualname__),
        }
    return {
        "type": "constant",
        "value": float(np.asarray(variable, dtype=np.float64).item()),
    }
