"""System-independent load specifications."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace

import numpy as np
from numpy.typing import ArrayLike

from dynaresp.types import ExcitationModel, FloatArray


@dataclass(frozen=True)
class LoadHistory:
    """A force field before system-specific generalized projection."""

    coordinates: FloatArray
    values: FloatArray
    description: dict[str, object]

    def __post_init__(self) -> None:
        coordinates = validate_coordinates(self.coordinates)
        values = np.asarray(self.values, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] != coordinates.size:
            raise ValueError("load values must have shape (coordinates, time)")
        if not np.all(np.isfinite(values)):
            raise ValueError("load values must contain finite values")
        object.__setattr__(self, "coordinates", coordinates)
        object.__setattr__(self, "values", values.copy())
        object.__setattr__(self, "description", dict(self.description))


class Load(ABC):
    """A reusable excitation that is evaluated for each simulation."""

    @abstractmethod
    def generate(
        self,
        system: ExcitationModel,
        time: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        """Generate a physical space-by-time load history."""

    def parameter_shape(self, name: str) -> tuple[int, ...]:
        if not hasattr(self, name):
            raise KeyError(f"unknown load parameter {name!r}")
        value = getattr(self, name)
        if value is None:
            return ()
        return tuple(int(dimension) for dimension in np.asarray(value).shape)

    def with_parameters(self, parameters: Mapping[str, object]) -> Load:
        if not is_dataclass(self):
            raise TypeError("custom loads must implement with_parameters")
        allowed = {field.name for field in fields(self)}
        unknown = set(parameters) - allowed
        if unknown:
            raise KeyError(f"unknown load parameters: {sorted(unknown)}")
        return replace(self, **parameters)

    def to_config(self) -> dict[str, object]:
        if not is_dataclass(self):
            return {"type": type(self).__name__}
        config: dict[str, object] = {"type": type(self).__name__}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, np.ndarray):
                config[field.name] = value.tolist()
            elif callable(value):
                config[field.name] = getattr(value, "__qualname__", repr(value))
            else:
                config[field.name] = value
        return config

    def __add__(self, other: Load) -> SumLoad:
        if not isinstance(other, Load):
            return NotImplemented
        return SumLoad((self, other))


@dataclass(frozen=True)
class SumLoad(Load):
    """Superposition of multiple load specifications."""

    loads: tuple[Load, ...]

    def __post_init__(self) -> None:
        if not self.loads:
            raise ValueError("loads must not be empty")

    def generate(
        self,
        system: ExcitationModel,
        time: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        histories: list[LoadHistory] = []
        child_seeds = rng.integers(
            0,
            np.iinfo(np.uint64).max,
            len(self.loads),
            dtype=np.uint64,
        )
        for load, seed in zip(self.loads, child_seeds, strict=True):
            histories.append(
                load.generate(system, time, np.random.default_rng(int(seed)))
            )
        coordinates = np.concatenate([history.coordinates for history in histories])
        values = np.concatenate([history.values for history in histories], axis=0)
        return LoadHistory(
            coordinates=coordinates,
            values=values,
            description=self.to_config(),
        )

    def to_config(self) -> dict[str, object]:
        return {
            "type": type(self).__name__,
            "loads": [load.to_config() for load in self.loads],
        }


def validate_time(time: ArrayLike) -> FloatArray:
    """Validate the shared uniformly sampled time coordinate."""
    values = np.asarray(time, dtype=np.float64)
    if values.ndim != 1 or values.size < 2 or not np.all(np.isfinite(values)):
        raise ValueError("time must be a finite vector with at least two samples")
    steps = np.diff(values)
    if np.any(steps <= 0.0) or not np.allclose(steps, steps[0]):
        raise ValueError("time must be strictly increasing and equally spaced")
    return values.copy()


def validate_coordinates(coordinates: ArrayLike) -> FloatArray:
    """Return a non-empty, finite physical coordinate vector."""
    values = np.asarray(coordinates, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("load coordinates must be a non-empty vector")
    if not np.all(np.isfinite(values)):
        raise ValueError("load coordinates must contain finite values")
    return values.copy()
