"""Loads evaluated on caller-supplied space and time axes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, fields, is_dataclass

import numpy as np
from numpy.typing import ArrayLike

from dynaresp.axes import (
    resolve_position_axis,
    resolve_time_axis,
    validate_positions,
    validate_time,
)
from dynaresp.types import FloatArray


@dataclass(frozen=True)
class LoadHistory:
    """A force field defined on explicit position and time axes."""

    time: FloatArray
    positions: FloatArray
    values: FloatArray
    description: dict[str, object]

    def __post_init__(self) -> None:
        time = validate_time(self.time)
        positions = validate_positions(self.positions)
        values = np.asarray(self.values, dtype=np.float64)
        if values.shape != (positions.size, time.size):
            raise ValueError("load values must have shape (positions, time)")
        if not np.all(np.isfinite(values)):
            raise ValueError("load values must contain finite values")
        object.__setattr__(self, "time", time)
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "values", values.copy())
        object.__setattr__(self, "description", dict(self.description))


class Load(ABC):
    """A reusable excitation evaluated on axes supplied by the caller."""

    def generate(
        self,
        time: ArrayLike | None = None,
        positions: ArrayLike | None = None,
        *,
        seed: int | None = None,
    ) -> LoadHistory:
        """Generate a position-by-time force field."""
        return self._generate(
            resolve_time_axis(time),
            resolve_position_axis(positions),
            np.random.default_rng(seed),
        )

    @abstractmethod
    def _generate(
        self,
        time: FloatArray,
        positions: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        """Generate a field from validated axes and a random generator."""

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
    """Superposition of loads evaluated on the same axes."""

    loads: tuple[Load, ...]

    def __post_init__(self) -> None:
        if not self.loads:
            raise ValueError("loads must not be empty")

    def _generate(
        self,
        time: FloatArray,
        positions: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        values = np.zeros((positions.size, time.size), dtype=np.float64)
        child_seeds = rng.integers(
            0,
            np.iinfo(np.uint64).max,
            len(self.loads),
            dtype=np.uint64,
        )
        for load, seed in zip(self.loads, child_seeds, strict=True):
            history = load._generate(
                time,
                positions,
                np.random.default_rng(int(seed)),
            )
            values += history.values
        return LoadHistory(time, positions, values, self.to_config())

    def to_config(self) -> dict[str, object]:
        return {
            "type": type(self).__name__,
            "loads": [load.to_config() for load in self.loads],
        }
