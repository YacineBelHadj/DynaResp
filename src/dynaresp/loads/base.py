"""Load specifications and their generated space-time histories.

The position axis is a reporting grid. Point loads additionally retain their
exact coordinates so simulation does not depend on reporting-grid resolution.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, fields, is_dataclass
from functools import cached_property

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dynaresp.axes import validate_positions, validate_time
from dynaresp.types import FloatArray


@dataclass(frozen=True)
class PointForceComponent:
    """An exact point-force trajectory sampled on the simulation time axis.

    Args:
        positions: Physical position or discrete DOF index at every time sample,
            with shape ``(n_time,)``.
        values: Signed force values, with shape ``(n_time,)``. Units follow the
            system's force convention (normally newtons).
        active: Boolean mask selecting samples at which the force exists.
        clip_outside: When true, project through
            :meth:`~dynaresp.systems.StructuralSystem.force_vector`, allowing a
            bounded system to return zero while a moving force is off-system.
            When false, invalid positions are reported by
            ``observation_vector`` instead of being silently ignored.

    The arrays are copied and made read-only. ``positions`` are never snapped
    before the simulation projects the force into generalized coordinates.
    """

    positions: FloatArray
    values: FloatArray
    active: NDArray[np.bool_]
    clip_outside: bool = False

    def __post_init__(self) -> None:
        positions = np.asarray(self.positions, dtype=np.float64)
        values = np.asarray(self.values, dtype=np.float64)
        active = np.asarray(self.active, dtype=np.bool_)
        if (
            positions.ndim != 1
            or values.shape != positions.shape
            or active.shape != positions.shape
        ):
            raise ValueError("point-force positions, values, and active must match")
        if not np.all(np.isfinite(positions)) or not np.all(np.isfinite(values)):
            raise ValueError("point-force positions and values must be finite")
        if not isinstance(self.clip_outside, bool):
            raise TypeError("clip_outside must be a boolean")
        positions = positions.copy()
        values = values.copy()
        active = active.copy()
        positions.flags.writeable = False
        values.flags.writeable = False
        active.flags.writeable = False
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "active", active)

    def rasterize(self, axis: FloatArray) -> FloatArray:
        """Return a nearest-grid representation for reporting and storage.

        The result has shape ``(n_position, n_time)``. Inactive samples and
        positions outside ``axis`` remain zero. This representation is a
        diagnostic only; the simulator projects the exact trajectory instead.
        """
        field = np.zeros((axis.size, self.positions.size), dtype=np.float64)
        columns = np.flatnonzero(
            self.active & (self.positions >= axis[0]) & (self.positions <= axis[-1])
        )
        if columns.size:
            rows = np.argmin(
                np.abs(axis[:, None] - self.positions[columns][None, :]),
                axis=0,
            )
            field[rows, columns] += self.values[columns]
        return field


@dataclass(frozen=True)
class LoadHistory:
    """Generated load data on explicit time and reporting-position axes.

    Args:
        time: Increasing, uniformly sampled time values in seconds, shape
            ``(n_time,)``.
        positions: Increasing reporting positions, shape ``(n_position,)``.
            For a beam these are physical coordinates; for an MDOF system they
            are integer-valued DOF indices.
        distributed_values: Force values genuinely distributed over the
            reporting grid, with shape ``(n_position, n_time)``.
        description: JSON-compatible load configuration.
        point_forces: Exact point-force components projected without snapping.

    ``values`` is a cached reporting raster derived from ``distributed_values``
    and the nearest-grid representation of every point force. The solver uses
    the canonical fields directly, so reporting cannot change the projection.
    """

    time: FloatArray
    positions: FloatArray
    distributed_values: FloatArray
    description: dict[str, object]
    point_forces: tuple[PointForceComponent, ...] = ()

    def __post_init__(self) -> None:
        time = validate_time(self.time)
        positions = validate_positions(self.positions)
        distributed = np.asarray(self.distributed_values, dtype=np.float64)
        if distributed.shape != (positions.size, time.size):
            raise ValueError("distributed_values must have shape (positions, time)")
        if not np.all(np.isfinite(distributed)):
            raise ValueError("distributed_values must contain finite values")
        point_forces = tuple(self.point_forces)
        if any(
            not isinstance(component, PointForceComponent) for component in point_forces
        ):
            raise TypeError("point_forces must contain PointForceComponent objects")
        if any(component.values.shape != time.shape for component in point_forces):
            raise ValueError("point-force histories must match time")
        distributed = distributed.copy()
        time.flags.writeable = False
        positions.flags.writeable = False
        distributed.flags.writeable = False
        object.__setattr__(self, "time", time)
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "distributed_values", distributed)
        object.__setattr__(self, "description", dict(self.description))
        object.__setattr__(self, "point_forces", point_forces)

    @cached_property
    def values(self) -> FloatArray:
        """Complete nearest-grid raster for reporting and storage."""
        values = self.distributed_values.copy()
        for component in self.point_forces:
            values += component.rasterize(self.positions)
        return values


class Load(ABC):
    """Base class for a reusable excitation strategy.

    A load is configuration only. Calling :meth:`generate` evaluates it on
    caller-supplied axes and creates a fresh random stream from ``seed``.
    """

    def generate(
        self,
        time: ArrayLike,
        positions: ArrayLike,
        *,
        seed: int | None = None,
    ) -> LoadHistory:
        """Generate a load history on caller-supplied axes.

        Args:
            time: Uniform time axis in seconds.
            positions: Reporting positions or DOF indices.
            seed: Seed for this generation call. The same load, axes, and seed
                reproduce stochastic histories without using NumPy's global
                random state.

        Returns:
            A history whose ``values`` shape is
            ``(len(positions), len(time))``.
        """
        return self._generate(
            validate_time(time),
            validate_positions(positions),
            np.random.default_rng(seed),
        )

    @abstractmethod
    def _generate(
        self,
        time: FloatArray,
        positions: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        """Implement generation from validated axes and a private RNG.

        Subclasses must return a history on the supplied axes. Use ``rng`` for
        all stochastic behavior; deterministic implementations may ignore it.
        """

    def to_config(self) -> dict[str, object]:
        """Return a JSON-compatible description of this load."""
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
    """Superposition of two or more loads evaluated on the same axes.

    A generation seed deterministically creates one independent child stream
    per load. Distributed fields and exact point-force components retain their
    separate projection semantics when combined.
    """

    loads: tuple[Load, ...]

    def __post_init__(self) -> None:
        loads = tuple(self.loads)
        if not loads:
            raise ValueError("loads must not be empty")
        if any(not isinstance(load, Load) for load in loads):
            raise TypeError("loads must contain Load objects")
        object.__setattr__(self, "loads", loads)

    def _generate(
        self,
        time: FloatArray,
        positions: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        distributed = np.zeros((positions.size, time.size), dtype=np.float64)
        point_forces: list[PointForceComponent] = []
        child_seeds = rng.integers(
            0,
            np.iinfo(np.uint64).max,
            len(self.loads),
            dtype=np.uint64,
        )
        for load, seed in zip(self.loads, child_seeds, strict=True):
            history = load.generate(
                time,
                positions,
                seed=int(seed),
            )
            distributed += history.distributed_values
            point_forces.extend(history.point_forces)
        return LoadHistory(
            time,
            positions,
            distributed,
            self.to_config(),
            tuple(point_forces),
        )

    def to_config(self) -> dict[str, object]:
        """Return child load descriptions in their evaluation order."""
        return {
            "type": type(self).__name__,
            "loads": [load.to_config() for load in self.loads],
        }
