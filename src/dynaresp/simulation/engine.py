"""High-level simulation engine shared by all public systems."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import linalg, signal

from dynaresp.loads import Load
from dynaresp.sensors import Sensor
from dynaresp.systems import StructuralSystem
from dynaresp.types import FloatArray
from dynaresp.validation import positive_float


@dataclass(frozen=True)
class TimeGrid:
    """Uniform simulation time defined by duration and sampling rate."""

    duration: float
    sampling_rate: float

    def __post_init__(self) -> None:
        duration = positive_float("duration", self.duration)
        sampling_rate = positive_float("sampling_rate", self.sampling_rate)
        if round(duration * sampling_rate) < 2:
            raise ValueError(
                "duration and sampling_rate must produce at least two samples"
            )
        object.__setattr__(self, "duration", duration)
        object.__setattr__(self, "sampling_rate", sampling_rate)

    @property
    def sample_count(self) -> int:
        """Number of equally spaced samples in this grid."""
        return round(self.duration * self.sampling_rate)

    @property
    def values(self) -> FloatArray:
        """Materialize the time coordinate."""
        return np.arange(self.sample_count, dtype=np.float64) / self.sampling_rate


@dataclass(frozen=True)
class SimulationResult:
    """Measured signals together with the complete generating physics."""

    time: FloatArray
    signal: FloatArray
    clean_signal: FloatArray
    displacement: FloatArray
    velocity: FloatArray
    acceleration: FloatArray
    force: FloatArray
    load_coordinates: FloatArray
    load_values: FloatArray
    mass_matrix: FloatArray
    damping_matrix: FloatArray
    stiffness_matrix: FloatArray
    frequencies: FloatArray
    mode_shapes: FloatArray
    mode_shape_positions: FloatArray
    system_properties: dict[str, object]
    load_properties: dict[str, object]
    sensor_properties: tuple[dict[str, object], ...]


def _solve(
    system: StructuralSystem,
    force: FloatArray,
    time: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    mass, damping, stiffness = system.matrices()
    ndof = system.ndof
    if mass.shape != (ndof, ndof):
        raise ValueError("system matrices must match system.ndof")
    if force.shape != (ndof, time.size):
        raise ValueError("generalized force must have shape (system.ndof, time)")

    identity = np.eye(ndof, dtype=np.float64)
    zeros = np.zeros((ndof, ndof), dtype=np.float64)
    inverse_stiffness = linalg.solve(mass, stiffness, assume_a="pos")
    inverse_damping = linalg.solve(mass, damping, assume_a="pos")
    inverse_mass = linalg.solve(mass, identity, assume_a="pos")
    state_matrix = np.block([[zeros, identity], [-inverse_stiffness, -inverse_damping]])
    input_matrix = np.vstack([zeros, inverse_mass])
    output_matrix = np.vstack(
        [
            np.hstack([identity, zeros]),
            np.hstack([zeros, identity]),
            np.hstack([-inverse_stiffness, -inverse_damping]),
        ]
    )
    direct_matrix = np.vstack([zeros, zeros, inverse_mass])
    state_space = signal.StateSpace(
        state_matrix,
        input_matrix,
        output_matrix,
        direct_matrix,
    )
    _, raw_output, _ = signal.lsim(
        state_space,
        U=force.T,
        T=time,
        interp=False,
    )
    output = np.atleast_2d(np.asarray(raw_output, dtype=np.float64))
    return (
        output[:, :ndof].T,
        output[:, ndof : 2 * ndof].T,
        output[:, 2 * ndof :].T,
    )


def simulate(
    *,
    system: StructuralSystem,
    load: Load,
    sensors: Sequence[Sensor],
    duration: float,
    sampling_rate: float,
    seed: int | None = None,
    _rng: np.random.Generator | None = None,
) -> SimulationResult:
    """Run a system/load/sensor specification and preserve all ground truth."""
    if not isinstance(system, StructuralSystem):
        raise TypeError("system must implement StructuralSystem")
    if not isinstance(load, Load):
        raise TypeError("load must implement Load")
    sensor_items = tuple(sensors)
    if any(not isinstance(sensor_item, Sensor) for sensor_item in sensor_items):
        raise TypeError("sensors must contain Sensor objects")

    time = TimeGrid(duration, sampling_rate).values
    rng = np.random.default_rng(seed) if _rng is None else _rng
    load_seed = int(rng.integers(0, np.iinfo(np.uint64).max, dtype=np.uint64))
    history = load.generate(system, time, np.random.default_rng(load_seed))
    force = system.project_load(history.coordinates, history.values)
    displacement, velocity, acceleration = _solve(system, force, time)
    responses = {
        "displacement": displacement,
        "velocity": velocity,
        "acceleration": acceleration,
    }

    clean_rows: list[FloatArray] = []
    measured_rows: list[FloatArray] = []
    sensor_seeds = rng.integers(
        0,
        np.iinfo(np.uint64).max,
        len(sensor_items),
        dtype=np.uint64,
    )
    for sensor_item, sensor_seed in zip(sensor_items, sensor_seeds, strict=True):
        clean = sensor_item.measure_clean(system, responses[sensor_item.quantity])
        measured = sensor_item.apply_effects(
            clean,
            np.random.default_rng(int(sensor_seed)),
        )
        clean_rows.append(clean)
        measured_rows.append(measured)

    empty = np.empty((0, time.size), dtype=np.float64)
    clean_signal = np.stack(clean_rows) if clean_rows else empty.copy()
    measured_signal = np.stack(measured_rows) if measured_rows else empty.copy()
    mass, damping, stiffness = system.matrices()
    modal = system.modal_analysis()
    return SimulationResult(
        time=time,
        signal=np.asarray(measured_signal, dtype=np.float64),
        clean_signal=np.asarray(clean_signal, dtype=np.float64),
        displacement=displacement,
        velocity=velocity,
        acceleration=acceleration,
        force=force,
        load_coordinates=history.coordinates.copy(),
        load_values=history.values.copy(),
        mass_matrix=mass,
        damping_matrix=damping,
        stiffness_matrix=stiffness,
        frequencies=modal.frequencies_hz,
        mode_shapes=modal.mode_shapes,
        mode_shape_positions=modal.positions,
        system_properties=system.to_config(),
        load_properties=history.description,
        sensor_properties=tuple(item.to_config() for item in sensor_items),
    )
