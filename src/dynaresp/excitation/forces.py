"""Direct functions that return force-history matrices."""

from __future__ import annotations

from collections.abc import Callable
from math import pi
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray: TypeAlias = NDArray[np.float64]
SpatialLoad: TypeAlias = Callable[[FloatArray, FloatArray], ArrayLike]
SpatialProfile: TypeAlias = Callable[[FloatArray], ArrayLike]
ModeShapes: TypeAlias = Callable[[float], ArrayLike]


def force_matrix(
    space_dimension: ArrayLike,
    dof: int,
    values: ArrayLike,
) -> FloatArray:
    """Place one force history in a space-by-time matrix."""
    spaces = np.asarray(space_dimension, dtype=np.float64)
    if spaces.ndim != 1:
        raise ValueError("space_dimension must be one-dimensional")
    if spaces.size == 0:
        raise ValueError("space_dimension must contain at least one value")
    if dof < 0 or dof >= spaces.size:
        raise ValueError("dof must be inside the force matrix")

    history = np.asarray(values, dtype=np.float64)
    if history.ndim != 1:
        raise ValueError("values must be one-dimensional")

    matrix = np.zeros((spaces.size, history.size), dtype=np.float64)
    matrix[dof, :] = history
    return matrix


def constant_force(
    time_dimension: ArrayLike,
    *,
    space_dimension: ArrayLike,
    dof: int,
    amplitude: float,
) -> FloatArray:
    """Return a constant force over the complete time dimension."""
    times = np.asarray(time_dimension, dtype=np.float64)
    values = np.full(times.shape, amplitude, dtype=np.float64)
    return force_matrix(space_dimension, dof, values)


def step_force(
    time_dimension: ArrayLike,
    *,
    space_dimension: ArrayLike,
    dof: int,
    amplitude: float,
    start_time: float = 0.0,
) -> FloatArray:
    """Return a force history that switches on at start_time."""
    times = np.asarray(time_dimension, dtype=np.float64)
    values = np.where(times >= start_time, amplitude, 0.0)
    return force_matrix(space_dimension, dof, values)


def pulse_force(
    time_dimension: ArrayLike,
    *,
    space_dimension: ArrayLike,
    dof: int,
    amplitude: float,
    start_time: float,
    duration: float,
) -> FloatArray:
    """Return a rectangular force-pulse history."""
    if duration <= 0.0:
        raise ValueError("duration must be positive")

    times = np.asarray(time_dimension, dtype=np.float64)
    active = (times >= start_time) & (times < start_time + duration)
    values = np.where(active, amplitude, 0.0)
    return force_matrix(space_dimension, dof, values)


def gaussian_pulse_force(
    time_dimension: ArrayLike,
    *,
    space_dimension: ArrayLike,
    dof: int,
    amplitude: float,
    center_time: float,
    standard_deviation: float,
) -> FloatArray:
    """Return a Gaussian force-pulse history."""
    if standard_deviation <= 0.0:
        raise ValueError("standard_deviation must be positive")

    times = np.asarray(time_dimension, dtype=np.float64)
    normalized_time = (times - center_time) / standard_deviation
    values = amplitude * np.exp(-0.5 * normalized_time**2)
    return force_matrix(space_dimension, dof, values)


def harmonic_force(
    time_dimension: ArrayLike,
    *,
    space_dimension: ArrayLike,
    dof: int,
    amplitude: float,
    frequency: float,
    phase: float = 0.0,
) -> FloatArray:
    """Return a sinusoidal force history; frequency is in hertz."""
    times = np.asarray(time_dimension, dtype=np.float64)
    values = amplitude * np.sin(2.0 * pi * frequency * times + phase)
    return force_matrix(space_dimension, dof, values)


def chirp_force(
    time_dimension: ArrayLike,
    *,
    space_dimension: ArrayLike,
    dof: int,
    amplitude: float,
    start_frequency: float,
    end_frequency: float,
    duration: float,
    start_time: float = 0.0,
    phase: float = 0.0,
) -> FloatArray:
    """Return a finite linear-frequency-sweep history."""
    if duration <= 0.0:
        raise ValueError("duration must be positive")

    times = np.asarray(time_dimension, dtype=np.float64)
    if times.ndim != 1:
        raise ValueError("time_dimension must be one-dimensional")

    relative_time = times - start_time
    active = (relative_time >= 0.0) & (relative_time < duration)
    sweep_rate = (end_frequency - start_frequency) / duration
    angle = (
        2.0
        * pi
        * (
            start_frequency * relative_time[active]
            + 0.5 * sweep_rate * relative_time[active] ** 2
        )
        + phase
    )
    values = np.zeros(times.size, dtype=np.float64)
    values[active] = amplitude * np.sin(angle)
    return force_matrix(space_dimension, dof, values)


def white_noise_force(
    time_dimension: ArrayLike,
    *,
    space_dimension: ArrayLike,
    dof: int,
    generator: np.random.Generator,
    standard_deviation: float,
    mean: float = 0.0,
) -> FloatArray:
    """Return one white-noise force sample per time value."""
    if standard_deviation < 0.0:
        raise ValueError("standard_deviation must be non-negative")

    times = np.asarray(time_dimension, dtype=np.float64)
    if times.ndim != 1:
        raise ValueError("time_dimension must be one-dimensional")
    values = generator.normal(mean, standard_deviation, size=times.size)
    return force_matrix(space_dimension, dof, values)


def tabulated_force(
    time_dimension: ArrayLike,
    *,
    space_dimension: ArrayLike,
    dof: int,
    sample_time: ArrayLike,
    sample_values: ArrayLike,
) -> FloatArray:
    """Interpolate a tabulated history over the requested times."""
    times = np.asarray(time_dimension, dtype=np.float64)
    samples = np.asarray(sample_time, dtype=np.float64)
    values = np.asarray(sample_values, dtype=np.float64)
    if times.ndim != 1:
        raise ValueError("time_dimension must be one-dimensional")
    if samples.ndim != 1 or values.ndim != 1:
        raise ValueError("sample_time and sample_values must be one-dimensional")
    if samples.size == 0 or samples.size != values.size:
        raise ValueError("sample_time and sample_values must have the same length")
    if not all(np.all(np.isfinite(array)) for array in (times, samples, values)):
        raise ValueError("tabulated force inputs must contain finite values")
    if np.any(np.diff(samples) <= 0.0):
        raise ValueError("sample_time must be strictly increasing")
    interpolated = np.interp(times, samples, values, left=0.0, right=0.0)
    return force_matrix(space_dimension, dof, interpolated)


def combine_forces(*forces: ArrayLike) -> FloatArray:
    """Add force-history matrices together."""
    if not forces:
        raise ValueError("at least one force matrix is required")
    return np.sum(np.stack(forces), axis=0, dtype=np.float64)


def distributed_force(
    time_dimension: ArrayLike,
    *,
    space_dimension: ArrayLike,
    function: SpatialLoad,
) -> FloatArray:
    """Evaluate a distributed force p(x, t) over space and time."""
    times = np.asarray(time_dimension, dtype=np.float64)
    spaces = np.asarray(space_dimension, dtype=np.float64)
    if times.ndim != 1:
        raise ValueError("time_dimension must be one-dimensional")
    if spaces.ndim != 1:
        raise ValueError("space_dimension must be one-dimensional")
    if spaces.size == 0:
        raise ValueError("space_dimension must contain at least one value")

    values = np.asarray(
        function(spaces[:, np.newaxis], times[np.newaxis, :]),
        dtype=np.float64,
    )
    if values.shape != (spaces.size, times.size):
        raise ValueError("the force must return a space-by-time matrix")
    return values


def uniform_load(
    time_dimension: ArrayLike,
    *,
    space_dimension: ArrayLike,
    amplitude: float,
) -> FloatArray:
    """Return a uniform force over space and time."""
    times = np.asarray(time_dimension, dtype=np.float64)
    spaces = np.asarray(space_dimension, dtype=np.float64)
    if times.ndim != 1:
        raise ValueError("time_dimension must be one-dimensional")
    if spaces.ndim != 1:
        raise ValueError("space_dimension must be one-dimensional")
    if spaces.size == 0:
        raise ValueError("space_dimension must contain at least one value")
    return np.full((spaces.size, times.size), amplitude, dtype=np.float64)


def harmonic_distributed_load(
    time_dimension: ArrayLike,
    *,
    space_dimension: ArrayLike,
    amplitude: float,
    frequency: float,
    phase: float = 0.0,
    spatial_profile: SpatialProfile | None = None,
) -> FloatArray:
    """Return a harmonic distributed force over space and time."""
    times = np.asarray(time_dimension, dtype=np.float64)
    spaces = np.asarray(space_dimension, dtype=np.float64)
    if times.ndim != 1:
        raise ValueError("time_dimension must be one-dimensional")
    if spaces.ndim != 1:
        raise ValueError("space_dimension must be one-dimensional")
    if spaces.size == 0:
        raise ValueError("space_dimension must contain at least one value")

    if spatial_profile is None:
        spatial_shape = np.ones(spaces.size, dtype=np.float64)
    else:
        spatial_shape = np.asarray(spatial_profile(spaces), dtype=np.float64)
        if spatial_shape.shape != spaces.shape:
            raise ValueError("spatial_profile must match space_dimension")

    time_history = amplitude * np.sin(2.0 * pi * frequency * times + phase)
    return spatial_shape[:, np.newaxis] * time_history[np.newaxis, :]


def moving_distributed_load(
    time_dimension: ArrayLike,
    *,
    space_dimension: ArrayLike,
    amplitude: float,
    width: float,
    speed: float,
    start_position: float = 0.0,
) -> FloatArray:
    """Return a rectangular load moving over space and time."""
    if width <= 0.0:
        raise ValueError("width must be positive")

    times = np.asarray(time_dimension, dtype=np.float64)
    spaces = np.asarray(space_dimension, dtype=np.float64)
    if times.ndim != 1:
        raise ValueError("time_dimension must be one-dimensional")
    if spaces.ndim != 1:
        raise ValueError("space_dimension must be one-dimensional")
    if spaces.size == 0:
        raise ValueError("space_dimension must contain at least one value")

    centers = start_position + speed * times
    distance = np.abs(spaces[:, np.newaxis] - centers[np.newaxis, :])
    active = distance <= 0.5 * width
    return amplitude * active.astype(np.float64)


def point_force(
    time_dimension: ArrayLike,
    *,
    space_dimension: ArrayLike,
    mode_shapes: ModeShapes,
    position: float,
    amplitude: float,
) -> FloatArray:
    """Project a stationary point force over the time dimension."""
    times = np.asarray(time_dimension, dtype=np.float64)
    spaces = np.asarray(space_dimension, dtype=np.float64)
    if times.ndim != 1:
        raise ValueError("time_dimension must be one-dimensional")
    if spaces.ndim != 1:
        raise ValueError("space_dimension must be one-dimensional")
    if spaces.size == 0:
        raise ValueError("space_dimension must contain at least one value")

    modes_at_position = np.asarray(mode_shapes(position), dtype=np.float64)
    if modes_at_position.shape != spaces.shape:
        raise ValueError("mode_shapes must match space_dimension")

    column = amplitude * modes_at_position[:, np.newaxis]
    return np.repeat(column, times.size, axis=1)


def moving_force(
    time_dimension: ArrayLike,
    *,
    space_dimension: ArrayLike,
    mode_shapes: ModeShapes,
    length: float,
    amplitude: float,
    speed: float,
    start_position: float = 0.0,
) -> FloatArray:
    """Project a moving point force over the time dimension."""
    if length <= 0.0:
        raise ValueError("length must be positive")

    times = np.asarray(time_dimension, dtype=np.float64)
    spaces = np.asarray(space_dimension, dtype=np.float64)
    if times.ndim != 1:
        raise ValueError("time_dimension must be one-dimensional")
    if spaces.ndim != 1:
        raise ValueError("space_dimension must be one-dimensional")
    if spaces.size == 0:
        raise ValueError("space_dimension must contain at least one value")

    matrix = np.zeros((spaces.size, times.size), dtype=np.float64)
    for column, time in enumerate(times):
        position = start_position + speed * time
        if position < 0.0 or position > length:
            continue

        modes_at_position = np.asarray(mode_shapes(position), dtype=np.float64)
        if modes_at_position.shape != spaces.shape:
            raise ValueError("mode_shapes must match space_dimension")
        matrix[:, column] = amplitude * modes_at_position

    return matrix
