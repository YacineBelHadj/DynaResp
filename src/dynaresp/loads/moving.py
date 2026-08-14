"""Idealized moving loads on a caller-supplied position axis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dynaresp.types import FloatArray
from dynaresp.validation import finite_float, positive_float

from .base import Load, LoadHistory


def _moving_field(
    axis: FloatArray,
    moving_positions: FloatArray,
    profile: FloatArray,
    active: np.ndarray[tuple[int], np.dtype[np.bool_]],
) -> FloatArray:
    """Place each active point force at its nearest supplied position."""
    field = np.zeros((axis.size, moving_positions.size), dtype=np.float64)
    columns = np.flatnonzero(active)
    if columns.size:
        rows = np.argmin(
            np.abs(axis[:, None] - moving_positions[columns][None, :]),
            axis=0,
        )
        field[rows, columns] += profile[columns]
    return field


@dataclass(frozen=True)
class MovingLoad(Load):
    """One point force moving at constant speed."""

    value: float
    speed: float
    start_position: float = 0.0
    start_time: float = 0.0

    def __post_init__(self) -> None:
        finite_float("value", self.value)
        if finite_float("speed", self.speed) == 0.0:
            raise ValueError("speed must be non-zero")
        finite_float("start_position", self.start_position)
        finite_float("start_time", self.start_time)

    def _generate(
        self,
        time: FloatArray,
        positions: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        del rng
        moving_positions = self.start_position + self.speed * (time - self.start_time)
        active = (
            (time >= self.start_time)
            & (moving_positions >= positions[0])
            & (moving_positions <= positions[-1])
        )
        values = _moving_field(
            positions,
            moving_positions,
            np.full(time.size, self.value, dtype=np.float64),
            active,
        )
        return LoadHistory(time, positions, values, self.to_config())


@dataclass(frozen=True)
class TwoWheelLoad(Load):
    """Two moving point forces separated by a fixed wheel spacing."""

    front_load: float
    rear_load: float
    speed: float
    wheel_spacing: float
    start_position: float = 0.0
    start_time: float = 0.0

    def __post_init__(self) -> None:
        finite_float("front_load", self.front_load)
        finite_float("rear_load", self.rear_load)
        if finite_float("speed", self.speed) == 0.0:
            raise ValueError("speed must be non-zero")
        positive_float("wheel_spacing", self.wheel_spacing)
        finite_float("start_position", self.start_position)
        finite_float("start_time", self.start_time)

    def _generate(
        self,
        time: FloatArray,
        positions: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        del rng
        front = self.start_position + self.speed * (time - self.start_time)
        rear = front - np.sign(self.speed) * self.wheel_spacing
        active_front = (
            (time >= self.start_time)
            & (front >= positions[0])
            & (front <= positions[-1])
        )
        active_rear = (
            (time >= self.start_time) & (rear >= positions[0]) & (rear <= positions[-1])
        )
        values = _moving_field(
            positions,
            front,
            np.full(time.size, self.front_load, dtype=np.float64),
            active_front,
        )
        values += _moving_field(
            positions,
            rear,
            np.full(time.size, self.rear_load, dtype=np.float64),
            active_rear,
        )
        return LoadHistory(time, positions, values, self.to_config())


@dataclass(frozen=True)
class RunnerLoad(Load):
    """Successive stationary foot contacts along the position axis."""

    mass: float
    speed: float
    step_frequency: float
    contact_duration: float
    start_position: float = 0.0
    start_time: float = 0.0
    gravity: float = 9.81

    def __post_init__(self) -> None:
        positive_float("mass", self.mass)
        if finite_float("speed", self.speed) == 0.0:
            raise ValueError("speed must be non-zero")
        frequency = positive_float("step_frequency", self.step_frequency)
        duration = positive_float("contact_duration", self.contact_duration)
        if duration > 1.0 / frequency:
            raise ValueError("contact_duration cannot exceed the step period")
        finite_float("start_position", self.start_position)
        finite_float("start_time", self.start_time)
        positive_float("gravity", self.gravity)

    def _generate(
        self,
        time: FloatArray,
        positions: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        del rng
        if not positions[0] <= self.start_position <= positions[-1]:
            raise ValueError("start_position must lie on the supplied position axis")
        direction = float(np.sign(self.speed))
        period = 1.0 / self.step_frequency
        step_length = abs(self.speed) * period
        available = (
            positions[-1] - self.start_position
            if direction > 0.0
            else self.start_position - positions[0]
        )
        values = np.zeros((positions.size, time.size), dtype=np.float64)
        first_distance = 0.5 * step_length
        if first_distance > available:
            return LoadHistory(time, positions, values, self.to_config())

        contacts = int(np.floor((available - first_distance) / step_length)) + 1
        impulse = self.mass * self.gravity / self.step_frequency
        peak = np.pi * impulse / (2.0 * self.contact_duration)
        for contact in range(contacts):
            distance = (contact + 0.5) * step_length
            contact_position = self.start_position + direction * distance
            center = self.start_time + distance / abs(self.speed)
            phase = (
                time - (center - 0.5 * self.contact_duration)
            ) / self.contact_duration
            active = (phase >= 0.0) & (phase <= 1.0)
            profile = np.zeros(time.size, dtype=np.float64)
            profile[active] = peak * np.sin(np.pi * phase[active])
            track = np.full(time.size, contact_position, dtype=np.float64)
            values += _moving_field(positions, track, profile, active)
        return LoadHistory(time, positions, values, self.to_config())
