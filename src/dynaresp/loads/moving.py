"""Loads whose application point moves over physical coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dynaresp.types import ExcitationModel, FloatArray
from dynaresp.validation import finite_float, positive_float

from .base import Load, LoadHistory, validate_time


def _moving_field(
    coordinates: FloatArray,
    positions: FloatArray,
    profile: FloatArray,
    active: np.ndarray[tuple[int], np.dtype[np.bool_]],
) -> FloatArray:
    field = np.zeros((coordinates.size, positions.size), dtype=np.float64)
    coordinate_tolerance = (
        np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(coordinates)))) * 16.0
    )
    for column in np.flatnonzero(active):
        right = int(np.searchsorted(coordinates, positions[column]))
        if right == 0:
            field[0, column] += profile[column]
        elif right == coordinates.size:
            field[-1, column] += profile[column]
        elif np.isclose(
            coordinates[right],
            positions[column],
            rtol=0.0,
            atol=coordinate_tolerance,
        ):
            field[right, column] += profile[column]
        else:
            left = right - 1
            fraction = (positions[column] - coordinates[left]) / (
                coordinates[right] - coordinates[left]
            )
            field[left, column] += (1.0 - fraction) * profile[column]
            field[right, column] += fraction * profile[column]
    return field


@dataclass(frozen=True)
class MovingLoad(Load):
    """A point load moving along the system's physical coordinate grid."""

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

    def generate(
        self,
        system: ExcitationModel,
        time: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        del rng
        times = validate_time(time)
        coordinates = system.excitation_coordinates
        positions = self.start_position + self.speed * (times - self.start_time)
        active = (
            (times >= self.start_time)
            & (positions >= coordinates[0])
            & (positions <= coordinates[-1])
        )
        values = _moving_field(
            coordinates,
            positions,
            np.full(times.size, self.value, dtype=np.float64),
            active,
        )
        return LoadHistory(coordinates, values, self.to_config())


@dataclass(frozen=True)
class TwoWheelLoad(Load):
    """Two prescribed moving wheel forces separated by an axle spacing."""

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

    def generate(
        self,
        system: ExcitationModel,
        time: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        del rng
        times = validate_time(time)
        coordinates = system.excitation_coordinates
        front = self.start_position + self.speed * (times - self.start_time)
        rear = front - np.sign(self.speed) * self.wheel_spacing
        active_front = (
            (times >= self.start_time)
            & (front >= coordinates[0])
            & (front <= coordinates[-1])
        )
        active_rear = (
            (times >= self.start_time)
            & (rear >= coordinates[0])
            & (rear <= coordinates[-1])
        )
        values = _moving_field(
            coordinates,
            front,
            np.full(times.size, self.front_load),
            active_front,
        )
        values += _moving_field(
            coordinates,
            rear,
            np.full(times.size, self.rear_load),
            active_rear,
        )
        return LoadHistory(coordinates, values, self.to_config())


@dataclass(frozen=True)
class RunnerLoad(Load):
    """Highly idealized runner represented by successive half-sine contacts."""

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
        positive_float("gravity", self.gravity)

    def generate(
        self,
        system: ExcitationModel,
        time: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        del rng
        times = validate_time(time)
        coordinates = system.excitation_coordinates
        if not coordinates[0] <= self.start_position <= coordinates[-1]:
            raise ValueError("start_position must lie on the system")
        direction = float(np.sign(self.speed))
        period = 1.0 / self.step_frequency
        step_length = abs(self.speed) * period
        available = (
            coordinates[-1] - self.start_position
            if direction > 0.0
            else self.start_position - coordinates[0]
        )
        values = np.zeros((coordinates.size, times.size), dtype=np.float64)
        first_distance = 0.5 * step_length
        if first_distance > available:
            return LoadHistory(coordinates, values, self.to_config())
        contacts = int(np.floor((available - first_distance) / step_length)) + 1
        impulse = self.mass * self.gravity / self.step_frequency
        peak = np.pi * impulse / (2.0 * self.contact_duration)
        for contact in range(contacts):
            distance = (contact + 0.5) * step_length
            position = self.start_position + direction * distance
            center = self.start_time + distance / abs(self.speed)
            phase = (
                times - (center - 0.5 * self.contact_duration)
            ) / self.contact_duration
            active = (phase >= 0.0) & (phase <= 1.0)
            profile = np.zeros(times.size, dtype=np.float64)
            profile[active] = peak * np.sin(np.pi * phase[active])
            positions = np.full(times.size, position, dtype=np.float64)
            values += _moving_field(coordinates, positions, profile, active)
        return LoadHistory(coordinates, values, self.to_config())
