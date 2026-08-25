"""Idealized moving loads on a caller-supplied position axis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dynaresp.types import FloatArray
from dynaresp.validation import finite_float, positive_float

from .base import Load, LoadHistory, PointForceComponent


@dataclass(frozen=True)
class MovingLoad(Load):
    """A point force following a constant-speed trajectory.

    Args:
        value: Signed force, normally in newtons.
        speed: Non-zero travel speed in position units per second. Its sign
            selects the travel direction.
        start_position: Exact force position at ``start_time``.
        start_time: Time in seconds at which the force becomes active.

    The exact position is ``start_position + speed * (time - start_time)``.
    ``LoadHistory.values`` snaps it to the nearest reporting position only for
    inspection; simulation projects the exact position. On bounded systems
    such as beams, the force is zero after it moves outside the structure.
    """

    value: float
    speed: float
    start_position: float = 0.0
    start_time: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", finite_float("value", self.value))
        speed = finite_float("speed", self.speed)
        if speed == 0.0:
            raise ValueError("speed must be non-zero")
        object.__setattr__(self, "speed", speed)
        object.__setattr__(
            self,
            "start_position",
            finite_float("start_position", self.start_position),
        )
        object.__setattr__(
            self,
            "start_time",
            finite_float("start_time", self.start_time),
        )

    def _generate(
        self,
        time: FloatArray,
        positions: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        del rng
        moving_positions = self.start_position + self.speed * (time - self.start_time)
        active = time >= self.start_time
        component = PointForceComponent(
            moving_positions,
            np.full(time.size, self.value, dtype=np.float64),
            active,
            clip_outside=True,
        )
        return LoadHistory(
            time,
            positions,
            np.zeros((positions.size, time.size), dtype=np.float64),
            self.to_config(),
            (component,),
        )


@dataclass(frozen=True)
class TwoWheelLoad(Load):
    """Two constant-speed point forces separated by a fixed spacing.

    Args:
        front_load: Signed force carried by the front wheel, normally newtons.
        rear_load: Signed force carried by the rear wheel, normally newtons.
        speed: Non-zero speed in position units per second; sign gives travel
            direction.
        wheel_spacing: Positive distance between the exact wheel coordinates.
        start_position: Front-wheel position at ``start_time``.
        start_time: Time in seconds at which both wheel forces become active.

    Both trajectories retain exact coordinates for simulation. Their
    nearest-grid raster in ``LoadHistory.values`` is diagnostic.
    """

    front_load: float
    rear_load: float
    speed: float
    wheel_spacing: float
    start_position: float = 0.0
    start_time: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "front_load",
            finite_float("front_load", self.front_load),
        )
        object.__setattr__(
            self,
            "rear_load",
            finite_float("rear_load", self.rear_load),
        )
        speed = finite_float("speed", self.speed)
        if speed == 0.0:
            raise ValueError("speed must be non-zero")
        object.__setattr__(self, "speed", speed)
        object.__setattr__(
            self,
            "wheel_spacing",
            positive_float("wheel_spacing", self.wheel_spacing),
        )
        object.__setattr__(
            self,
            "start_position",
            finite_float("start_position", self.start_position),
        )
        object.__setattr__(
            self,
            "start_time",
            finite_float("start_time", self.start_time),
        )

    def _generate(
        self,
        time: FloatArray,
        positions: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        del rng
        front = self.start_position + self.speed * (time - self.start_time)
        rear = front - np.sign(self.speed) * self.wheel_spacing
        active_front = time >= self.start_time
        active_rear = time >= self.start_time
        front_component = PointForceComponent(
            front,
            np.full(time.size, self.front_load, dtype=np.float64),
            active_front,
            clip_outside=True,
        )
        rear_component = PointForceComponent(
            rear,
            np.full(time.size, self.rear_load, dtype=np.float64),
            active_rear,
            clip_outside=True,
        )
        return LoadHistory(
            time,
            positions,
            np.zeros((positions.size, time.size), dtype=np.float64),
            self.to_config(),
            (front_component, rear_component),
        )


@dataclass(frozen=True)
class RunnerLoad(Load):
    """Successive half-sine foot-contact forces along a travel path.

    Args:
        mass: Runner mass in kilograms.
        speed: Non-zero travel speed in position units per second; sign gives
            direction.
        step_frequency: Contact frequency in hertz.
        contact_duration: Duration of each contact in seconds. It cannot exceed
            one step period.
        start_position: Origin of the contact path.
        start_time: Origin time of the step sequence, in seconds.
        gravity: Gravitational acceleration in position units per second
            squared; defaults to ``9.81``.

    Each contact is stationary at its exact landing position and has impulse
    ``mass * gravity / step_frequency``. Exact contacts drive the simulation;
    the position-by-time raster is for reporting.
    """

    mass: float
    speed: float
    step_frequency: float
    contact_duration: float
    start_position: float = 0.0
    start_time: float = 0.0
    gravity: float = 9.81

    def __post_init__(self) -> None:
        object.__setattr__(self, "mass", positive_float("mass", self.mass))
        speed = finite_float("speed", self.speed)
        if speed == 0.0:
            raise ValueError("speed must be non-zero")
        object.__setattr__(self, "speed", speed)
        frequency = positive_float("step_frequency", self.step_frequency)
        duration = positive_float("contact_duration", self.contact_duration)
        if duration > 1.0 / frequency:
            raise ValueError("contact_duration cannot exceed the step period")
        object.__setattr__(self, "step_frequency", frequency)
        object.__setattr__(self, "contact_duration", duration)
        object.__setattr__(
            self,
            "start_position",
            finite_float("start_position", self.start_position),
        )
        object.__setattr__(
            self,
            "start_time",
            finite_float("start_time", self.start_time),
        )
        object.__setattr__(
            self,
            "gravity",
            positive_float("gravity", self.gravity),
        )

    def _generate(
        self,
        time: FloatArray,
        positions: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        del rng
        direction = float(np.sign(self.speed))
        period = 1.0 / self.step_frequency
        step_length = abs(self.speed) * period
        distributed = np.zeros((positions.size, time.size), dtype=np.float64)
        first_contact = max(
            0,
            int(
                np.ceil(
                    (time[0] - 0.5 * self.contact_duration - self.start_time) / period
                    - 0.5
                )
            ),
        )
        last_contact = int(
            np.floor(
                (time[-1] + 0.5 * self.contact_duration - self.start_time) / period
                - 0.5
            )
        )
        if last_contact < first_contact:
            return LoadHistory(time, positions, distributed, self.to_config())

        impulse = self.mass * self.gravity / self.step_frequency
        peak = np.pi * impulse / (2.0 * self.contact_duration)
        contact = np.floor((time - self.start_time) / period).astype(np.int64)
        distance = (contact + 0.5) * step_length
        center = self.start_time + (contact + 0.5) * period
        phase = (time - (center - 0.5 * self.contact_duration)) / self.contact_duration
        active = (contact >= 0) & (phase >= 0.0) & (phase <= 1.0)
        profile = np.zeros(time.size, dtype=np.float64)
        profile[active] = peak * np.sin(np.pi * phase[active])
        component = PointForceComponent(
            np.asarray(
                self.start_position + direction * distance,
                dtype=np.float64,
            ),
            profile,
            active,
            clip_outside=True,
        )
        return LoadHistory(
            time,
            positions,
            distributed,
            self.to_config(),
            (component,),
        )
