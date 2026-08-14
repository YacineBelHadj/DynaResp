"""Loads applied at one position on an explicit spatial axis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy import signal

from dynaresp.types import FloatArray
from dynaresp.validation import finite_float, positive_float

from .base import Load, LoadHistory


def _point_field(
    load: Load,
    time: FloatArray,
    positions: FloatArray,
    location: float,
    profile: ArrayLike,
) -> LoadHistory:
    if not positions[0] <= location <= positions[-1]:
        raise ValueError("load position must lie on the supplied position axis")
    values = np.asarray(profile, dtype=np.float64)
    if values.shape != time.shape or not np.all(np.isfinite(values)):
        raise ValueError("force profile must be a finite vector matching time")
    field = np.zeros((positions.size, time.size), dtype=np.float64)
    field[int(np.argmin(np.abs(positions - location)))] = values
    return LoadHistory(time, positions, field, load.to_config())


@dataclass(frozen=True)
class WhiteNoise(Load):
    """Gaussian white force with the requested RMS at one position."""

    rms: float
    position: float = 0.0
    mean: float = 0.0

    def __post_init__(self) -> None:
        positive_float("rms", self.rms, allow_zero=True)
        finite_float("position", self.position)
        finite_float("mean", self.mean)

    def _generate(
        self,
        time: FloatArray,
        positions: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        profile = rng.normal(self.mean, self.rms, time.size)
        return _point_field(self, time, positions, self.position, profile)


@dataclass(frozen=True)
class Harmonic(Load):
    """Sinusoidal force at one position."""

    amplitude: float
    frequency: float
    position: float = 0.0
    phase: float = 0.0
    start_time: float = 0.0

    def __post_init__(self) -> None:
        finite_float("amplitude", self.amplitude)
        positive_float("frequency", self.frequency, allow_zero=True)
        finite_float("position", self.position)
        finite_float("phase", self.phase)
        finite_float("start_time", self.start_time)

    def _generate(
        self,
        time: FloatArray,
        positions: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        del rng
        tau = np.maximum(time - self.start_time, 0.0)
        profile = self.amplitude * np.sin(
            2.0 * np.pi * self.frequency * tau + self.phase
        )
        profile[time < self.start_time] = 0.0
        return _point_field(self, time, positions, self.position, profile)


@dataclass(frozen=True)
class Impulse(Load):
    """Discrete impulse whose ``magnitude`` is in newton-seconds."""

    magnitude: float
    position: float = 0.0
    time: float = 0.0

    def __post_init__(self) -> None:
        finite_float("magnitude", self.magnitude)
        finite_float("position", self.position)
        finite_float("time", self.time)

    def _generate(
        self,
        time: FloatArray,
        positions: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        del rng
        profile = np.zeros(time.size, dtype=np.float64)
        index = int(np.argmin(np.abs(time - self.time)))
        profile[index] = self.magnitude / float(time[1] - time[0])
        return _point_field(self, time, positions, self.position, profile)


@dataclass(frozen=True)
class Chirp(Load):
    """Finite-frequency sweep at one position."""

    amplitude: float
    start_frequency: float
    end_frequency: float
    position: float = 0.0
    start_time: float = 0.0
    sweep_duration: float | None = None
    method: Literal["linear", "logarithmic"] = "linear"

    def __post_init__(self) -> None:
        finite_float("amplitude", self.amplitude)
        positive_float("start_frequency", self.start_frequency)
        positive_float("end_frequency", self.end_frequency)
        finite_float("position", self.position)
        finite_float("start_time", self.start_time)
        if self.sweep_duration is not None:
            positive_float("sweep_duration", self.sweep_duration)
        if self.method not in {"linear", "logarithmic"}:
            raise ValueError("method must be linear or logarithmic")

    def _generate(
        self,
        time: FloatArray,
        positions: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        del rng
        duration = self.sweep_duration or float(time[-1] - self.start_time)
        if duration <= 0.0:
            raise ValueError("sweep duration must overlap the simulation")
        tau = np.clip(time - self.start_time, 0.0, duration)
        profile = self.amplitude * signal.chirp(
            tau,
            f0=self.start_frequency,
            f1=self.end_frequency,
            t1=duration,
            method=self.method,
        )
        profile[(time < self.start_time) | (time >= self.start_time + duration)] = 0
        return _point_field(self, time, positions, self.position, profile)


@dataclass(frozen=True)
class TimeSeries(Load):
    """A measured or user-supplied force history at one position."""

    values: ArrayLike
    position: float = 0.0
    sample_times: ArrayLike | None = None
    scale: float = 1.0

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=np.float64)
        if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
            raise ValueError("values must be a non-empty finite vector")
        if self.sample_times is not None:
            samples = np.asarray(self.sample_times, dtype=np.float64)
            if samples.shape != values.shape or np.any(np.diff(samples) <= 0.0):
                raise ValueError("sample_times must be increasing and match values")
        finite_float("position", self.position)
        finite_float("scale", self.scale)

    def _generate(
        self,
        time: FloatArray,
        positions: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        del rng
        values = np.asarray(self.values, dtype=np.float64)
        if self.sample_times is None:
            if values.shape != time.shape:
                raise ValueError("values must match time without sample_times")
            profile = values
        else:
            sample_times = np.asarray(self.sample_times, dtype=np.float64)
            profile = np.interp(time, sample_times, values, left=0.0, right=0.0)
        return _point_field(
            self,
            time,
            positions,
            self.position,
            self.scale * profile,
        )
