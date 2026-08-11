"""Loads applied at one MDOF coordinate or one physical position."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy import signal

from dynaresp.types import ExcitationModel, FloatArray
from dynaresp.validation import finite_float, positive_float

from .base import Load, LoadHistory, validate_time


def _location(dof: int | None, position: float | None) -> float:
    if dof is not None and position is not None:
        raise ValueError("provide either dof or position, not both")
    if position is not None:
        return finite_float("position", position)
    resolved = 0 if dof is None else dof
    if isinstance(resolved, bool) or not isinstance(resolved, int):
        raise TypeError("dof must be an integer")
    return float(resolved)


def _point_history(load: Load, location: float, profile: ArrayLike) -> LoadHistory:
    values = np.asarray(profile, dtype=np.float64)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("force profile must be a finite vector")
    return LoadHistory(
        coordinates=np.asarray([location], dtype=np.float64),
        values=values[None, :],
        description=load.to_config(),
    )


@dataclass(frozen=True)
class WhiteNoise(Load):
    """Gaussian white force with the requested RMS at one location."""

    rms: float
    dof: int | None = None
    position: float | None = None
    mean: float = 0.0

    def __post_init__(self) -> None:
        positive_float("rms", self.rms, allow_zero=True)
        finite_float("mean", self.mean)
        _location(self.dof, self.position)

    def generate(
        self,
        system: ExcitationModel,
        time: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        del system
        times = validate_time(time)
        profile = rng.normal(self.mean, self.rms, times.size)
        return _point_history(self, _location(self.dof, self.position), profile)


@dataclass(frozen=True)
class Harmonic(Load):
    """Sinusoidal point force."""

    amplitude: float
    frequency: float
    dof: int | None = None
    position: float | None = None
    phase: float = 0.0
    start_time: float = 0.0

    def __post_init__(self) -> None:
        finite_float("amplitude", self.amplitude)
        positive_float("frequency", self.frequency, allow_zero=True)
        finite_float("phase", self.phase)
        finite_float("start_time", self.start_time)
        _location(self.dof, self.position)

    def generate(
        self,
        system: ExcitationModel,
        time: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        del system, rng
        times = validate_time(time)
        tau = np.maximum(times - self.start_time, 0.0)
        profile = self.amplitude * np.sin(
            2.0 * np.pi * self.frequency * tau + self.phase
        )
        profile[times < self.start_time] = 0.0
        return _point_history(self, _location(self.dof, self.position), profile)


@dataclass(frozen=True)
class Impulse(Load):
    """Discrete point impulse whose ``magnitude`` is in newton-seconds."""

    magnitude: float
    dof: int | None = None
    position: float | None = None
    time: float = 0.0

    def __post_init__(self) -> None:
        finite_float("magnitude", self.magnitude)
        finite_float("time", self.time)
        _location(self.dof, self.position)

    def generate(
        self,
        system: ExcitationModel,
        time: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        del system, rng
        times = validate_time(time)
        profile = np.zeros(times.size, dtype=np.float64)
        index = int(np.argmin(np.abs(times - self.time)))
        profile[index] = self.magnitude / float(times[1] - times[0])
        return _point_history(self, _location(self.dof, self.position), profile)


@dataclass(frozen=True)
class Chirp(Load):
    """Finite-frequency sweep at one location."""

    amplitude: float
    start_frequency: float
    end_frequency: float
    dof: int | None = None
    position: float | None = None
    start_time: float = 0.0
    sweep_duration: float | None = None
    method: Literal["linear", "logarithmic"] = "linear"

    def __post_init__(self) -> None:
        finite_float("amplitude", self.amplitude)
        positive_float("start_frequency", self.start_frequency)
        positive_float("end_frequency", self.end_frequency)
        finite_float("start_time", self.start_time)
        if self.sweep_duration is not None:
            positive_float("sweep_duration", self.sweep_duration)
        if self.method not in {"linear", "logarithmic"}:
            raise ValueError("method must be linear or logarithmic")
        _location(self.dof, self.position)

    def generate(
        self,
        system: ExcitationModel,
        time: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        del system, rng
        times = validate_time(time)
        duration = self.sweep_duration or float(times[-1] - self.start_time)
        if duration <= 0.0:
            raise ValueError("sweep duration must overlap the simulation")
        tau = np.clip(times - self.start_time, 0.0, duration)
        profile = self.amplitude * signal.chirp(
            tau,
            f0=self.start_frequency,
            f1=self.end_frequency,
            t1=duration,
            method=self.method,
        )
        profile[(times < self.start_time) | (times >= self.start_time + duration)] = 0
        return _point_history(self, _location(self.dof, self.position), profile)


@dataclass(frozen=True)
class TimeSeries(Load):
    """A measured or user-supplied point-force history."""

    values: ArrayLike
    dof: int | None = None
    position: float | None = None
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
        finite_float("scale", self.scale)
        _location(self.dof, self.position)

    def generate(
        self,
        system: ExcitationModel,
        time: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        del system, rng
        times = validate_time(time)
        values = np.asarray(self.values, dtype=np.float64)
        if self.sample_times is None:
            if values.shape != times.shape:
                raise ValueError(
                    "values must match simulation time without sample_times"
                )
            profile = values
        else:
            sample_times = np.asarray(self.sample_times, dtype=np.float64)
            profile = np.interp(times, sample_times, values, left=0.0, right=0.0)
        return _point_history(
            self,
            _location(self.dof, self.position),
            self.scale * profile,
        )
