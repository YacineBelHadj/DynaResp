"""Loads applied at one position on an explicit spatial axis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy import signal

from dynaresp.types import FloatArray
from dynaresp.validation import finite_float, positive_float

from .base import Load, LoadHistory, PointForceComponent


def _point_field(
    load: Load,
    time: FloatArray,
    positions: FloatArray,
    location: float,
    profile: ArrayLike,
) -> LoadHistory:
    """Package a profile as an exact point force."""
    values = np.asarray(profile, dtype=np.float64)
    if values.shape != time.shape or not np.all(np.isfinite(values)):
        raise ValueError("force profile must be a finite vector matching time")
    component = PointForceComponent(
        np.full(time.size, location, dtype=np.float64),
        values,
        np.ones(time.size, dtype=np.bool_),
    )
    return LoadHistory(
        time,
        positions,
        np.zeros((positions.size, time.size), dtype=np.float64),
        load.to_config(),
        (component,),
    )


@dataclass(frozen=True)
class WhiteNoise(Load):
    """Independent Gaussian force samples at one exact position.

    Args:
        rms: Standard deviation of the random force (and RMS when ``mean`` is
            zero), normally in newtons.
        position: Physical coordinate or integer DOF index of the point force.
        mean: Mean force in the same units as ``rms``.

    Pass a seed to :meth:`Load.generate` for a reproducible realization. The
    force is projected at ``position`` without snapping to the reporting grid.
    """

    rms: float
    position: float = 0.0
    mean: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "rms",
            positive_float("rms", self.rms, allow_zero=True),
        )
        object.__setattr__(self, "position", finite_float("position", self.position))
        object.__setattr__(self, "mean", finite_float("mean", self.mean))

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
    """A sinusoidal force switched on at one exact position and time.

    Args:
        amplitude: Signed peak force, normally in newtons.
        frequency: Frequency in hertz; zero is allowed.
        position: Physical coordinate or integer DOF index of the point force.
        phase: Phase at ``start_time`` in radians.
        start_time: Switch-on time in seconds. The force is zero before it.
    """

    amplitude: float
    frequency: float
    position: float = 0.0
    phase: float = 0.0
    start_time: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "amplitude",
            finite_float("amplitude", self.amplitude),
        )
        object.__setattr__(
            self,
            "frequency",
            positive_float("frequency", self.frequency, allow_zero=True),
        )
        object.__setattr__(self, "position", finite_float("position", self.position))
        object.__setattr__(self, "phase", finite_float("phase", self.phase))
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
        tau = np.maximum(time - self.start_time, 0.0)
        profile = self.amplitude * np.sin(
            2.0 * np.pi * self.frequency * tau + self.phase
        )
        profile[time < self.start_time] = 0.0
        return _point_field(self, time, positions, self.position, profile)


@dataclass(frozen=True)
class Impulse(Load):
    """A point impulse represented at the nearest simulation time sample.

    Args:
        magnitude: Signed impulse, normally in newton-seconds.
        position: Physical coordinate or integer DOF index of the point force.
        time: Requested impulse time in seconds; it must lie inside the
            simulation window.

    The selected sample receives ``magnitude / dt``, preserving the requested
    impulse under rectangular integration on the uniform time axis. Spatial
    projection still uses the exact ``position``.
    """

    magnitude: float
    position: float = 0.0
    time: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "magnitude",
            finite_float("magnitude", self.magnitude),
        )
        object.__setattr__(self, "position", finite_float("position", self.position))
        object.__setattr__(self, "time", finite_float("time", self.time))

    def _generate(
        self,
        time: FloatArray,
        positions: FloatArray,
        rng: np.random.Generator,
    ) -> LoadHistory:
        del rng
        if not time[0] <= self.time <= time[-1]:
            raise ValueError("impulse time must lie within the simulation time axis")
        profile = np.zeros(time.size, dtype=np.float64)
        index = int(np.argmin(np.abs(time - self.time)))
        profile[index] = self.magnitude / float(time[1] - time[0])
        return _point_field(self, time, positions, self.position, profile)


@dataclass(frozen=True)
class Chirp(Load):
    """A finite-duration sinusoidal frequency sweep at one exact position.

    Args:
        amplitude: Signed peak force, normally in newtons.
        start_frequency: Positive initial frequency in hertz.
        end_frequency: Positive final frequency in hertz.
        position: Physical coordinate or integer DOF index of the point force.
        start_time: Sweep start in seconds; force is zero before this time.
        sweep_duration: Sweep duration in seconds. When omitted, the sweep ends
            at the final simulation time.
        method: ``"linear"`` or ``"logarithmic"`` frequency interpolation.

    Samples at and beyond ``start_time + sweep_duration`` are zero.
    """

    amplitude: float
    start_frequency: float
    end_frequency: float
    position: float = 0.0
    start_time: float = 0.0
    sweep_duration: float | None = None
    method: Literal["linear", "logarithmic"] = "linear"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "amplitude",
            finite_float("amplitude", self.amplitude),
        )
        object.__setattr__(
            self,
            "start_frequency",
            positive_float("start_frequency", self.start_frequency),
        )
        object.__setattr__(
            self,
            "end_frequency",
            positive_float("end_frequency", self.end_frequency),
        )
        object.__setattr__(self, "position", finite_float("position", self.position))
        object.__setattr__(
            self,
            "start_time",
            finite_float("start_time", self.start_time),
        )
        if self.sweep_duration is not None:
            object.__setattr__(
                self,
                "sweep_duration",
                positive_float("sweep_duration", self.sweep_duration),
            )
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
    """A measured or prescribed force history at one exact position.

    Args:
        values: Non-empty finite force samples, normally in newtons.
        position: Physical coordinate or integer DOF index of the point force.
        sample_times: Optional increasing sample times in seconds. When given,
            values are linearly interpolated onto the simulation time axis and
            are zero outside this interval. When omitted, ``values`` must match
            the simulation time axis one-for-one.
        scale: Multiplicative factor applied after interpolation.

    Input arrays are copied and made read-only during construction.
    """

    values: ArrayLike
    position: float = 0.0
    sample_times: ArrayLike | None = None
    scale: float = 1.0

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=np.float64)
        if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
            raise ValueError("values must be a non-empty finite vector")
        values = values.copy()
        values.flags.writeable = False
        object.__setattr__(self, "values", values)
        if self.sample_times is not None:
            samples = np.asarray(self.sample_times, dtype=np.float64)
            if (
                samples.shape != values.shape
                or not np.all(np.isfinite(samples))
                or np.any(np.diff(samples) <= 0.0)
            ):
                raise ValueError(
                    "sample_times must be finite, increasing, and match values"
                )
            samples = samples.copy()
            samples.flags.writeable = False
            object.__setattr__(self, "sample_times", samples)
        object.__setattr__(self, "position", finite_float("position", self.position))
        object.__setattr__(self, "scale", finite_float("scale", self.scale))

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
