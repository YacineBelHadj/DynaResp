"""Reproducible studies with built-in or user-defined sampling functions."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral
from typing import Protocol, TypeAlias, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dynaresp.dataset import Dataset
from dynaresp.model import MDOF, Beam
from dynaresp.sensor import Sensor

FloatArray = NDArray[np.float64]
Model: TypeAlias = MDOF | Beam
ModelBuilder: TypeAlias = Callable[[dict[str, float]], Model]
LoadBuilder: TypeAlias = Callable[[dict[str, float], Model, FloatArray], ArrayLike]
SamplerFunction: TypeAlias = Callable[[np.random.Generator], float]


@runtime_checkable
class Distribution(Protocol):
    """An object that draws one scalar from a NumPy random generator."""

    def sample(self, rng: np.random.Generator) -> float:
        """Draw one value."""


@dataclass(frozen=True)
class Normal:
    """A normally distributed environmental or operational variable."""

    mean: float
    standard_deviation: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.mean):
            raise ValueError("mean must be finite")
        if not np.isfinite(self.standard_deviation) or self.standard_deviation < 0.0:
            raise ValueError("standard_deviation must be finite and non-negative")

    def sample(self, rng: np.random.Generator) -> float:
        """Draw one value."""
        return float(rng.normal(self.mean, self.standard_deviation))


@dataclass(frozen=True)
class Uniform:
    """A uniformly distributed environmental or operational variable."""

    low: float
    high: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.low) or not np.isfinite(self.high):
            raise ValueError("low and high must be finite")
        if self.high <= self.low:
            raise ValueError("high must be greater than low")

    def sample(self, rng: np.random.Generator) -> float:
        """Draw one value."""
        return float(rng.uniform(self.low, self.high))


Variable: TypeAlias = Distribution | SamplerFunction


def _sample_variable(variable: Variable, rng: np.random.Generator) -> float:
    raw_value = (
        variable.sample(rng) if isinstance(variable, Distribution) else variable(rng)
    )
    value = float(raw_value)
    if not np.isfinite(value):
        raise ValueError("samplers must return finite scalar values")
    return value


def _callable_name(value: object) -> str:
    target = value if callable(value) else type(value)
    module = getattr(target, "__module__", type(target).__module__)
    name = getattr(target, "__qualname__", type(target).__qualname__)
    return f"{module}.{name}"


def _describe_variable(variable: Variable) -> dict[str, object]:
    if isinstance(variable, Normal):
        return {
            "type": "normal",
            "mean": variable.mean,
            "standard_deviation": variable.standard_deviation,
        }
    if isinstance(variable, Uniform):
        return {
            "type": "uniform",
            "low": variable.low,
            "high": variable.high,
        }
    return {"type": "custom", "callable": _callable_name(variable)}


def _describe_model(model: Model) -> dict[str, object]:
    if isinstance(model, Beam):
        return {
            "type": type(model).__name__,
            "length": model.length,
            "young_modulus": model.young_modulus,
            "density": model.density,
            "area": model.area,
            "second_moment": model.second_moment,
            "boundary": model.boundary,
            "damping_ratio": model.damping_ratio,
            "n_modes": model.n_modes,
        }
    return {
        "type": type(model).__name__,
        "labels": list(model.labels),
    }


def _stack_samples(values: list[FloatArray], name: str) -> FloatArray:
    try:
        return np.asarray(np.stack(values), dtype=np.float64)
    except ValueError as error:
        raise ValueError(
            f"{name} changed shape between samples; dense studies require "
            "a consistent number of DOFs and output positions"
        ) from error


class Study:
    """Generate and fully record repeated responses under sampled conditions."""

    def __init__(
        self,
        *,
        model: ModelBuilder,
        load: LoadBuilder,
        sensors: Sequence[Sensor],
        variability: Mapping[str, Variable],
        duration: float,
        sample_rate: float,
        outputs: Sequence[str] = (),
        mode_shape_positions: ArrayLike | None = None,
        record_full_response: bool = True,
        interpolate_force: bool = False,
        metadata: Mapping[str, object] | None = None,
    ) -> None:
        if not np.isfinite(duration) or duration <= 0.0:
            raise ValueError("duration must be a finite positive value")
        if not np.isfinite(sample_rate) or sample_rate <= 0.0:
            raise ValueError("sample_rate must be a finite positive value")
        if not callable(model) or not callable(load):
            raise TypeError("model and load must be callable")
        if any(not isinstance(sensor, Sensor) for sensor in sensors):
            raise TypeError("sensors must contain Sensor instances")
        if any(not isinstance(name, str) or not name for name in variability):
            raise ValueError("variability names must be non-empty strings")
        if any(
            not isinstance(variable, Distribution) and not callable(variable)
            for variable in variability.values()
        ):
            raise TypeError("each variable must provide sample(rng) or be callable")

        requested_outputs = tuple(outputs)
        allowed_outputs = {"natural_frequencies", "mode_shapes"}
        if len(set(requested_outputs)) != len(requested_outputs):
            raise ValueError("outputs must not contain duplicates")
        if not set(requested_outputs) <= allowed_outputs:
            raise ValueError("outputs can contain natural_frequencies and mode_shapes")

        time_dimension = np.arange(
            0.0,
            duration,
            1.0 / sample_rate,
            dtype=np.float64,
        )
        if time_dimension.size < 2:
            raise ValueError("duration and sample_rate must produce at least two times")

        positions = (
            None
            if mode_shape_positions is None
            else np.asarray(mode_shape_positions, dtype=np.float64).copy()
        )
        if positions is not None:
            if positions.ndim != 1 or positions.size == 0:
                raise ValueError("mode_shape_positions must be a non-empty vector")
            if not np.all(np.isfinite(positions)):
                raise ValueError("mode_shape_positions must contain finite values")

        self.model = model
        self.load = load
        self.sensors = tuple(sensors)
        self.variability = dict(variability)
        self.duration = float(duration)
        self.sample_rate = float(sample_rate)
        self.time_dimension = time_dimension
        self.outputs = requested_outputs
        self.mode_shape_positions = positions
        self.record_full_response = bool(record_full_response)
        self.interpolate_force = bool(interpolate_force)
        self.metadata = deepcopy(dict(metadata or {}))

    def generate(self, samples: int, *, seed: int | None = None) -> Dataset:
        """Run the study and return every sampled input and requested result."""
        if (
            isinstance(samples, bool)
            or not isinstance(samples, Integral)
            or samples <= 0
        ):
            raise ValueError("samples must be a positive integer")

        sample_count = int(samples)
        rng = np.random.default_rng(seed)
        eov_samples = {
            name: np.empty(sample_count, dtype=np.float64) for name in self.variability
        }
        measurement_samples: list[FloatArray] = []
        frequency_samples: list[FloatArray] = []
        mode_shape_samples: list[FloatArray] = []
        force_samples: list[FloatArray] = []
        displacement_samples: list[FloatArray] = []
        velocity_samples: list[FloatArray] = []
        acceleration_samples: list[FloatArray] = []
        mass_samples: list[FloatArray] = []
        damping_samples: list[FloatArray] = []
        stiffness_samples: list[FloatArray] = []
        model_types: list[str] = []
        model_descriptions: list[dict[str, object]] = []
        recorded_mode_shape_positions = self.mode_shape_positions

        for sample_index in range(sample_count):
            try:
                eov = {
                    name: _sample_variable(variable, rng)
                    for name, variable in self.variability.items()
                }
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"failed to sample study variables for sample {sample_index}"
                ) from error
            for name, value in eov.items():
                eov_samples[name][sample_index] = value

            model = self.model(dict(eov))
            if not isinstance(model, (MDOF, Beam)):
                raise TypeError("model builder must return an MDOF or Beam")
            force = self.load(dict(eov), model, self.time_dimension.copy())
            response = model.excite(
                force,
                self.time_dimension,
                interpolate_force=self.interpolate_force,
            )

            measurements = (
                np.stack([sensor.measure(response) for sensor in self.sensors])
                if self.sensors
                else np.empty((0, self.time_dimension.size), dtype=np.float64)
            )
            measurement_samples.append(np.asarray(measurements, dtype=np.float64))
            model_types.append(type(model).__name__)
            model_descriptions.append(_describe_model(model))

            if self.record_full_response:
                force_samples.append(response.force)
                displacement_samples.append(response.displacement)
                velocity_samples.append(response.velocity)
                acceleration_samples.append(response.acceleration)
                mass_samples.append(np.asarray(model.mass, dtype=np.float64))
                damping_samples.append(np.asarray(model.damping, dtype=np.float64))
                stiffness_samples.append(np.asarray(model.stiffness, dtype=np.float64))

            if "natural_frequencies" in self.outputs:
                frequency_samples.append(
                    np.asarray(model.natural_frequencies, dtype=np.float64)
                )

            if "mode_shapes" in self.outputs:
                if isinstance(model, Beam):
                    if recorded_mode_shape_positions is None:
                        raise ValueError(
                            "mode_shape_positions are required for a Beam study"
                        )
                    shapes = model.mode_shapes(recorded_mode_shape_positions)
                else:
                    shapes = model.mode_shapes
                    if recorded_mode_shape_positions is None:
                        recorded_mode_shape_positions = model.space_dimension.copy()
                mode_shape_samples.append(np.asarray(shapes, dtype=np.float64))

        study_metadata: dict[str, object] = {
            "study": {
                "duration": self.duration,
                "sample_rate": self.sample_rate,
                "samples": sample_count,
                "seed": seed,
                "record_full_response": self.record_full_response,
                "interpolate_force": self.interpolate_force,
                "variability": {
                    name: _describe_variable(variable)
                    for name, variable in self.variability.items()
                },
            },
            "models": model_descriptions,
            "user": deepcopy(self.metadata),
        }

        return Dataset(
            time_dimension=self.time_dimension,
            measurements=_stack_samples(measurement_samples, "measurements"),
            eov=eov_samples,
            sensor_quantities=tuple(sensor.quantity for sensor in self.sensors),
            sensor_locations=np.asarray(
                [sensor.location for sensor in self.sensors],
                dtype=np.float64,
            ),
            natural_frequencies=(
                _stack_samples(frequency_samples, "natural_frequencies")
                if "natural_frequencies" in self.outputs
                else None
            ),
            mode_shapes=(
                _stack_samples(mode_shape_samples, "mode_shapes")
                if "mode_shapes" in self.outputs
                else None
            ),
            mode_shape_positions=(
                recorded_mode_shape_positions if "mode_shapes" in self.outputs else None
            ),
            force=(
                _stack_samples(force_samples, "force")
                if self.record_full_response
                else None
            ),
            displacement=(
                _stack_samples(displacement_samples, "displacement")
                if self.record_full_response
                else None
            ),
            velocity=(
                _stack_samples(velocity_samples, "velocity")
                if self.record_full_response
                else None
            ),
            acceleration=(
                _stack_samples(acceleration_samples, "acceleration")
                if self.record_full_response
                else None
            ),
            mass=(
                _stack_samples(mass_samples, "mass")
                if self.record_full_response
                else None
            ),
            damping=(
                _stack_samples(damping_samples, "damping")
                if self.record_full_response
                else None
            ),
            stiffness=(
                _stack_samples(stiffness_samples, "stiffness")
                if self.record_full_response
                else None
            ),
            model_types=model_types,
            metadata=study_metadata,
        )
