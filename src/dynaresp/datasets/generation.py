"""Callable-driven structural dataset generation."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from itertools import chain
from numbers import Integral
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from dynaresp.axes import resolve_position_axis, resolve_time_axis
from dynaresp.loads import Load
from dynaresp.sensors import Sensor
from dynaresp.simulation import simulate
from dynaresp.systems import StructuralSystem
from dynaresp.types import FloatArray

from .core import StructuralDataset


def _package_version() -> str:
    try:
        return version("dynaresp")
    except PackageNotFoundError:
        return "0+unknown"


def _safe_name(name: str) -> str:
    normalized = "".join(
        character if character.isalnum() else "_" for character in name
    )
    return normalized.strip("_")


def _callable_name(function: Callable[[Trial], object]) -> str:
    module = getattr(function, "__module__", type(function).__module__)
    name = getattr(function, "__qualname__", type(function).__qualname__)
    return f"{module}.{name}"


class Trial:
    """Seeded parameter suggestions shared by both realization builders."""

    def __init__(self, rng: np.random.Generator) -> None:
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a NumPy random Generator")
        self._rng = rng
        self._params: dict[str, float | FloatArray] = {}

    @property
    def rng(self) -> np.random.Generator:
        """The sample generator for custom or correlated random values."""
        return self._rng

    @property
    def params(self) -> dict[str, float | FloatArray]:
        """A copy of the values recorded for this realization."""
        return {
            name: value.copy() if isinstance(value, np.ndarray) else value
            for name, value in self._params.items()
        }

    def record(self, name: str, value: ArrayLike) -> float | FloatArray:
        """Record a custom numeric value as dataset ground truth."""
        if not isinstance(name, str) or not name:
            raise ValueError("parameter names must be non-empty strings")
        if name in self._params:
            raise ValueError(f"parameter {name!r} was already suggested or recorded")
        values = np.asarray(value, dtype=np.float64)
        if values.size == 0 or not np.all(np.isfinite(values)):
            raise ValueError("recorded parameters must be non-empty and finite")
        recorded: float | FloatArray
        recorded = float(values) if values.ndim == 0 else values.copy()
        self._params[name] = recorded
        return recorded.copy() if isinstance(recorded, np.ndarray) else recorded

    def suggest_float(
        self,
        name: str,
        low: float,
        high: float,
        *,
        log: bool = False,
    ) -> float:
        """Suggest a float uniformly in linear or logarithmic space."""
        lower = float(low)
        upper = float(high)
        if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
            raise ValueError("suggest_float requires finite bounds with low < high")
        if log:
            if lower <= 0.0:
                raise ValueError("log suggestions require low > 0")
            value = float(np.exp(self._rng.uniform(np.log(lower), np.log(upper))))
        else:
            value = float(self._rng.uniform(lower, upper))
        return float(self.record(name, value))

    def suggest_int(self, name: str, low: int, high: int) -> int:
        """Suggest an integer on the inclusive interval ``[low, high]``."""
        if (
            isinstance(low, bool)
            or isinstance(high, bool)
            or not isinstance(low, Integral)
            or not isinstance(high, Integral)
            or high < low
        ):
            raise ValueError("suggest_int requires integer bounds with low <= high")
        value = int(self._rng.integers(int(low), int(high) + 1))
        self.record(name, value)
        return value

    def suggest_categorical(self, name: str, choices: Sequence[float]) -> float:
        """Suggest one finite numeric value from ``choices``."""
        values = np.asarray(choices, dtype=np.float64)
        if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
            raise ValueError("choices must be a non-empty finite numeric sequence")
        value = float(values[int(self._rng.integers(0, values.size))])
        return float(self.record(name, value))


@dataclass(frozen=True)
class _GeneratedSample:
    arrays: dict[str, np.ndarray]
    parameter_names: tuple[str, ...]
    system_type: str


class _GenerationPlan:
    def __init__(
        self,
        system_builder: Callable[[Trial], StructuralSystem],
        load_builder: Callable[[Trial], Load],
        sensors: Sequence[Sensor],
        time: FloatArray,
        positions: FloatArray,
    ) -> None:
        self.system_builder = system_builder
        self.load_builder = load_builder
        self.sensors = tuple(sensors)
        self.time = time
        self.positions = positions

    @staticmethod
    def sample_seed(base_seed: int, index: int) -> int:
        state = np.random.SeedSequence([base_seed, index]).generate_state(
            1,
            dtype=np.uint64,
        )
        return int(state[0])

    def create_sample(self, base_seed: int, index: int) -> _GeneratedSample:
        sample_seed = self.sample_seed(base_seed, index)
        rng = np.random.default_rng(sample_seed)
        trial = Trial(rng)
        try:
            system = self.system_builder(trial)
            if not isinstance(system, StructuralSystem):
                raise TypeError("system_builder must return a StructuralSystem")
            load = self.load_builder(trial)
            if not isinstance(load, Load):
                raise TypeError("load_builder must return a Load")
            result = simulate(
                system=system,
                load=load,
                sensors=self.sensors,
                time=self.time,
                positions=self.positions,
                _rng=rng,
            )
        except Exception as error:
            raise RuntimeError(f"failed to generate dataset sample {index}") from error

        arrays: dict[str, np.ndarray] = {
            "signal": result.signal,
            "clean_signal": result.clean_signal,
            "response/displacement": result.displacement,
            "response/velocity": result.velocity,
            "response/acceleration": result.acceleration,
            "system/mass_matrix": result.mass_matrix,
            "system/damping_matrix": result.damping_matrix,
            "system/stiffness_matrix": result.stiffness_matrix,
            "modal/frequencies_hz": result.frequencies,
            "modal/mode_shapes": result.mode_shapes,
            "load/force": result.force,
            "load/values": result.load_values,
            "metadata/seed": np.asarray(sample_seed, dtype=np.uint64),
        }
        parameters = trial.params
        for name, value in parameters.items():
            array = np.asarray(value, dtype=np.float64)
            safe_name = _safe_name(name)
            arrays[f"parameters/{safe_name}"] = array
            arrays[f"target/{safe_name}"] = array.copy()
        return _GeneratedSample(arrays, tuple(parameters), type(system).__name__)

    def parallel_samples(
        self,
        executor: ThreadPoolExecutor,
        *,
        base_seed: int,
        n_samples: int,
        workers: int,
    ) -> Iterator[_GeneratedSample]:
        buffer_size = min(n_samples, workers * 2)
        pending: deque[Future[_GeneratedSample]] = deque()
        next_submit = 0
        while next_submit < buffer_size:
            pending.append(executor.submit(self.create_sample, base_seed, next_submit))
            next_submit += 1
        while pending:
            yield pending.popleft().result()
            if next_submit < n_samples:
                pending.append(
                    executor.submit(self.create_sample, base_seed, next_submit)
                )
                next_submit += 1


def _metadata(
    plan: _GenerationPlan,
    first: _GeneratedSample,
    *,
    n_samples: int,
    seed: int,
) -> dict[str, object]:
    safe_names = [_safe_name(name) for name in first.parameter_names]
    if any(not name for name in safe_names):
        raise ValueError("parameter names must contain a letter or number")
    if len(set(safe_names)) != len(safe_names):
        raise ValueError("parameter names collide after storage-name normalization")
    system_builder = _callable_name(plan.system_builder)
    load_builder = _callable_name(plan.load_builder)
    generation = {
        "system_builder": system_builder,
        "load_builder": load_builder,
        "sensors": [sensor.to_config() for sensor in plan.sensors],
        "time": plan.time.tolist(),
        "positions": plan.positions.tolist(),
    }
    return {
        "schema_version": StructuralDataset.schema_version,
        "dynaresp_version": _package_version(),
        "n_samples": n_samples,
        "seed": seed,
        "system_type": first.system_type,
        "system": {"builder": system_builder},
        "load": {"builder": load_builder},
        "sensors": generation["sensors"],
        "generation": generation,
        "parameter_keys": {
            name: f"parameters/{safe_name}"
            for name, safe_name in zip(first.parameter_names, safe_names, strict=True)
        },
        "target_keys": {safe_name: f"target/{safe_name}" for safe_name in safe_names},
    }


def _records(
    first: _GeneratedSample,
    remaining: Iterator[_GeneratedSample],
) -> Iterator[dict[str, np.ndarray]]:
    for sample in chain((first,), remaining):
        if sample.parameter_names != first.parameter_names:
            raise ValueError(
                "builders must record the same parameters for every sample"
            )
        yield sample.arrays


def generate_dataset(
    *,
    n_samples: int,
    system_builder: Callable[[Trial], StructuralSystem],
    load_builder: Callable[[Trial], Load],
    sensors: Sequence[Sensor],
    time: ArrayLike | None = None,
    positions: ArrayLike | None = None,
    output: str | Path | None = None,
    seed: int | None = None,
    workers: int = 1,
) -> StructuralDataset:
    """Generate a dataset from user-controlled system and load builders.

    Args:
        n_samples: Number of independent structural realizations.
        system_builder: Function receiving a seeded trial and returning a system.
        load_builder: Function receiving the same trial and returning a load.
        sensors: Fixed sensor layout applied to every realization.
        time: Optional override for the process-wide time axis.
        positions: Optional override for the process-wide position axis.
        output: Optional new Zarr path for incremental storage.
        seed: Root seed. A random root seed is created when omitted.
        workers: Number of builder/simulation threads.

    Returns:
        An in-memory or lazily Zarr-backed structural dataset.

    Raises:
        RuntimeError: If a builder or simulation fails for a sample.
        ValueError: If sample shapes or recorded parameter names are inconsistent.
    """
    if not callable(system_builder):
        raise TypeError("system_builder must be callable")
    if not callable(load_builder):
        raise TypeError("load_builder must be callable")
    sensor_items = tuple(sensors)
    if any(not isinstance(sensor, Sensor) for sensor in sensor_items):
        raise TypeError("sensors must contain Sensor objects")
    if (
        isinstance(n_samples, bool)
        or not isinstance(n_samples, Integral)
        or n_samples <= 0
    ):
        raise ValueError("n_samples must be a positive integer")
    if isinstance(workers, bool) or not isinstance(workers, Integral) or workers < 1:
        raise ValueError("workers must be a positive integer")
    sample_count = int(n_samples)
    worker_count = int(workers)
    base_seed = (
        int(np.random.SeedSequence().generate_state(1, dtype=np.uint64)[0])
        if seed is None
        else int(seed)
    )
    if base_seed < 0:
        raise ValueError("seed must be non-negative")

    plan = _GenerationPlan(
        system_builder,
        load_builder,
        sensor_items,
        resolve_time_axis(time),
        resolve_position_axis(positions),
    )

    if worker_count == 1:
        samples = (
            plan.create_sample(base_seed, index) for index in range(sample_count)
        )
        first = next(samples)
        return StructuralDataset.from_records(
            _records(first, samples),
            n_samples=sample_count,
            time=plan.time,
            positions=plan.positions,
            metadata=_metadata(
                plan,
                first,
                n_samples=sample_count,
                seed=base_seed,
            ),
            output=output,
        )

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        samples = plan.parallel_samples(
            executor,
            base_seed=base_seed,
            n_samples=sample_count,
            workers=worker_count,
        )
        first = next(samples)
        return StructuralDataset.from_records(
            _records(first, samples),
            n_samples=sample_count,
            time=plan.time,
            positions=plan.positions,
            metadata=_metadata(
                plan,
                first,
                n_samples=sample_count,
                seed=base_seed,
            ),
            output=output,
        )
