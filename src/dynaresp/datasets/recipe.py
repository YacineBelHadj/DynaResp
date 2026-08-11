"""Reproducible recipes for structural dataset generation."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from importlib.metadata import PackageNotFoundError, version
from numbers import Integral
from pathlib import Path

import numpy as np

from dynaresp.distributions import describe_variable
from dynaresp.loads import Load
from dynaresp.sensors import Sensor
from dynaresp.simulation import TimeGrid, simulate
from dynaresp.systems import StructuralSystem

from .core import StructuralDataset
from .realization import RealizationFactory


def _package_version() -> str:
    try:
        return version("dynaresp")
    except PackageNotFoundError:
        return "0+unknown"


def _safe_name(name: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in name)


def _target_name(name: str) -> str:
    return _safe_name(name).strip("_")


class DatasetRecipe:
    """A complete, serializable simulation and variability definition."""

    def __init__(
        self,
        *,
        system: StructuralSystem,
        load: Load,
        sensors: Sequence[Sensor],
        vary: Mapping[str, object] | None = None,
        duration: float,
        sampling_rate: float,
    ) -> None:
        realization_factory = RealizationFactory(system, load, vary)
        time_grid = TimeGrid(duration, sampling_rate)
        sensor_items = tuple(sensors)
        if any(not isinstance(sensor, Sensor) for sensor in sensor_items):
            raise TypeError("sensors must contain Sensor objects")
        self.system = realization_factory.system
        self.load = realization_factory.load
        self.sensors = sensor_items
        self.vary = realization_factory.variables
        self.duration = time_grid.duration
        self.sampling_rate = time_grid.sampling_rate
        self.time_grid = time_grid
        self.realization_factory = realization_factory

    @staticmethod
    def sample_seed(base_seed: int, index: int) -> int:
        """Derive a deterministic sample seed from a dataset seed and index."""
        state = np.random.SeedSequence([base_seed, index]).generate_state(
            1,
            dtype=np.uint64,
        )
        return int(state[0])

    def create_record(self, base_seed: int, index: int) -> dict[str, np.ndarray]:
        """Generate one storage-ready sample record."""
        sample_seed = self.sample_seed(base_seed, index)
        rng = np.random.default_rng(sample_seed)
        try:
            realization = self.realization_factory.create(rng)
            result = simulate(
                system=realization.system,
                load=realization.load,
                sensors=self.sensors,
                duration=self.duration,
                sampling_rate=self.sampling_rate,
                _rng=rng,
            )
        except Exception as error:
            raise RuntimeError(f"failed to generate dataset sample {index}") from error

        record: dict[str, np.ndarray] = {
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
            "modal/positions": result.mode_shape_positions,
            "load/force": result.force,
            "load/coordinates": result.load_coordinates,
            "load/values": result.load_values,
            "metadata/seed": np.asarray(sample_seed, dtype=np.uint64),
        }
        for name, value in realization.parameters.items():
            array = np.asarray(value, dtype=np.float64)
            record[f"parameters/{_safe_name(name)}"] = array
            record[f"target/{_target_name(name)}"] = array.copy()
        return record

    def to_config(self) -> dict[str, object]:
        """Return the reproducible, JSON-compatible recipe definition."""
        return {
            "system": self.system.to_config(),
            "load": self.load.to_config(),
            "sensors": [sensor.to_config() for sensor in self.sensors],
            "vary": {
                name: describe_variable(variable)
                for name, variable in self.vary.items()
            },
            "duration": self.duration,
            "sampling_rate": self.sampling_rate,
        }

    def generate(
        self,
        *,
        n_samples: int,
        output: str | Path | None = None,
        seed: int | None = None,
        workers: int = 1,
    ) -> StructuralDataset:
        """Generate samples deterministically, independent of worker count."""
        if (
            isinstance(n_samples, bool)
            or not isinstance(n_samples, Integral)
            or n_samples <= 0
        ):
            raise ValueError("n_samples must be a positive integer")
        if (
            isinstance(workers, bool)
            or not isinstance(workers, Integral)
            or workers < 1
        ):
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

        recipe_config = self.to_config()
        metadata: dict[str, object] = {
            "schema_version": StructuralDataset.schema_version,
            "dynaresp_version": _package_version(),
            "n_samples": sample_count,
            "seed": base_seed,
            "duration": self.duration,
            "sampling_rate": self.sampling_rate,
            "system_type": type(self.system).__name__,
            "system": recipe_config["system"],
            "load": recipe_config["load"],
            "sensors": recipe_config["sensors"],
            "recipe": recipe_config,
            "parameter_keys": {
                name: f"parameters/{_safe_name(name)}" for name in self.vary
            },
            "target_keys": {
                _target_name(name): f"target/{_target_name(name)}" for name in self.vary
            },
        }

        indices = range(sample_count)
        time = self.time_grid.values
        if worker_count == 1:
            records = (self.create_record(base_seed, index) for index in indices)
            return StructuralDataset.from_records(
                records,
                n_samples=sample_count,
                time=time,
                metadata=metadata,
                output=output,
            )

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            records = self.parallel_records(
                executor,
                base_seed=base_seed,
                n_samples=sample_count,
                workers=worker_count,
            )
            return StructuralDataset.from_records(
                records,
                n_samples=sample_count,
                time=time,
                metadata=metadata,
                output=output,
            )

    def parallel_records(
        self,
        executor: ThreadPoolExecutor,
        *,
        base_seed: int,
        n_samples: int,
        workers: int,
    ) -> Iterator[dict[str, np.ndarray]]:
        """Yield ordered records with only a small bounded future buffer."""
        buffer_size = min(n_samples, max(workers * 2, 1))
        pending: deque[Future[dict[str, np.ndarray]]] = deque()
        next_submit = 0
        while next_submit < buffer_size:
            pending.append(executor.submit(self.create_record, base_seed, next_submit))
            next_submit += 1
        while pending:
            yield pending.popleft().result()
            if next_submit < n_samples:
                pending.append(
                    executor.submit(self.create_record, base_seed, next_submit)
                )
                next_submit += 1
