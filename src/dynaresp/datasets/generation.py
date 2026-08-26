"""Callable-driven structural dataset generation."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from itertools import chain, product
from numbers import Integral
from pathlib import Path
from typing import Any, ClassVar, cast

import numpy as np
from numpy.typing import ArrayLike, DTypeLike
from tqdm.auto import tqdm  # type: ignore[import-untyped]

from dynaresp.axes import validate_positions, validate_time
from dynaresp.loads import Load
from dynaresp.sensors import Sensor
from dynaresp.simulation import SimulationResult, SimulationSpec, run_simulation
from dynaresp.systems import StructuralSystem
from dynaresp.types import CaseValue, FloatArray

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


_Case = dict[str, CaseValue]
_SampleContext = dict[str, object]


@dataclass(frozen=True, slots=True)
class Record:
    """One typed dataset field, organized through related selector families.

    Use the predefined class attributes; unrecognized paths are rejected by
    :func:`generate_dataset`.
    """

    path: str
    signal: ClassVar[Record]
    clean_signal: ClassVar[Record]
    response: ClassVar[_ResponseFields]
    system_parameter: ClassVar[_SystemParameterFields]
    modal_parameter: ClassVar[_ModalParameterFields]
    load: ClassVar[_LoadFields]
    metadata: ClassVar[_MetadataFields]
    case_parameter: ClassVar[Record]
    time: ClassVar[Record]
    positions: ClassVar[Record]


@dataclass(frozen=True, slots=True)
class _ResponseFields:
    displacement: Record = Record("response/displacement")
    velocity: Record = Record("response/velocity")
    acceleration: Record = Record("response/acceleration")


@dataclass(frozen=True, slots=True)
class _SystemParameterFields:
    mass_matrix: Record = Record("system/mass_matrix")
    damping_matrix: Record = Record("system/damping_matrix")
    stiffness_matrix: Record = Record("system/stiffness_matrix")


@dataclass(frozen=True, slots=True)
class _ModalParameterFields:
    frequencies_hz: Record = Record("modal/frequencies_hz")
    mode_shapes: Record = Record("modal/mode_shapes")


@dataclass(frozen=True, slots=True)
class _LoadFields:
    force: Record = Record("load/force")
    values: Record = Record("load/values")


@dataclass(frozen=True, slots=True)
class _MetadataFields:
    seed: Record = Record("metadata/seed")
    generation: Record = Record("metadata")


Record.signal = Record("signal")
Record.clean_signal = Record("clean_signal")
Record.response = _ResponseFields()
Record.system_parameter = _SystemParameterFields()
Record.modal_parameter = _ModalParameterFields()
Record.load = _LoadFields()
Record.metadata = _MetadataFields()
Record.case_parameter = Record("parameters")
Record.time = Record("time")
Record.positions = Record("positions")


_RECORD_FIELDS = frozenset(
    {
        Record.signal,
        Record.clean_signal,
        Record.response.displacement,
        Record.response.velocity,
        Record.response.acceleration,
        Record.system_parameter.mass_matrix,
        Record.system_parameter.damping_matrix,
        Record.system_parameter.stiffness_matrix,
        Record.modal_parameter.frequencies_hz,
        Record.modal_parameter.mode_shapes,
        Record.load.force,
        Record.load.values,
        Record.metadata.seed,
        Record.metadata.generation,
        Record.case_parameter,
        Record.time,
        Record.positions,
    }
)


def _record_paths(record: Sequence[Record]) -> tuple[str, ...]:
    if isinstance(record, (Record, str, bytes)):
        raise TypeError("record must be a sequence of Record fields")
    fields = tuple(record)
    if not fields:
        raise ValueError("record must select at least one Record field")
    for field in fields:
        if not isinstance(field, Record) or field not in _RECORD_FIELDS:
            raise TypeError("record must contain only leaf fields from Record")
    paths = tuple(field.path for field in fields)
    if len(set(paths)) != len(paths):
        raise ValueError("record fields must not be duplicated")
    return paths


def _floating_dtype(value: DTypeLike) -> np.dtype[Any]:
    try:
        dtype = np.dtype(value)
    except (TypeError, ValueError) as error:
        raise TypeError("storage_dtype must be a NumPy floating dtype") from error
    if dtype.kind != "f":
        raise TypeError("storage_dtype must be a NumPy floating dtype")
    return np.dtype(dtype.name)


def _storage_array(value: ArrayLike, dtype: np.dtype[Any]) -> np.ndarray:
    """Cast floating storage values while preserving integer identifiers."""
    array = np.asarray(value)
    return np.asarray(array, dtype=dtype) if array.dtype.kind == "f" else array


def _parameter_storage_array(
    value: ArrayLike,
    dtype: np.dtype[Any],
) -> np.ndarray:
    """Use one safe integer representation across streamed case records."""
    array = np.asarray(value)
    if array.dtype.kind in "iu":
        if array.dtype.kind == "u" and np.any(array > np.iinfo(np.int64).max):
            raise ValueError("integer case parameters must fit in int64 storage")
        return np.asarray(array, dtype=np.int64)
    return _storage_array(array, dtype)


def _callable_name(function: Callable[..., object]) -> str:
    module = getattr(function, "__module__", type(function).__module__)
    name = getattr(function, "__qualname__", type(function).__qualname__)
    return f"{module}.{name}"


def _fixed_parameters(
    values: Mapping[str, ArrayLike],
) -> _Case:
    fixed: _Case = {}
    for name, value in values.items():
        if not isinstance(name, str) or not name:
            raise ValueError("parameter names must be non-empty strings")
        raw = np.asarray(value)
        if raw.dtype.kind not in "iuf" or raw.size == 0:
            raise TypeError("fixed parameters must be non-empty numeric values")
        numeric = np.asarray(value, dtype=np.float64)
        if not np.all(np.isfinite(numeric)):
            raise ValueError("fixed parameters must contain finite values")
        if raw.ndim == 0:
            fixed[name] = raw.item()
        elif raw.dtype.kind in "iu":
            fixed[name] = cast(CaseValue, raw.copy())
        else:
            fixed[name] = numeric.copy()
    return fixed


def parameter_grid(**dimensions: Sequence[ArrayLike]) -> list[dict[str, ArrayLike]]:
    """Build exact cases from the Cartesian product of named dimensions.

    This function performs no random sampling. Keyword order is retained in
    every case and the rightmost dimension varies fastest. Pass the result to
    :func:`generate_dataset` to run one realization per combination.

    Example:
        ``parameter_grid(temperature=[0, 20], force=[100, 200])`` returns four
        cases in the order ``(0, 100)``, ``(0, 200)``, ``(20, 100)``, and
        ``(20, 200)``.
    """
    if not dimensions:
        raise ValueError("parameter_grid requires at least one dimension")
    names = tuple(dimensions)
    values = tuple(tuple(dimension) for dimension in dimensions.values())
    if any(not dimension for dimension in values):
        raise ValueError("parameter_grid dimensions must not be empty")
    cases = [
        dict(zip(names, combination, strict=True)) for combination in product(*values)
    ]
    for case in cases:
        _fixed_parameters(case)
    return cases


def _cases(
    cases: Iterable[Mapping[str, ArrayLike]] | None,
) -> tuple[_Case, ...] | None:
    """Normalize exact cases while preserving order and a stable value schema."""
    if cases is None:
        return None
    if isinstance(cases, Mapping):
        raise TypeError("cases must be an iterable of parameter mappings")
    raw_items = tuple(cases)
    if any(not isinstance(case, Mapping) for case in raw_items):
        raise TypeError("each parameter case must be a mapping")
    items = tuple(_fixed_parameters(case) for case in raw_items)
    if not items:
        raise ValueError("cases must contain at least one parameter case")
    names = set(items[0])
    shapes = {name: np.asarray(value).shape for name, value in items[0].items()}
    for case in items[1:]:
        if set(case) != names:
            raise ValueError("parameter cases must contain the same names")
        if any(np.asarray(case[name]).shape != shapes[name] for name in names):
            raise ValueError("parameter cases must contain consistent value shapes")
    return items


@dataclass(frozen=True, slots=True)
class _GenerationPlan:
    """Immutable inputs and deterministic scheduling for a dataset run."""

    system_builder: Callable[[_Case], StructuralSystem]
    load_builder: Callable[[_Case], Load]
    case_builder: Callable[[np.random.Generator], Mapping[str, ArrayLike]] | None
    sensors: tuple[Sensor, ...]
    time: FloatArray
    positions: FloatArray
    cases: tuple[_Case, ...] | None
    record: tuple[str, ...]
    storage_dtype: np.dtype[Any]

    @staticmethod
    def sample_seed(base_seed: int, index: int) -> int:
        """Derive a sample seed from root seed and index, independent of workers."""
        state = np.random.SeedSequence([base_seed, index]).generate_state(
            1,
            dtype=np.uint64,
        )
        return int(state[0])

    def create_sample(self, base_seed: int, index: int) -> _SampleContext:
        """Build one sample by augmenting a plain context dictionary."""
        sample_seed = self.sample_seed(base_seed, index)
        rng = np.random.default_rng(sample_seed)
        context: _SampleContext = {"seed": sample_seed}
        try:
            raw_case: Mapping[str, ArrayLike]
            if self.cases is not None:
                raw_case = self.cases[index]
            elif self.case_builder is not None:
                raw_case = self.case_builder(rng)
                if not isinstance(raw_case, Mapping):
                    raise TypeError("case_builder must return a parameter mapping")
            else:
                raw_case = {}
            parameters = _fixed_parameters(raw_case)
            context["parameters"] = parameters

            system = self.system_builder(parameters)
            if not isinstance(system, StructuralSystem):
                raise TypeError("system_builder must return a StructuralSystem")
            context["system"] = system

            load = self.load_builder(parameters)
            if not isinstance(load, Load):
                raise TypeError("load_builder must return a Load")
            context["load"] = load

            # Builders receive an ordinary dictionary. Revalidate it at the
            # user-code boundary in case one deliberately augmented the case.
            parameters = _fixed_parameters(parameters)
            context["parameters"] = parameters

            result = run_simulation(
                SimulationSpec(
                    system=system,
                    load=load,
                    sensors=self.sensors,
                    time=self.time,
                    positions=self.positions,
                ),
                rng=rng,
            )
            context["result"] = result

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
                **{
                    f"parameters/{_safe_name(name)}": np.asarray(value)
                    for name, value in parameters.items()
                },
            }
            context["arrays"] = {
                name: (
                    _parameter_storage_array(value, self.storage_dtype)
                    if name.startswith("parameters/")
                    else _storage_array(value, self.storage_dtype)
                )
                for name, value in arrays.items()
                if name in self.record
                or ("parameters" in self.record and name.startswith("parameters/"))
            }
        except Exception as error:
            raise RuntimeError(f"failed to generate dataset sample {index}") from error
        return context

    def parallel_samples(
        self,
        executor: ThreadPoolExecutor,
        *,
        base_seed: int,
        n_samples: int,
        workers: int,
    ) -> Iterator[_SampleContext]:
        """Run a bounded number of futures while yielding sample-index order."""
        buffer_size = min(n_samples, workers * 2)
        pending: deque[Future[_SampleContext]] = deque()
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
    first: _SampleContext,
    *,
    n_samples: int,
    seed: int,
    controlled: bool,
) -> dict[str, object]:
    """Describe generation inputs and logical parameter/target array mappings."""
    parameters = cast(_Case, first["parameters"])
    system = cast(StructuralSystem, first["system"])
    result = cast(SimulationResult, first["result"])
    parameter_names = tuple(parameters)
    safe_names = [_safe_name(name) for name in parameter_names]
    if any(not name for name in safe_names):
        raise ValueError("parameter names must contain a letter or number")
    if len(set(safe_names)) != len(safe_names):
        raise ValueError("parameter names collide after storage-name normalization")
    system_builder = _callable_name(plan.system_builder)
    load_builder = _callable_name(plan.load_builder)
    generation = {
        "system_builder": system_builder,
        "load_builder": load_builder,
        **(
            {"case_builder": _callable_name(plan.case_builder)}
            if plan.case_builder is not None
            else {}
        ),
        "sensors": [sensor.to_config() for sensor in plan.sensors],
    }
    parameter_keys = (
        {
            name: f"parameters/{safe_name}"
            for name, safe_name in zip(parameter_names, safe_names, strict=True)
        }
        if "parameters" in plan.record
        else {}
    )
    structural_metadata: dict[str, object] = {
        "schema_version": StructuralDataset.schema_version,
        "n_samples": n_samples,
        "record": list(plan.record),
        "storage_dtype": plan.storage_dtype.name,
        "parameter_keys": parameter_keys,
        "target_keys": parameter_keys.copy(),
    }
    if "metadata" not in plan.record:
        return structural_metadata
    return {
        **structural_metadata,
        "dynaresp_version": _package_version(),
        "seed": seed,
        "system_type": type(system).__name__,
        "system": {
            "builder": system_builder,
            "definition": result.system_properties,
        },
        "load": {
            "builder": load_builder,
            "definition": result.load_properties,
        },
        "sensors": generation["sensors"],
        "generation": generation,
        "variability": {
            "mode": (
                "cases"
                if controlled
                else "random"
                if plan.case_builder is not None
                else "constant"
            ),
            **({"case_count": n_samples} if controlled else {}),
        },
    }


def _records(
    first: _SampleContext,
    remaining: Iterator[_SampleContext],
) -> Iterator[dict[str, np.ndarray]]:
    """Require stable parameter fields across all realizations."""
    first_parameters = cast(_Case, first["parameters"])
    for sample in chain((first,), remaining):
        parameters = cast(_Case, sample["parameters"])
        if set(parameters) != set(first_parameters):
            raise ValueError(
                "cases must contain the same parameter names for every sample"
            )
        yield cast(dict[str, np.ndarray], sample["arrays"])


def _dataset_from_samples(
    plan: _GenerationPlan,
    samples: Iterator[_SampleContext],
    *,
    n_samples: int,
    seed: int,
    controlled: bool,
    output: str | Path | None,
    progress: bool,
) -> StructuralDataset:
    """Consume the shared sample pipeline into one dataset sink."""
    with tqdm(
        samples,
        total=n_samples,
        desc="Generating dataset",
        unit="sample",
        disable=not progress,
    ) as progress_bar:
        tracked_samples = iter(progress_bar)
        first = next(tracked_samples)
        return StructuralDataset.from_records(
            _records(first, tracked_samples),
            n_samples=n_samples,
            time=(
                _storage_array(plan.time, plan.storage_dtype)
                if "time" in plan.record
                else None
            ),
            positions=(
                _storage_array(plan.positions, plan.storage_dtype)
                if "positions" in plan.record
                else None
            ),
            metadata=_metadata(
                plan,
                first,
                n_samples=n_samples,
                seed=seed,
                controlled=controlled,
            ),
            output=output,
        )


def generate_dataset(
    *,
    n_samples: int | None = None,
    system_builder: Callable[[dict[str, CaseValue]], StructuralSystem],
    load_builder: Callable[[dict[str, CaseValue]], Load],
    sensors: Sequence[Sensor],
    cases: Iterable[Mapping[str, ArrayLike]] | None = None,
    case_builder: Callable[[np.random.Generator], Mapping[str, ArrayLike]]
    | None = None,
    time: ArrayLike,
    positions: ArrayLike,
    record: Sequence[Record],
    storage_dtype: DTypeLike = np.float64,
    output: str | Path | None = None,
    seed: int | None = None,
    workers: int = 1,
    progress: bool = False,
) -> StructuralDataset:
    """Generate structural realizations from user-controlled builder strategies.

    The system and load builders receive the same plain, mutable parameter
    dictionary, in that order. Either builder may augment it with numeric
    derived values; later builders see those additions, and the final dictionary
    is stored once as ground truth and exposed through both the parameter and
    target views.

    Supply ``cases`` for exact, fully controlled realizations. For streamed
    random or correlated variability, supply ``case_builder`` and ``n_samples``;
    it receives the per-sample NumPy generator and returns an ordinary numeric
    mapping. The two inputs are mutually exclusive. With neither, ``n_samples``
    repeats constant builders with an empty mapping.

    Sample seeds are derived only from ``seed`` and sample index. Consequently,
    case generation, stochastic loads, and sensor effects produce the same
    ordered dataset regardless of ``workers``. If ``output`` is provided,
    records stream to a temporary sibling Zarr store that is validated and
    renamed into place only after successful completion.

    Args:
        n_samples: Number of realizations. Required without ``cases`` and inferred
            from them when omitted.
        system_builder: Function receiving the sample case and returning a system.
        load_builder: Function receiving the same case and returning a load.
        sensors: Fixed sensor layout applied to every realization.
        cases: Ordered exact parameter mappings, one per realization. All mappings
            must contain the same names and value shapes.
        case_builder: Optional function that creates one numeric case from the
            sample generator. It cannot be combined with ``cases``.
        time: Explicit simulation time axis.
        positions: Explicit spatial axis.
        record: Leaf fields from :class:`Record` to retain after each simulation.
        storage_dtype: Floating dtype used for selected arrays. Integer case
            values use int64 storage, while sample seeds remain uint64.
        output: New Zarr path for transactional, incremental storage. Existing
            destinations are not overwritten.
        seed: Root seed for the case builder, load generation, and sensor effects.
            A random root seed is created when omitted.
        workers: Number of builder and simulation threads. This changes throughput,
            not sample values or ordering.
        progress: Display an opt-in ``tqdm`` progress bar as samples are stored.

    Returns:
        An in-memory or lazily Zarr-backed structural dataset.

    Raises:
        RuntimeError: If a builder or simulation fails for a sample.
        ValueError: If cases, sample shapes, or parameter names are inconsistent.
        FileExistsError: If ``output`` already exists.
    """
    if not callable(system_builder):
        raise TypeError("system_builder must be callable")
    if not callable(load_builder):
        raise TypeError("load_builder must be callable")
    if case_builder is not None and not callable(case_builder):
        raise TypeError("case_builder must be callable")
    if cases is not None and case_builder is not None:
        raise ValueError("cases and case_builder are mutually exclusive")
    selected_paths = _record_paths(record)
    selected_dtype = _floating_dtype(storage_dtype)
    sensor_items = tuple(sensors)
    if any(not isinstance(sensor, Sensor) for sensor in sensor_items):
        raise TypeError("sensors must contain Sensor objects")
    fixed_cases = _cases(cases)
    if n_samples is None:
        if fixed_cases is None:
            raise ValueError("n_samples is required when cases is omitted")
        sample_count = len(fixed_cases)
    else:
        if (
            isinstance(n_samples, bool)
            or not isinstance(n_samples, Integral)
            or n_samples <= 0
        ):
            raise ValueError("n_samples must be a positive integer")
        sample_count = int(n_samples)
        if fixed_cases is not None and sample_count != len(fixed_cases):
            raise ValueError("n_samples must match the number of cases")
    if isinstance(workers, bool) or not isinstance(workers, Integral) or workers < 1:
        raise ValueError("workers must be a positive integer")
    worker_count = int(workers)
    if not isinstance(progress, bool):
        raise TypeError("progress must be a boolean")
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0
    ):
        raise ValueError("seed must be a non-negative integer")
    base_seed = (
        int(np.random.SeedSequence().generate_state(1, dtype=np.uint64)[0])
        if seed is None
        else int(seed)
    )

    plan = _GenerationPlan(
        system_builder,
        load_builder,
        case_builder,
        sensor_items,
        validate_time(time),
        validate_positions(positions),
        fixed_cases,
        selected_paths,
        selected_dtype,
    )

    if worker_count == 1:
        samples = (
            plan.create_sample(base_seed, index) for index in range(sample_count)
        )
        return _dataset_from_samples(
            plan,
            samples,
            n_samples=sample_count,
            seed=base_seed,
            controlled=fixed_cases is not None,
            output=output,
            progress=progress,
        )

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        samples = plan.parallel_samples(
            executor,
            base_seed=base_seed,
            n_samples=sample_count,
            workers=worker_count,
        )
        return _dataset_from_samples(
            plan,
            samples,
            n_samples=sample_count,
            seed=base_seed,
            controlled=fixed_cases is not None,
            output=output,
            progress=progress,
        )
