from __future__ import annotations

import json
import pickle
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import numpy as np
import pytest
from numpy.typing import ArrayLike, DTypeLike

import dynaresp.datasets.generation as generation_module
from dynaresp import (
    Record,
    SimulationResult,
    SimulationSpec,
    StructuralDataset,
    generate_dataset,
    loads,
    sensors,
    systems,
)
from dynaresp.datasets import BeamDamage, parameter_grid
from dynaresp.datasets.core import _import_zarr

COMPLETE_RECORD = (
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
)


def random_case(rng: np.random.Generator) -> dict[str, ArrayLike]:
    return {
        "masses": rng.multivariate_normal(
            [1000.0, 900.0],
            [[400.0, 250.0], [250.0, 400.0]],
        ),
        "damping_ratio": float(rng.choice([0.01, 0.02])),
        "load_rms": float(np.exp(rng.uniform(np.log(5.0), np.log(20.0)))),
    }


def random_cases(n_samples: int, seed: int) -> list[dict[str, ArrayLike]]:
    rng = np.random.default_rng(seed)
    return [random_case(rng) for _ in range(n_samples)]


def build_system(case: Mapping[str, ArrayLike]) -> systems.ShearBuilding:
    return systems.ShearBuilding(
        masses=np.asarray(case["masses"], dtype=np.float64),
        stiffnesses=[1.0e6, 8.0e5],
        damping_ratio=float(case["damping_ratio"]),
    )


def build_load(case: Mapping[str, ArrayLike]) -> loads.WhiteNoise:
    return loads.WhiteNoise(position=0, rms=float(case["load_rms"]))


def make_dataset(
    *,
    n_samples: int,
    seed: int | None = None,
    workers: int = 1,
    output: Path | None = None,
    record: Sequence[Any] = COMPLETE_RECORD,
    storage_dtype: DTypeLike = np.float64,
    progress: bool = False,
) -> StructuralDataset:
    return generate_dataset(
        n_samples=n_samples,
        case_builder=random_case,
        system_builder=build_system,
        load_builder=build_load,
        sensors=[
            sensors.Accelerometer(
                position=0,
                noise=sensors.GaussianNoise(snr_db=30.0),
            )
        ],
        time=np.arange(20, dtype=np.float64) / 40.0,
        positions=np.asarray([0.0, 1.0]),
        record=record,
        storage_dtype=storage_dtype,
        output=output,
        seed=seed,
        workers=workers,
        progress=progress,
    )


def test_in_memory_dataset_exposes_complete_structural_sample() -> None:
    dataset = make_dataset(n_samples=4, seed=42)
    sample = dataset[2]

    assert len(dataset) == 4
    assert sample.signal.shape == (1, 20)
    assert sample.clean_signal.shape == (1, 20)
    assert sample.system["mass_matrix"].shape == (2, 2)  # type: ignore[union-attr]
    assert sample.modal["frequencies_hz"].shape == (2,)
    assert sample.load["force"].shape == (2, 20)  # type: ignore[union-attr]
    assert sample.target.keys() == {"masses", "damping_ratio", "load_rms"}
    assert sample.metadata["index"] == 2
    assert sample.metadata["seed"] != sample.metadata["index"]
    assert dataset.signal.shape == (4, 1, 20)
    np.testing.assert_array_equal(sample.positions, [0.0, 1.0])
    assert "Storage: memory" in dataset.summary()
    np.testing.assert_array_equal(dataset[-1].signal, dataset[3].signal)


@pytest.mark.parametrize(
    ("selector", "expected_paths"),
    [
        (Record.signal, {"signal"}),
        (Record.clean_signal, {"clean_signal"}),
        (Record.response.displacement, {"response/displacement"}),
        (Record.response.velocity, {"response/velocity"}),
        (Record.response.acceleration, {"response/acceleration"}),
        (Record.system_parameter.mass_matrix, {"system/mass_matrix"}),
        (Record.system_parameter.damping_matrix, {"system/damping_matrix"}),
        (Record.system_parameter.stiffness_matrix, {"system/stiffness_matrix"}),
        (Record.modal_parameter.frequencies_hz, {"modal/frequencies_hz"}),
        (Record.modal_parameter.mode_shapes, {"modal/mode_shapes"}),
        (Record.load.force, {"load/force"}),
        (Record.load.values, {"load/values"}),
        (Record.metadata.seed, {"metadata/seed"}),
        (
            Record.case_parameter,
            {
                "parameters/masses",
                "parameters/damping_ratio",
                "parameters/load_rms",
            },
        ),
        (Record.time, {"time"}),
        (Record.positions, {"positions"}),
        (Record.metadata.generation, set()),
    ],
)
def test_each_record_leaf_is_independently_selectable(
    selector: Any,
    expected_paths: set[str],
) -> None:
    dataset = make_dataset(n_samples=1, seed=3, record=[selector])

    assert len(dataset) == 1
    assert set(dataset._arrays) == expected_paths
    _ = dataset[0]
    assert ("generation" in dataset.metadata) == (
        selector == Record.metadata.generation
    )


def test_record_is_required_and_only_accepts_leaf_fields() -> None:
    with pytest.raises(TypeError, match="record"):
        generate_dataset(  # type: ignore[call-arg]
            n_samples=1,
            system_builder=lambda case: systems.ShearBuilding([1.0], [10.0]),
            load_builder=lambda case: loads.WhiteNoise(rms=1.0),
            sensors=[],
            time=np.arange(10, dtype=np.float64) / 10.0,
            positions=[0.0],
        )

    with pytest.raises(ValueError, match="at least one"):
        make_dataset(n_samples=1, record=[])

    non_leaf_records = (
        [Record.response],
        [Record.system_parameter],
        [Record.modal_parameter],
        [Record.load],
        [Record.metadata],
        ["signal"],
    )
    for record in non_leaf_records:
        with pytest.raises(TypeError, match="leaf fields"):
            make_dataset(n_samples=1, record=record)


def test_torch_target_uses_case_name_when_it_matches_a_physics_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = generate_dataset(
        cases=[{"force": 2}],
        system_builder=lambda case: systems.ShearBuilding([1.0], [10.0]),
        load_builder=lambda case: loads.WhiteNoise(rms=float(case["force"])),
        sensors=[],
        time=np.arange(10, dtype=np.float64) / 10.0,
        positions=[0.0],
        record=[Record.load.force, Record.case_parameter],
    )
    fake_torch = SimpleNamespace(
        float32=np.float32,
        as_tensor=lambda values, dtype: np.asarray(values, dtype=dtype),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    sample = dataset[0]
    assert np.asarray(dataset.sample_field(sample, "force")).shape == (1, 10)
    inputs, target = dataset.to_torch(inputs="force", targets="force")[0]  # type: ignore[index]
    assert inputs.shape == (1, 10)
    assert target.shape == ()
    assert target == 2.0


def test_partial_schema_validates_bookkeeping_and_shared_dimensions() -> None:
    def metadata(*record: str, arrays: Sequence[str]) -> dict[str, object]:
        return {
            "schema_version": 4,
            "n_samples": 2,
            "record": list(record),
            "storage_dtype": "float64",
            "parameter_keys": {},
            "target_keys": {},
            "array_keys": list(arrays),
        }

    time_mismatch = {
        "signal": np.zeros((2, 1, 10)),
        "response/displacement": np.zeros((2, 3, 11)),
    }
    with pytest.raises(ValueError, match="time coordinate"):
        StructuralDataset(
            time_mismatch,
            metadata(*time_mismatch, arrays=list(time_mismatch)),
        )

    position_mismatch = {
        "modal/mode_shapes": np.zeros((2, 2, 3)),
        "load/values": np.zeros((2, 4, 10)),
    }
    with pytest.raises(ValueError, match="positions"):
        StructuralDataset(
            position_mismatch,
            metadata(*position_mismatch, arrays=list(position_mismatch)),
        )

    with pytest.raises(ValueError, match="record metadata"):
        StructuralDataset(
            {},
            {
                "schema_version": 4,
                "n_samples": 1,
                "array_keys": [],
                "storage_dtype": "float64",
                "parameter_keys": {},
                "target_keys": {},
            },
        )

    with pytest.raises(ValueError, match="storage_dtype"):
        StructuralDataset(
            {"signal": np.zeros((1, 1, 10))},
            {
                "schema_version": 4,
                "n_samples": 1,
                "record": ["signal"],
                "array_keys": ["signal"],
                "storage_dtype": "float32",
                "parameter_keys": {},
                "target_keys": {},
            },
        )


def test_case_builder_generation_is_seed_and_worker_independent() -> None:
    serial = make_dataset(n_samples=6, seed=123, workers=1)
    parallel = make_dataset(n_samples=6, seed=123, workers=2)

    np.testing.assert_array_equal(serial.signal, parallel.signal)
    assert serial.metadata["variability"]["mode"] == "random"  # type: ignore[index]
    for index in range(6):
        assert serial[index].metadata["seed"] == parallel[index].metadata["seed"]
        np.testing.assert_array_equal(
            serial[index].target["masses"], parallel[index].target["masses"]
        )

    with pytest.raises(RuntimeError, match="sample 0"):
        generate_dataset(
            n_samples=1,
            case_builder=lambda rng: [],  # type: ignore[return-value]
            system_builder=build_system,
            load_builder=build_load,
            sensors=[],
            time=np.arange(10, dtype=np.float64) / 10.0,
            positions=[0.0, 1.0],
            record=COMPLETE_RECORD,
            seed=123,
        )


@pytest.mark.parametrize("workers", [1, 2])
def test_generation_reports_progress(
    monkeypatch: pytest.MonkeyPatch,
    workers: int,
) -> None:
    observed: dict[str, object] = {"completed": 0}

    class FakeTqdm:
        def __init__(
            self,
            samples: Iterator[object],
            *,
            total: int,
            desc: str,
            unit: str,
            disable: bool,
        ) -> None:
            self.samples = samples
            observed.update(total=total, desc=desc, unit=unit, disable=disable)

        def __iter__(self) -> Iterator[object]:
            for sample in self.samples:
                yield sample
                observed["completed"] = int(observed["completed"]) + 1

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_error: object) -> None:
            observed["closed"] = True

    monkeypatch.setattr(generation_module, "tqdm", FakeTqdm)

    dataset = make_dataset(n_samples=3, seed=123, workers=workers, progress=True)

    assert len(dataset) == 3
    assert observed == {
        "completed": 3,
        "total": 3,
        "desc": "Generating dataset",
        "unit": "sample",
        "disable": False,
        "closed": True,
    }


def test_zarr_generation_is_incremental_lazy_and_reopenable(tmp_path: Path) -> None:
    output = tmp_path / "structural.zarr"
    generated = make_dataset(
        n_samples=3,
        output=output,
        seed=7,
        workers=2,
    )
    reopened = StructuralDataset.open(output)

    assert len(generated) == len(reopened) == 3
    assert type(reopened.signal).__module__.startswith("zarr")
    assert "Zarr (lazy)" in reopened.summary()
    np.testing.assert_array_equal(generated[1].signal, reopened[1].signal)
    np.testing.assert_array_equal(
        generated[1].system["stiffness_matrix"],  # type: ignore[arg-type]
        reopened[1].system["stiffness_matrix"],  # type: ignore[arg-type]
    )


def test_compact_float32_zarr_round_trip_casts_only_floating_storage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_run_simulation = generation_module.run_simulation
    simulated: list[SimulationResult] = []

    def checked_run_simulation(
        spec: SimulationSpec,
        *,
        rng: np.random.Generator,
    ) -> SimulationResult:
        result = original_run_simulation(spec, rng=rng)
        simulated.append(result)
        return result

    monkeypatch.setattr(generation_module, "run_simulation", checked_run_simulation)
    output = tmp_path / "compact.zarr"
    first_case = {
        "masses": np.asarray([1000.0, 900.0], dtype=np.float64),
        "damping_ratio": np.float64(0.02),
        "load_rms": np.float64(10.0),
        "monitoring_index": np.int16(7),
        "load_identifiers": np.asarray([2, 3], dtype=np.int8),
    }
    generated = generate_dataset(
        cases=[
            first_case,
            {
                **first_case,
                "monitoring_index": np.int32(8),
                "load_identifiers": np.asarray([1000, 4], dtype=np.int16),
            },
        ],
        system_builder=build_system,
        load_builder=build_load,
        sensors=[sensors.Accelerometer(position=0)],
        time=np.arange(5_000, dtype=np.float64) / 200.0,
        positions=np.asarray([0.0, 1.0]),
        record=[
            Record.signal,
            Record.modal_parameter.frequencies_hz,
            Record.metadata.seed,
            Record.metadata.generation,
            Record.case_parameter,
            Record.time,
        ],
        storage_dtype=np.float32,
        output=output,
        seed=42,
    )
    reopened = StructuralDataset.open(output)

    assert len(simulated) == 2
    calculation_arrays = tuple(
        array
        for full_result in simulated
        for array in (
            full_result.time,
            full_result.positions,
            full_result.signal,
            full_result.clean_signal,
            full_result.displacement,
            full_result.velocity,
            full_result.acceleration,
            full_result.force,
            full_result.load_values,
            full_result.mass_matrix,
            full_result.damping_matrix,
            full_result.stiffness_matrix,
            full_result.frequencies,
            full_result.mode_shapes,
        )
    )
    assert all(array.dtype == np.dtype(np.float64) for array in calculation_arrays)

    expected_paths = {
        "signal",
        "modal/frequencies_hz",
        "metadata/seed",
        "parameters/masses",
        "parameters/damping_ratio",
        "parameters/load_rms",
        "parameters/monitoring_index",
        "parameters/load_identifiers",
        "time",
    }
    assert set(generated._arrays) == expected_paths
    assert set(reopened.metadata["array_keys"]) == expected_paths  # type: ignore[arg-type]
    assert reopened.metadata["schema_version"] == 4
    for path in (
        "signal",
        "modal/frequencies_hz",
        "parameters/masses",
        "parameters/damping_ratio",
        "parameters/load_rms",
        "time",
    ):
        assert np.dtype(reopened._arrays[path].dtype) == np.dtype(np.float32)
    assert np.dtype(reopened._arrays["parameters/monitoring_index"].dtype) == np.dtype(
        np.int64
    )
    assert np.dtype(reopened._arrays["parameters/load_identifiers"].dtype) == np.dtype(
        np.int64
    )
    assert np.dtype(reopened._arrays["metadata/seed"].dtype) == np.dtype(np.uint64)

    sample = reopened[0]
    assert sample.signal is not None
    assert sample.clean_signal is None
    assert sample.positions is None
    assert set(sample.modal) == {"frequencies_hz"}
    assert not {"mass_matrix", "damping_matrix", "stiffness_matrix"} & set(
        sample.system
    )
    assert not {"force", "values"} & set(sample.load)
    assert sample.metadata["generation"] == reopened.metadata["generation"]
    assert sample.metadata["seed"] == int(reopened._arrays["metadata/seed"][0])
    assert reopened.metadata["parameter_keys"] == reopened.metadata["target_keys"]
    assert isinstance(sample.target["monitoring_index"], (int, np.integer))
    assert np.asarray(sample.target["load_identifiers"]).dtype.kind in "iu"
    np.testing.assert_array_equal(
        reopened[1].target["load_identifiers"],
        [1000, 4],
    )
    parameters = sample.metadata["parameters"]
    assert isinstance(parameters, Mapping)
    assert sample.target.keys() == parameters.keys()
    for name in sample.target:
        np.testing.assert_array_equal(sample.target[name], parameters[name])
    with pytest.raises(KeyError, match="not recorded"):
        _ = reopened.positions
    with pytest.raises(KeyError, match="not recorded"):
        reopened.sample_field(sample, "mass_matrix")


def test_damage_targets_and_generation_are_saved_with_beam_samples() -> None:
    rng = np.random.default_rng(10)
    cases = [
        {
            "damaged_element": int(rng.integers(0, 6)),
            "stiffness_reduction": float(rng.uniform(0.05, 0.3)),
        }
        for _ in range(2)
    ]

    def build_beam(case: Mapping[str, ArrayLike]) -> systems.Beam:
        damaged_element = int(case["damaged_element"])
        reduction = float(case["stiffness_reduction"])
        return systems.Beam(
            length=5,
            material="steel",
            section=("rectangular", 0.1, 0.02),
            n_elements=6,
            n_modes=3,
            stiffness_reductions={damaged_element: reduction},
        )

    dataset = generate_dataset(
        cases=cases,
        system_builder=build_beam,
        load_builder=lambda case: loads.WhiteNoise(position=4.0, rms=20.0),
        sensors=[sensors.Accelerometer(position=2.0)],
        time=np.arange(10, dtype=np.float64) / 50.0,
        positions=np.linspace(0.0, 5.0, 101),
        record=COMPLETE_RECORD,
        seed=10,
    )
    sample = dataset[0]

    assert 0 <= sample.target["damaged_element"] <= 5
    assert 0.05 <= sample.target["stiffness_reduction"] <= 0.3
    assert sample.metadata["generation"] == dataset.metadata["generation"]
    assert sample.modal["mode_shapes"].shape == (3, 101)


def test_numpy_generated_correlated_cases_are_automatic_ground_truth() -> None:
    cases = random_cases(3, 4)
    dataset = generate_dataset(
        cases=cases,
        system_builder=build_system,
        load_builder=build_load,
        sensors=[],
        time=np.arange(10, dtype=np.float64) / 10.0,
        positions=[0.0, 1.0],
        record=COMPLETE_RECORD,
        seed=4,
    )

    for sample, case in zip(dataset, cases, strict=True):
        np.testing.assert_array_equal(sample.target["masses"], case["masses"])
        assert sample.target["damping_ratio"] == case["damping_ratio"]
        assert sample.target["load_rms"] == case["load_rms"]


def test_explicit_parameter_grid_controls_values_without_sampling() -> None:
    cases = parameter_grid(
        mass=[1.0, 2.0],
        stiffness=[10.0, 20.0],
        load_rms=[1.0, 2.0],
    )

    def controlled_system(case: Mapping[str, ArrayLike]) -> systems.ShearBuilding:
        return systems.ShearBuilding(
            [float(case["mass"])],
            [float(case["stiffness"])],
        )

    def controlled_load(case: Mapping[str, ArrayLike]) -> loads.WhiteNoise:
        return loads.WhiteNoise(rms=float(case["load_rms"]))

    dataset = generate_dataset(
        cases=cases,
        system_builder=controlled_system,
        load_builder=controlled_load,
        sensors=[sensors.Accelerometer(position=0)],
        time=np.arange(10, dtype=np.float64) / 10.0,
        positions=[0.0],
        record=COMPLETE_RECORD,
        seed=8,
        workers=2,
    )

    assert len(dataset) == len(cases) == 8
    assert dataset.metadata["variability"] == {
        "mode": "cases",
        "case_count": 8,
    }
    assert "parameter_groups" not in dataset.metadata
    assert dataset.metadata["target_keys"] == dataset.metadata["parameter_keys"]
    assert all(
        path.startswith("parameters/")
        for path in dataset.metadata["target_keys"].values()
    )
    assert not any(name.startswith("target/") for name in dataset._arrays)
    for sample, case in zip(dataset, cases, strict=True):
        assert sample.target["mass"] == case["mass"]
        assert sample.target["stiffness"] == case["stiffness"]
        assert sample.target["load_rms"] == case["load_rms"]


def test_builders_receive_the_same_plain_copied_dictionary() -> None:
    original = np.asarray([1.0, 2.0])
    received_cases: list[dict[str, int | float | np.ndarray]] = []

    def plain_system(
        case: dict[str, int | float | np.ndarray],
    ) -> systems.ShearBuilding:
        received_cases.append(case)
        assert not np.shares_memory(np.asarray(case["masses"]), original)
        case["mass.sum"] = float(np.sum(case["masses"]))
        return systems.ShearBuilding(
            np.asarray(case["masses"], dtype=np.float64),
            [10.0, 10.0],
        )

    def plain_load(case: dict[str, int | float | np.ndarray]) -> loads.WhiteNoise:
        received_cases.append(case)
        assert case["mass.sum"] == 3.0
        return loads.WhiteNoise(rms=1.0)

    dataset = generate_dataset(
        cases=[{"masses": original}],
        system_builder=plain_system,
        load_builder=plain_load,
        sensors=[],
        time=np.arange(10, dtype=np.float64) / 10.0,
        positions=[0.0, 1.0],
        record=COMPLETE_RECORD,
    )

    assert received_cases[0] is received_cases[1]
    np.testing.assert_array_equal(original, [1.0, 2.0])
    np.testing.assert_array_equal(dataset[0].target["masses"], [1.0, 2.0])
    assert dataset[0].target["mass.sum"] == 3.0


def test_n_samples_without_variability_repeats_empty_mappings() -> None:
    seen: list[Mapping[str, ArrayLike]] = []

    def constant_system(case: Mapping[str, ArrayLike]) -> systems.ShearBuilding:
        assert not case
        seen.append(case)
        return systems.ShearBuilding([1.0], [10.0])

    dataset = generate_dataset(
        n_samples=2,
        system_builder=constant_system,
        load_builder=lambda case: loads.WhiteNoise(rms=1.0),
        sensors=[],
        time=np.arange(10, dtype=np.float64) / 10.0,
        positions=[0.0],
        record=COMPLETE_RECORD,
        seed=2,
    )

    assert len(dataset) == len(seen) == 2
    assert dataset[0].target == {}
    assert dataset.metadata["variability"] == {"mode": "constant"}


def test_explicit_cases_validate_shape_and_count() -> None:
    arguments = {
        "system_builder": lambda case: systems.ShearBuilding([case["mass"]], [10.0]),
        "load_builder": lambda case: loads.WhiteNoise(rms=1.0),
        "sensors": [sensors.Accelerometer(position=0)],
        "time": np.arange(10, dtype=np.float64) / 10.0,
        "positions": [0.0],
        "record": COMPLETE_RECORD,
    }
    with pytest.raises(ValueError, match="required"):
        generate_dataset(**{**arguments, "cases": None})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one"):
        generate_dataset(**{**arguments, "cases": []})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="same names"):
        generate_dataset(  # type: ignore[arg-type]
            **{**arguments, "cases": [{"mass": 1.0}, {"other": 2.0}]}
        )
    with pytest.raises(ValueError, match="consistent value shapes"):
        generate_dataset(  # type: ignore[arg-type]
            **{
                **arguments,
                "cases": [{"mass": [1.0]}, {"mass": [1.0, 2.0]}],
            }
        )
    with pytest.raises(ValueError, match="match the number"):
        generate_dataset(  # type: ignore[arg-type]
            **{**arguments, "n_samples": 2, "cases": [{"mass": 1.0}]}
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        generate_dataset(  # type: ignore[arg-type]
            **{
                **arguments,
                "cases": [{"mass": 1.0}],
                "case_builder": random_case,
            }
        )
    with pytest.raises(ValueError, match="n_samples"):
        generate_dataset(  # type: ignore[arg-type]
            **{**arguments, "case_builder": random_case}
        )
    with_unused_parameter = generate_dataset(  # type: ignore[arg-type]
        **{
            **arguments,
            "cases": [{"mass": 1.0, "extra": 2.0}],
        }
    )
    assert with_unused_parameter[0].target["extra"] == 2.0

    with pytest.raises(ValueError, match="dimension"):
        parameter_grid()
    with pytest.raises(ValueError, match="must not be empty"):
        parameter_grid(mass=[])


@pytest.mark.parametrize(
    "operation",
    [
        lambda: make_dataset(n_samples=0),
        lambda: make_dataset(n_samples=1, workers=0),
    ],
)
def test_generation_validates_inputs(operation: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        operation()  # type: ignore[operator]


def test_generation_requires_boolean_progress() -> None:
    with pytest.raises(TypeError, match="progress"):
        make_dataset(n_samples=1, progress=1)  # type: ignore[arg-type]


def test_predefined_beam_damage_validates_split_version_and_generation(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="version"):
        BeamDamage(root=tmp_path, version="2.0")
    with pytest.raises(ValueError, match="split"):
        BeamDamage(root=tmp_path, split="validation")
    with pytest.raises(FileNotFoundError, match="generate=True"):
        BeamDamage(root=tmp_path)
    with pytest.raises(ValueError, match="n_samples"):
        BeamDamage(root=tmp_path / "zero", generate=True, n_samples=0)

    generated = BeamDamage(
        root=tmp_path,
        generate=True,
        n_samples=1,
        workers=1,
    )
    reopened = BeamDamage(root=tmp_path)
    assert len(generated) == len(reopened) == 1


def test_dataset_indices_and_optional_exports_report_clear_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = make_dataset(n_samples=1, seed=3)
    with pytest.raises(IndexError):
        _ = dataset[2]
    with pytest.raises(TypeError):
        _ = dataset[True]

    fake_torch = SimpleNamespace(
        float32=np.float32,
        as_tensor=lambda values, dtype: np.asarray(values, dtype=dtype),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    torch_dataset = dataset.to_torch(targets="damping_ratio")
    torch_dataset = pickle.loads(pickle.dumps(torch_dataset))
    x, y = torch_dataset[0]  # type: ignore[index]
    assert x.shape == (1, 20)
    assert y.shape == ()
    torch_with_extras = dataset.to_torch(
        targets="damping_ratio",
        extras=["frequencies", "mass_matrix"],
    )
    item = torch_with_extras[0]  # type: ignore[index]
    assert item.keys() == {"signal", "target", "frequencies", "mass_matrix"}
    with pytest.raises(KeyError, match="unknown dataset field"):
        dataset.sample_field(dataset[0], "absent")

    fake_pandas = SimpleNamespace(DataFrame=lambda columns: columns)
    fake_xarray = SimpleNamespace(
        Dataset=lambda *, data_vars, coords, attrs: {
            "data_vars": data_vars,
            "coords": coords,
            "attrs": attrs,
        }
    )
    monkeypatch.setitem(sys.modules, "pandas", fake_pandas)
    monkeypatch.setitem(sys.modules, "xarray", fake_xarray)
    frame = dataset.properties()
    assert {"damping_ratio", "load_rms", "f1_hz", "f2_hz"} <= frame.keys()
    labeled = dataset.to_xarray()
    assert {"signal", "clean_signal", "frequencies_hz", "damping_ratio"} <= (
        labeled["data_vars"].keys()
    )

    monkeypatch.delitem(sys.modules, "torch")
    monkeypatch.delitem(sys.modules, "pandas")
    monkeypatch.delitem(sys.modules, "xarray")

    real_import = __import__

    def missing_optional(name: str, *args: object, **kwargs: object) -> object:
        if name in {"torch", "pandas", "xarray"}:
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", missing_optional)
    with pytest.raises(ImportError, match="PyTorch"):
        dataset.to_torch(targets="damping_ratio")
    with pytest.raises(ImportError, match="pandas"):
        dataset.properties()
    with pytest.raises(ImportError, match="xarray"):
        dataset.to_xarray()


def test_dataset_validation_and_record_errors(tmp_path: Path) -> None:
    dataset = make_dataset(n_samples=2, seed=1)
    arrays = dict(dataset._arrays)

    missing = dict(arrays)
    del missing["signal"]
    with pytest.raises(ValueError, match="missing arrays"):
        StructuralDataset(missing, dataset.metadata)

    invalid_signal = dict(arrays)
    invalid_signal["signal"] = np.zeros((2, 20))
    with pytest.raises(ValueError, match="signal must have"):
        StructuralDataset(invalid_signal, dataset.metadata)

    invalid_clean = dict(arrays)
    invalid_clean["clean_signal"] = np.zeros((2, 2, 20))
    with pytest.raises(ValueError, match="clean_signal"):
        StructuralDataset(invalid_clean, dataset.metadata)

    invalid_time = dict(arrays)
    invalid_time["time"] = np.zeros(2)
    with pytest.raises(ValueError, match="time must match"):
        StructuralDataset(invalid_time, dataset.metadata)

    irregular_time = dict(arrays)
    irregular_time["time"] = dataset.time.copy()
    irregular_time["time"][2] += 0.001
    with pytest.raises(ValueError, match="equally spaced"):
        StructuralDataset(irregular_time, dataset.metadata)

    invalid_positions = dict(arrays)
    invalid_positions["positions"] = np.zeros((1, 2))
    with pytest.raises(ValueError, match="positions must be a vector"):
        StructuralDataset(invalid_positions, dataset.metadata)

    nonfinite_positions = dict(arrays)
    nonfinite_positions["positions"] = dataset.positions.copy()
    nonfinite_positions["positions"][1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        StructuralDataset(nonfinite_positions, dataset.metadata)

    invalid_samples = dict(arrays)
    invalid_samples["load/force"] = np.zeros((1, 2, 20))
    with pytest.raises(ValueError, match="one entry per sample"):
        StructuralDataset(invalid_samples, dataset.metadata)

    invalid_schema = {**dataset.metadata, "schema_version": 3}
    with pytest.raises(ValueError, match="schema_version"):
        StructuralDataset(arrays, invalid_schema)

    invalid_response = dict(arrays)
    invalid_response["response/velocity"] = np.zeros((2, 2, 19))
    with pytest.raises(ValueError, match="response/velocity"):
        StructuralDataset(invalid_response, dataset.metadata)

    invalid_matrix = dict(arrays)
    invalid_matrix["system/mass_matrix"] = np.zeros((2, 2, 3))
    with pytest.raises(ValueError, match="mass_matrix"):
        StructuralDataset(invalid_matrix, dataset.metadata)

    invalid_modes = dict(arrays)
    invalid_modes["modal/mode_shapes"] = np.zeros((2, 2, 1))
    with pytest.raises(ValueError, match="mode_shapes"):
        StructuralDataset(invalid_modes, dataset.metadata)

    invalid_load_values = dict(arrays)
    invalid_load_values["load/values"] = np.zeros((2, 1, 20))
    with pytest.raises(ValueError, match="load/values"):
        StructuralDataset(invalid_load_values, dataset.metadata)

    invalid_seeds = dict(arrays)
    invalid_seeds["metadata/seed"] = np.zeros((2, 1))
    with pytest.raises(ValueError, match="metadata/seed"):
        StructuralDataset(invalid_seeds, dataset.metadata)

    invalid_metadata = {**dataset.metadata, "parameter_keys": []}
    with pytest.raises(TypeError, match="parameter_keys"):
        StructuralDataset(arrays, invalid_metadata)[0]
    invalid_metadata = {**dataset.metadata, "target_keys": []}
    with pytest.raises(TypeError, match="target_keys"):
        StructuralDataset(arrays, invalid_metadata)[0]

    with pytest.raises(ValueError, match="at least one"):
        StructuralDataset.from_records(
            [],
            n_samples=1,
            time=dataset.time,
            positions=dataset.positions,
            metadata={},
        )
    first_record = {
        name: np.asarray(value[0])
        for name, value in arrays.items()
        if name not in {"time", "positions"}
    }
    with pytest.raises(ValueError, match="changed fields"):
        StructuralDataset.from_records(
            [first_record, {"signal": first_record["signal"]}],
            n_samples=2,
            time=dataset.time,
            positions=dataset.positions,
            metadata=dataset.metadata,
        )
    with pytest.raises(ValueError, match="record count"):
        StructuralDataset.from_records(
            [first_record],
            n_samples=2,
            time=dataset.time,
            positions=dataset.positions,
            metadata=dataset.metadata,
        )
    changed_dtype = dict(first_record)
    changed_dtype["signal"] = first_record["signal"].astype(np.float32)
    with pytest.raises(ValueError, match="signal changed dtype"):
        StructuralDataset.from_records(
            [first_record, changed_dtype],
            n_samples=2,
            time=dataset.time,
            positions=dataset.positions,
            metadata=dataset.metadata,
        )

    import zarr

    empty_group = zarr.open_group(str(tmp_path / "empty.zarr"), mode="w")
    del empty_group
    with pytest.raises(ValueError, match="not a dynaresp"):
        StructuralDataset.open(tmp_path / "empty.zarr")
    list_metadata = zarr.open_group(str(tmp_path / "list.zarr"), mode="w")
    list_metadata.attrs["metadata_json"] = "[]"
    with pytest.raises(TypeError, match="JSON object"):
        StructuralDataset.open(tmp_path / "list.zarr")
    bad_keys = zarr.open_group(str(tmp_path / "keys.zarr"), mode="w")
    bad_keys.attrs["metadata_json"] = '{"array_keys": {}}'
    with pytest.raises(TypeError, match="array_keys"):
        StructuralDataset.open(tmp_path / "keys.zarr")

    schema_output = tmp_path / "schema.zarr"
    make_dataset(n_samples=1, seed=3, output=schema_output)
    schema_group = zarr.open_group(str(schema_output), mode="a")
    stored = json.loads(schema_group.attrs["metadata_json"])
    stored["schema_version"] = 3
    schema_group.attrs["metadata_json"] = json.dumps(stored)
    with pytest.raises(ValueError, match="schema_version"):
        StructuralDataset.open(schema_output)


def test_missing_zarr_dependency_has_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = __import__

    def missing_zarr(name: str, *args: object, **kwargs: object) -> object:
        if name == "zarr":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", missing_zarr)
    with pytest.raises(ImportError, match="Zarr storage"):
        _import_zarr()


def test_zarr_write_is_transactional_and_preserves_existing_destination(
    tmp_path: Path,
) -> None:
    dataset = make_dataset(n_samples=2, seed=1)
    records = [
        {
            name: np.asarray(value[index])
            for name, value in dataset._arrays.items()
            if name not in {"time", "positions"}
        }
        for index in range(2)
    ]
    records[1]["signal"] = np.zeros((2, dataset.time.size))
    failed_output = tmp_path / "failed.zarr"
    with pytest.raises(ValueError, match="signal changed shape"):
        StructuralDataset.from_records(
            records,
            n_samples=2,
            time=dataset.time,
            positions=dataset.positions,
            metadata=dataset.metadata,
            output=failed_output,
        )
    assert not failed_output.exists()
    assert not list(tmp_path.glob(".failed.zarr.*.tmp"))

    existing_output = tmp_path / "existing.zarr"
    existing_output.write_text("keep me")
    with pytest.raises(FileExistsError):
        StructuralDataset.from_records(
            [records[0]],
            n_samples=1,
            time=dataset.time,
            positions=dataset.positions,
            metadata={**dataset.metadata, "n_samples": 1},
            output=existing_output,
        )
    assert existing_output.read_text() == "keep me"


def test_zarr_supports_an_empty_sensor_axis(tmp_path: Path) -> None:
    dataset = generate_dataset(
        n_samples=1,
        system_builder=lambda case: systems.ShearBuilding([1.0], [10.0]),
        load_builder=lambda case: loads.WhiteNoise(rms=1.0),
        sensors=[],
        time=np.arange(10, dtype=np.float64) / 10.0,
        positions=[0.0],
        record=COMPLETE_RECORD,
        output=tmp_path / "no-sensors.zarr",
        seed=1,
    )

    assert dataset.signal.shape == (1, 0, 10)
    assert all(size > 0 for size in dataset.signal.chunks)


def test_callable_generation_validation_and_failures() -> None:
    sensor_list = [sensors.Accelerometer(position=0)]
    valid = {
        "n_samples": 1,
        "system_builder": lambda case: systems.ShearBuilding([1.0], [10.0]),
        "load_builder": lambda case: loads.WhiteNoise(rms=1),
        "sensors": sensor_list,
        "time": np.arange(10, dtype=np.float64) / 10.0,
        "positions": np.asarray([0.0]),
        "record": COMPLETE_RECORD,
    }

    invalid_arguments = [
        {**valid, "system_builder": object()},
        {**valid, "load_builder": object()},
        {**valid, "sensors": [object()]},
        {**valid, "time": [0.0]},
        {**valid, "positions": []},
        {**valid, "n_samples": True},
        {**valid, "workers": True},
        {**valid, "seed": -1},
        {**valid, "seed": True},
        {**valid, "seed": 1.5},
        {**valid, "seed": "1"},
        {**valid, "storage_dtype": np.int32},
    ]
    for arguments in invalid_arguments:
        with pytest.raises((TypeError, ValueError)):
            generate_dataset(**arguments)  # type: ignore[arg-type]

    unseeded = generate_dataset(**valid)  # type: ignore[arg-type]
    assert unseeded.metadata["seed"] >= 0  # type: ignore[operator]

    with pytest.raises(RuntimeError, match="sample 0"):
        generate_dataset(  # type: ignore[arg-type]
            **{**valid, "system_builder": lambda case: object()}
        )
    with pytest.raises(RuntimeError, match="sample 0"):
        generate_dataset(  # type: ignore[arg-type]
            **{**valid, "load_builder": lambda case: object()}
        )

    def colliding_names(case: Mapping[str, ArrayLike]) -> systems.ShearBuilding:
        _ = case["a.b"], case["a_b"]
        return systems.ShearBuilding([1.0], [10.0])

    with pytest.raises(ValueError, match="collide"):
        generate_dataset(  # type: ignore[arg-type]
            **{
                **valid,
                "cases": [{"a.b": 1.0, "a_b": 2.0}],
                "system_builder": colliding_names,
            }
        )

    def invalid_name(case: Mapping[str, ArrayLike]) -> systems.ShearBuilding:
        _ = case["..."]
        return systems.ShearBuilding([1.0], [10.0])

    with pytest.raises(ValueError, match="letter or number"):
        generate_dataset(  # type: ignore[arg-type]
            **{
                **valid,
                "cases": [{"...": 1.0}],
                "system_builder": invalid_name,
            }
        )
