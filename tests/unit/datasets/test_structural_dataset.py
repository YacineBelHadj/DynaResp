from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dynaresp import StructuralDataset, Trial, generate_dataset, loads, sensors, systems
from dynaresp.datasets import BeamDamage
from dynaresp.datasets.core import _import_zarr


def build_system(trial: Trial) -> systems.ShearBuilding:
    masses = trial.record("masses", trial.rng.uniform(800.0, 1200.0, size=2))
    damping_ratio = trial.suggest_categorical("damping_ratio", [0.01, 0.02])
    return systems.ShearBuilding(
        masses=np.asarray(masses),
        stiffnesses=[1.0e6, 8.0e5],
        damping_ratio=damping_ratio,
    )


def build_load(trial: Trial) -> loads.WhiteNoise:
    rms = trial.suggest_float("load_rms", 5.0, 20.0, log=True)
    return loads.WhiteNoise(position=0, rms=rms)


def make_dataset(
    *,
    n_samples: int,
    seed: int | None = None,
    workers: int = 1,
    output: Path | None = None,
) -> StructuralDataset:
    return generate_dataset(
        n_samples=n_samples,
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
        output=output,
        seed=seed,
        workers=workers,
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


def test_generation_is_independent_of_worker_count() -> None:
    serial = make_dataset(n_samples=6, seed=123, workers=1)
    parallel = make_dataset(n_samples=6, seed=123, workers=2)

    np.testing.assert_array_equal(serial.signal, parallel.signal)
    for index in range(6):
        assert serial[index].metadata["seed"] == parallel[index].metadata["seed"]
        np.testing.assert_array_equal(
            serial[index].target["masses"], parallel[index].target["masses"]
        )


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


def test_damage_targets_and_generation_are_saved_with_beam_samples() -> None:
    def build_beam(trial: Trial) -> systems.Beam:
        damaged_element = trial.suggest_int("damaged_element", 0, 5)
        reduction = trial.suggest_float("stiffness_reduction", 0.05, 0.3)
        return systems.Beam(
            length=5,
            material="steel",
            section=("rectangular", 0.1, 0.02),
            n_elements=6,
            n_modes=3,
            stiffness_reductions={damaged_element: reduction},
        )

    dataset = generate_dataset(
        n_samples=2,
        system_builder=build_beam,
        load_builder=lambda trial: loads.WhiteNoise(position=4.0, rms=20.0),
        sensors=[sensors.Accelerometer(position=2.0)],
        time=np.arange(10, dtype=np.float64) / 50.0,
        positions=np.linspace(0.0, 5.0, 101),
        seed=10,
    )
    sample = dataset[0]

    assert 0 <= sample.target["damaged_element"] <= 5
    assert 0.05 <= sample.target["stiffness_reduction"] <= 0.3
    assert sample.metadata["generation"] == dataset.metadata["generation"]
    assert sample.modal["mode_shapes"].shape == (3, 101)


def test_trial_supports_optuna_style_and_custom_correlated_values() -> None:
    trial = Trial(np.random.default_rng(4))
    assert 0.0 <= trial.suggest_float("uniform", 0.0, 1.0) < 1.0
    assert 1.0 <= trial.suggest_float("log", 1.0, 10.0, log=True) < 10.0
    assert 2 <= trial.suggest_int("integer", 2, 4) <= 4
    assert trial.suggest_categorical("choice", [0.01, 0.02]) in {0.01, 0.02}
    correlated = trial.rng.multivariate_normal([0.0, 0.0], np.eye(2))
    trial.record("correlated", correlated)
    np.testing.assert_array_equal(trial.params["correlated"], correlated)


@pytest.mark.parametrize(
    "operation",
    [
        lambda: Trial(np.random.default_rng()).suggest_float("x", 1, 1),
        lambda: Trial(np.random.default_rng()).suggest_float("x", 0, 1, log=True),
        lambda: Trial(np.random.default_rng()).suggest_int("x", 2, 1),
        lambda: Trial(np.random.default_rng()).suggest_categorical("x", []),
        lambda: make_dataset(n_samples=0),
        lambda: make_dataset(n_samples=1, workers=0),
    ],
)
def test_trial_and_generation_validate_inputs(operation: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        operation()  # type: ignore[operator]


def test_predefined_beam_damage_validates_split_version_and_generation(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="version"):
        BeamDamage(root=tmp_path, version="2.0")
    with pytest.raises(ValueError, match="split"):
        BeamDamage(root=tmp_path, split="validation")
    with pytest.raises(FileNotFoundError, match="generate=True"):
        BeamDamage(root=tmp_path)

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
        dataset._sample_field(dataset[0], "absent")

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


def test_trial_validates_and_protects_recorded_parameters() -> None:
    with pytest.raises(TypeError, match="Generator"):
        Trial(object())  # type: ignore[arg-type]

    trial = Trial(np.random.default_rng(1))
    with pytest.raises(ValueError, match="non-empty"):
        trial.record("", 1.0)
    with pytest.raises(ValueError, match="finite"):
        trial.record("bad", np.nan)
    trial.record("value", [1.0, 2.0])
    with pytest.raises(ValueError, match="already"):
        trial.record("value", 3.0)

    copied = trial.params
    assert isinstance(copied["value"], np.ndarray)
    copied["value"][0] = 99.0  # type: ignore[index]
    np.testing.assert_array_equal(trial.params["value"], [1.0, 2.0])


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

    invalid_positions = dict(arrays)
    invalid_positions["positions"] = np.zeros((1, 2))
    with pytest.raises(ValueError, match="positions must be a vector"):
        StructuralDataset(invalid_positions, dataset.metadata)

    invalid_samples = dict(arrays)
    invalid_samples["load/force"] = np.zeros((1, 2, 20))
    with pytest.raises(ValueError, match="one entry per sample"):
        StructuralDataset(invalid_samples, dataset.metadata)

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


def test_callable_generation_validation_and_failures() -> None:
    sensor_list = [sensors.Accelerometer(position=0)]
    valid = {
        "n_samples": 1,
        "system_builder": lambda trial: systems.ShearBuilding([1.0], [10.0]),
        "load_builder": lambda trial: loads.WhiteNoise(rms=1),
        "sensors": sensor_list,
        "time": np.arange(10, dtype=np.float64) / 10.0,
        "positions": np.asarray([0.0]),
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
    ]
    for arguments in invalid_arguments:
        with pytest.raises((TypeError, ValueError)):
            generate_dataset(**arguments)  # type: ignore[arg-type]

    unseeded = generate_dataset(**valid)  # type: ignore[arg-type]
    assert unseeded.metadata["seed"] >= 0  # type: ignore[operator]

    with pytest.raises(RuntimeError, match="sample 0"):
        generate_dataset(  # type: ignore[arg-type]
            **{**valid, "system_builder": lambda trial: object()}
        )
    with pytest.raises(RuntimeError, match="sample 0"):
        generate_dataset(  # type: ignore[arg-type]
            **{**valid, "load_builder": lambda trial: object()}
        )

    def colliding_names(trial: Trial) -> systems.ShearBuilding:
        trial.record("a.b", 1.0)
        trial.record("a_b", 2.0)
        return systems.ShearBuilding([1.0], [10.0])

    with pytest.raises(ValueError, match="collide"):
        generate_dataset(**{**valid, "system_builder": colliding_names})  # type: ignore[arg-type]

    def invalid_name(trial: Trial) -> systems.ShearBuilding:
        trial.record("...", 1.0)
        return systems.ShearBuilding([1.0], [10.0])

    with pytest.raises(ValueError, match="letter or number"):
        generate_dataset(**{**valid, "system_builder": invalid_name})  # type: ignore[arg-type]
