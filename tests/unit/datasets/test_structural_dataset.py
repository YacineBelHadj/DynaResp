from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dynaresp import (
    Choice,
    DatasetRecipe,
    LogUniform,
    Normal,
    StructuralDataset,
    Uniform,
    loads,
    sensors,
    systems,
)
from dynaresp.datasets import BeamDamage
from dynaresp.datasets.core import _import_zarr
from dynaresp.distributions import describe_variable, sample_variable


def recipe() -> DatasetRecipe:
    return DatasetRecipe(
        system=systems.ShearBuilding(
            masses=[1000.0, 900.0],
            stiffnesses=[1.0e6, 8.0e5],
        ),
        load=loads.WhiteNoise(dof=0, rms=10.0),
        sensors=[
            sensors.Accelerometer(
                position=0,
                noise=sensors.GaussianNoise(snr_db=30.0),
            )
        ],
        vary={
            "masses": Uniform(800.0, 1200.0),
            "damping_ratio": Choice([0.01, 0.02]),
            "load.rms": LogUniform(5.0, 20.0),
        },
        duration=0.5,
        sampling_rate=40.0,
    )


def test_in_memory_dataset_exposes_complete_structural_sample() -> None:
    dataset = recipe().generate(n_samples=4, seed=42)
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
    assert "Storage: memory" in dataset.summary()
    np.testing.assert_array_equal(dataset[-1].signal, dataset[3].signal)


def test_generation_is_independent_of_worker_count() -> None:
    serial = recipe().generate(n_samples=6, seed=123, workers=1)
    parallel = recipe().generate(n_samples=6, seed=123, workers=2)

    np.testing.assert_array_equal(serial.signal, parallel.signal)
    for index in range(6):
        assert serial[index].metadata["seed"] == parallel[index].metadata["seed"]
        np.testing.assert_array_equal(
            serial[index].target["masses"], parallel[index].target["masses"]
        )


def test_zarr_generation_is_incremental_lazy_and_reopenable(tmp_path: Path) -> None:
    output = tmp_path / "structural.zarr"
    generated = recipe().generate(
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


def test_damage_targets_and_recipe_are_saved_with_beam_samples() -> None:
    beam = systems.CantileverBeam(
        length=5,
        material="steel",
        section=("rectangular", 0.1, 0.02),
        n_elements=6,
        n_modes=3,
    )
    dataset = beam.generate_dataset(
        n_samples=2,
        vary={
            "damage.position": Uniform(0.5, 4.5),
            "damage.severity": Uniform(0.05, 0.3),
        },
        load=loads.WhiteNoise(position=4.0, rms=20.0),
        sensors=[sensors.Accelerometer(position=2.0)],
        duration=0.2,
        sampling_rate=50,
        seed=10,
    )
    sample = dataset[0]

    assert 0.5 <= sample.target["damage_position"] <= 4.5
    assert 0.05 <= sample.target["damage_severity"] <= 0.3
    assert sample.metadata["recipe"] == dataset.metadata["recipe"]
    assert sample.modal["mode_shapes"].shape == (3, 101)


def test_distribution_shapes_population_and_reproducibility() -> None:
    rng = np.random.default_rng(4)
    assert np.asarray(Uniform(0, 1).sample(rng, (3,))).shape == (3,)
    assert np.asarray(Normal(0, 1).sample(rng, (2,))).shape == (2,)
    assert LogUniform(1, 10).sample(np.random.default_rng(1)) > 0
    selected = Choice([[1, 2], [3, 4]]).sample(np.random.default_rng(2), (2,))
    assert np.asarray(selected).shape == (2,)


@pytest.mark.parametrize(
    "operation",
    [
        lambda: Uniform(1, 1),
        lambda: LogUniform(0, 1),
        lambda: Normal(0, -1),
        lambda: Choice([]),
        lambda: recipe().generate(n_samples=0),
        lambda: recipe().generate(n_samples=1, workers=0),
    ],
)
def test_recipe_and_distributions_validate_inputs(operation: object) -> None:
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
    dataset = recipe().generate(n_samples=1, seed=3)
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


def test_distribution_adapters_and_descriptions() -> None:
    class ScipyLike:
        def rvs(
            self,
            *,
            size: tuple[int, ...] | None,
            random_state: np.random.Generator,
        ) -> np.ndarray:
            return random_state.uniform(size=size)

    rng = np.random.default_rng(1)
    assert np.asarray(sample_variable(ScipyLike(), rng, (2,))).shape == (2,)
    np.testing.assert_array_equal(
        sample_variable(lambda generator, shape: np.ones(shape), rng, (2,)),
        [1.0, 1.0],
    )
    assert sample_variable(lambda generator: 2.0, rng) == 2.0
    np.testing.assert_array_equal(sample_variable(3.0, rng, (2,)), [3.0, 3.0])
    assert describe_variable([1.0, 2.0])["type"] == "choice"
    assert describe_variable(lambda generator: 1.0)["type"] == "callable"
    assert describe_variable(2.0) == {"type": "constant", "value": 2.0}
    assert Uniform(0, 1).to_config()["type"] == "uniform"
    assert LogUniform(1, 2).to_config()["type"] == "log_uniform"
    assert Normal(0, 1).to_config()["type"] == "normal"
    assert Choice([1]).to_config()["type"] == "choice"

    with pytest.raises(ValueError, match="shape"):
        Choice([[1, 2]]).sample(rng, (3,))
    with pytest.raises(ValueError, match="shape"):
        sample_variable(lambda generator: [1, 2], rng, (3,))
    with pytest.raises(ValueError, match="finite"):
        sample_variable(np.nan, rng)


def test_dataset_validation_and_record_errors(tmp_path: Path) -> None:
    dataset = recipe().generate(n_samples=2, seed=1)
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
        StructuralDataset.from_records([], n_samples=1, time=dataset.time, metadata={})
    first_record = {
        name: np.asarray(value[0]) for name, value in arrays.items() if name != "time"
    }
    with pytest.raises(ValueError, match="changed fields"):
        StructuralDataset.from_records(
            [first_record, {"signal": first_record["signal"]}],
            n_samples=2,
            time=dataset.time,
            metadata=dataset.metadata,
        )
    with pytest.raises(ValueError, match="record count"):
        StructuralDataset.from_records(
            [first_record],
            n_samples=2,
            time=dataset.time,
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


def test_recipe_configuration_and_generation_failures() -> None:
    base = systems.ShearBuilding([1.0], [10.0])
    load = loads.WhiteNoise(rms=1)
    sensor_list = [sensors.Accelerometer(position=0)]
    valid = {
        "system": base,
        "load": load,
        "sensors": sensor_list,
        "duration": 1.0,
        "sampling_rate": 10.0,
    }

    invalid_arguments = [
        {**valid, "system": object()},
        {**valid, "load": object()},
        {**valid, "sensors": [object()]},
        {**valid, "duration": 0.0},
        {**valid, "sampling_rate": 0.0},
        {**valid, "vary": {"": Uniform(0, 1)}},
    ]
    for arguments in invalid_arguments:
        with pytest.raises((TypeError, ValueError)):
            DatasetRecipe(**arguments)  # type: ignore[arg-type]

    with pytest.raises(NotImplementedError, match="sensor configuration"):
        DatasetRecipe(**valid, vary={"sensors.0.noise": Uniform(0, 1)})  # type: ignore[arg-type]
    with pytest.raises(KeyError, match="unknown"):
        DatasetRecipe(**valid, vary={"unknown": Uniform(0, 1)})  # type: ignore[arg-type]

    valid_recipe = DatasetRecipe(**valid)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_samples"):
        valid_recipe.generate(n_samples=True)
    with pytest.raises(ValueError, match="workers"):
        valid_recipe.generate(n_samples=1, workers=True)
    with pytest.raises(ValueError, match="seed"):
        valid_recipe.generate(n_samples=1, seed=-1)
    unseeded = valid_recipe.generate(n_samples=1)
    assert unseeded.metadata["seed"] >= 0  # type: ignore[operator]

    failing = DatasetRecipe(
        **valid,  # type: ignore[arg-type]
        vary={"masses": Uniform(-2.0, -1.0)},
    )
    with pytest.raises(RuntimeError, match="sample 0"):
        failing.generate(n_samples=1, seed=1)
