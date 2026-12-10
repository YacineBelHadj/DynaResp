import sys

import numpy as np
import pytest

import dynaresp as dr


def test_trial_matrix_couples_load_and_stiffness_across_workers(tmp_path):
    optuna = pytest.importorskip("optuna")
    time = np.arange(11) / 100
    positions = [0, 1]
    forces = np.zeros((2, len(time)))
    seen = []

    def make_case(trial):
        assert isinstance(trial, optuna.trial.Trial)
        seen.append(trial.number)
        temperature = trial.suggest_float("temperature", 1.0, 20.0)
        floor = trial.suggest_int("floor", 0, 1)
        regime = trial.suggest_categorical("regime", ["idle", "active"])
        scale = trial.suggest_categorical("scale", [1, 2.5])
        forces.fill(0)
        forces[floor] = temperature * scale if regime == "active" else temperature
        return dr.ShearBuilding([2, 1], [1000 + temperature, 2000]), forces

    config = {
        "make_case": make_case,
        "n_samples": 6,
        "seed": 42,
        "time": time,
        "positions": positions,
        "sensors": [dr.sensors.Accelerometer(position=1)],
        "record": [
            dr.Record.signal,
            dr.Record.load.force,
            dr.Record.case_parameter,
            dr.Record.system_parameter.stiffness_matrix,
            dr.Record.metadata.generation,
        ],
    }
    memory = dr.generate_dataset(**config)
    path = tmp_path / "cases.zarr"
    dr.generate_dataset(**config, workers=3, output=path)
    stored = dr.StructuralDataset.open(path)
    assert seen == list(range(6)) * 2
    assert stored.metadata["variability"]["mode"] == "optuna"
    choices = stored.metadata["categorical_choices"]["regime"]
    assert choices == ["idle", "active"]
    assert len({row.target["temperature"] for row in memory}) == len(memory)
    for a, b in zip(memory, stored, strict=True):
        assert a.target == b.target
        np.testing.assert_array_equal(a.signal, b.signal)
        np.testing.assert_array_equal(a.load["force"], b.load["force"])
        temperature = a.target["temperature"]
        scale = a.target["scale"] if choices[a.target["regime"]] == "active" else 1
        np.testing.assert_allclose(
            a.load["force"][a.target["floor"]], temperature * scale
        )
        np.testing.assert_array_equal(a.load["force"][1 - a.target["floor"]], 0)
        np.testing.assert_allclose(
            a.system["stiffness_matrix"][0, 0], 3000 + temperature
        )


def test_beam_returns_existing_load_and_can_branch_without_recording_parameters():
    pytest.importorskip("optuna")
    beam = dr.Beam(
        length=2,
        material="steel",
        section=("rectangular", 0.1, 0.02),
        n_modes=2,
        n_elements=3,
    )

    def make_case(trial):
        amplitude = trial.suggest_float("amplitude", 1, 2) if trial.number else 1
        return beam, dr.loads.Harmonic(amplitude=amplitude, frequency=2, position=0.75)

    dataset = dr.generate_dataset(
        make_case=make_case,
        n_samples=2,
        time=np.arange(12) / 100,
        positions=[0, 1, 2],
        sensors=[dr.sensors.Accelerometer(position=1)],
        record=[dr.Record.load.force, dr.Record.signal],
        seed=2,
    )
    assert dataset[0].load["force"].shape == (2, 12)
    assert np.any(dataset[0].signal)
    assert not np.array_equal(dataset[0].signal, dataset[1].signal)


def test_trial_errors_report_the_sample_and_cleanup_zarr(tmp_path):
    pytest.importorskip("optuna")
    time = np.arange(4) / 10
    system = dr.ShearBuilding([1], [10])

    def make_case(trial):
        return system, np.ones((1, 4) if not trial.number else (4, 1))

    path = tmp_path / "invalid.zarr"
    config = {
        "make_case": make_case,
        "n_samples": 2,
        "time": time,
        "positions": [0],
        "sensors": [],
        "record": [dr.Record.load.values],
        "output": path,
    }
    with pytest.raises(RuntimeError, match="sample 1") as error:
        dr.generate_dataset(**config)
    assert "shape" in str(error.value.__cause__)
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="cannot be combined"):
        dr.generate_dataset(**config, cases=[{}])


def test_optuna_is_optional(monkeypatch):
    monkeypatch.setitem(sys.modules, "optuna", None)
    config = {
        "n_samples": 1,
        "time": [0, 0.1],
        "positions": [0],
        "sensors": [],
        "record": [dr.Record.load.values],
    }
    with pytest.raises(ImportError, match=r"dynaresp\[optuna\]"):
        dr.generate_dataset(**config, make_case=lambda trial: None)
    dataset = dr.generate_dataset(
        **config,
        system_builder=lambda case: dr.ShearBuilding([1], [10]),
        load_builder=lambda case: dr.loads.MatrixLoad([[2, 3]]),
    )
    np.testing.assert_array_equal(dataset[0].load["values"], [[2, 3]])
