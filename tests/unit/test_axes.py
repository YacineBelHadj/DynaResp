from __future__ import annotations

import numpy as np
import pytest

import dynaresp as dr
import dynaresp.axes as axis_config


@pytest.fixture
def unset_axes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(axis_config, "_time_axis", None)
    monkeypatch.setattr(axis_config, "_position_axis", None)


def test_configured_axes_are_used_by_loads_simulations_and_datasets(
    unset_axes: None,
) -> None:
    time = np.arange(100, dtype=np.float64) / 100.0
    positions = np.arange(2, dtype=np.float64)
    dr.set_time_axis(time)
    dr.set_position_axis(positions)

    load = dr.loads.Harmonic(position=0, amplitude=10.0, frequency=2.0)
    history = load.generate()
    np.testing.assert_array_equal(history.time, time)
    np.testing.assert_array_equal(history.positions, positions)

    system = dr.systems.ShearBuilding(
        masses=[1000.0, 900.0],
        stiffnesses=[1.0e6, 8.0e5],
    )
    result = system.simulate(
        load=load,
        sensors=[dr.sensors.Accelerometer(position=0)],
    )
    np.testing.assert_array_equal(result.time, time)
    np.testing.assert_array_equal(result.positions, positions)

    dataset = dr.generate_dataset(
        n_samples=1,
        system_builder=lambda trial: system,
        load_builder=lambda trial: load,
        sensors=[dr.sensors.Accelerometer(position=0)],
        seed=7,
    )
    np.testing.assert_array_equal(dataset.time, time)
    np.testing.assert_array_equal(dataset.positions, positions)


def test_explicit_axes_override_configured_defaults(unset_axes: None) -> None:
    dr.set_time_axis([0.0, 1.0])
    dr.set_position_axis([0.0])

    history = dr.loads.Impulse(position=2.0, magnitude=1.0).generate(
        time=[0.0, 0.1, 0.2],
        positions=[1.0, 2.0],
    )
    np.testing.assert_array_equal(history.time, [0.0, 0.1, 0.2])
    np.testing.assert_array_equal(history.positions, [1.0, 2.0])


def test_missing_and_invalid_global_axes_are_reported(unset_axes: None) -> None:
    with pytest.raises(RuntimeError, match="set_time_axis"):
        dr.loads.WhiteNoise(rms=1.0).generate()

    dr.set_time_axis([0.0, 0.1])
    with pytest.raises(RuntimeError, match="set_position_axis"):
        dr.loads.WhiteNoise(rms=1.0).generate()

    with pytest.raises(ValueError, match="equally spaced"):
        dr.set_time_axis([0.0, 0.1, 0.3])
    with pytest.raises(ValueError, match="strictly increasing"):
        dr.set_position_axis([0.0, 0.0])
