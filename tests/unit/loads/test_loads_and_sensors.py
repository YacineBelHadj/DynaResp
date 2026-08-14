from __future__ import annotations

import numpy as np
import pytest

from dynaresp import loads, sensors, systems
from dynaresp.axes import validate_positions, validate_time
from dynaresp.loads.base import SumLoad
from dynaresp.simulation import simulate


def test_moving_and_wheel_loads_preserve_active_point_force() -> None:
    time = np.arange(0.0, 2.0, 0.1)
    positions = np.linspace(0.0, 5.0, 6)
    moving = loads.MovingLoad(value=-100.0, speed=2.0).generate(time, positions, seed=1)
    wheels = loads.TwoWheelLoad(
        front_load=-100.0,
        rear_load=-80.0,
        speed=2.0,
        wheel_spacing=1.0,
        start_position=1.0,
    ).generate(time, positions, seed=1)

    np.testing.assert_allclose(moving.values.sum(axis=0), -100.0)
    assert np.min(wheels.values.sum(axis=0)) == pytest.approx(-180.0)
    np.testing.assert_array_equal(moving.time, time)
    np.testing.assert_array_equal(moving.positions, positions)


def test_two_wheels_are_two_moving_spatial_spikes() -> None:
    time = np.arange(0.0, 1.0, 0.01)
    positions = np.linspace(0.0, 5.0, 21)
    history = loads.TwoWheelLoad(
        front_load=-4000.0,
        rear_load=-3500.0,
        speed=2.5,
        wheel_spacing=1.25,
        start_position=1.25,
    ).generate(time, positions, seed=1)

    snapshot = history.values[:, 50]
    nonzero = np.flatnonzero(snapshot)
    np.testing.assert_array_equal(history.positions[nonzero], [1.25, 2.5])
    np.testing.assert_allclose(snapshot[nonzero], [-3500.0, -4000.0])

    front_peak = np.argmin(history.values, axis=0)
    assert history.positions[front_peak[-1]] > history.positions[front_peak[0]]


def test_runner_contacts_appear_and_disappear_one_at_a_time() -> None:
    time = np.arange(0.0, 2.0, 0.005)
    positions = np.linspace(0.0, 10.0, 41)
    history = loads.RunnerLoad(
        mass=75.0,
        speed=3.0,
        step_frequency=2.5,
        contact_duration=0.2,
    ).generate(time, positions, seed=1)

    active = np.any(history.values != 0.0, axis=0)
    transitions = np.diff(active.astype(np.int8))
    assert np.count_nonzero(transitions == 1) >= 3
    assert np.count_nonzero(transitions == -1) >= 3
    assert np.any(active)
    assert np.any(~active)

    for column in np.flatnonzero(active):
        supports = np.flatnonzero(history.values[:, column])
        assert supports.size == 1


def test_runner_contacts_have_body_weight_impulse_per_second() -> None:
    time = np.arange(0.0, 4.0, 0.001)
    positions = np.linspace(0.0, 20.0, 21)
    load = loads.RunnerLoad(
        mass=70.0,
        speed=3.0,
        step_frequency=2.0,
        contact_duration=0.2,
    )
    history = load.generate(time, positions, seed=0)

    total_impulse = np.trapezoid(history.values.sum(axis=0), time)
    expected_contacts = 8
    assert total_impulse == pytest.approx(
        expected_contacts * 70.0 * 9.81 / 2.0,
        rel=2e-3,
    )


def test_time_series_interpolates_and_sum_load_superposes() -> None:
    time = np.arange(0.0, 1.0, 0.1)
    positions = np.asarray([0.0])
    measured = loads.TimeSeries(
        values=[0.0, 1.0, 0.0],
        sample_times=[0.0, 0.5, 1.0],
        scale=2.0,
    )
    combined = measured + loads.Harmonic(amplitude=1.0, frequency=1.0)
    history = combined.generate(time, positions, seed=3)

    assert history.values.shape == (1, 10)
    assert combined.to_config()["type"] == "SumLoad"


def test_function_load_receives_validated_dataclass_inputs() -> None:
    time = np.arange(0.0, 1.0, 0.1)
    positions = np.asarray([0.0, 1.0])

    def force(inputs: loads.ForceInput) -> np.ndarray:
        assert isinstance(inputs, loads.ForceInput)
        return inputs.positions[:, None] + inputs.time[None, :]

    history = loads.FunctionLoad(force).generate(
        time,
        positions,
        seed=3,
    )

    assert history.values.shape == (2, 10)
    np.testing.assert_array_equal(history.positions, positions)
    np.testing.assert_allclose(history.values[1], 1.0 + time)


def test_function_load_validates_callback_results() -> None:
    time = np.arange(0.0, 1.0, 0.1)
    positions = np.asarray([0.0])

    with pytest.raises(ValueError, match="must return shape"):
        loads.FunctionLoad(lambda inputs: np.zeros(inputs.time.size)).generate(
            time, positions
        )
    with pytest.raises(ValueError, match="finite"):
        loads.FunctionLoad(
            lambda inputs: np.full(
                (inputs.positions.size, inputs.time.size),
                np.nan,
            )
        ).generate(time, positions)
    with pytest.raises(TypeError, match="callable"):
        loads.FunctionLoad(object())  # type: ignore[arg-type]


def test_axes_are_validated_without_being_generated() -> None:
    time = np.arange(10, dtype=np.float64) / 10.0
    positions = np.linspace(0.0, 2.0, 5)

    np.testing.assert_array_equal(validate_time(time), time)
    np.testing.assert_array_equal(validate_positions(positions), positions)
    with pytest.raises(ValueError, match="at least two"):
        validate_time([0.0])
    with pytest.raises(ValueError, match="strictly increasing"):
        validate_positions([0.0, 0.0])


@pytest.mark.parametrize(
    ("effect", "expected"),
    [
        (sensors.Bias(2.0), [1.0, 2.0, 3.0]),
        (sensors.Sensitivity(2.0), [-2.0, 0.0, 2.0]),
        (sensors.Clipping(-0.5, 0.5), [-0.5, 0.0, 0.5]),
        (sensors.Quantization(bits=2, full_scale=1.0), [-1.0, 1 / 3, 1.0]),
        (sensors.Dropout(probability=1.0, value=np.nan), [np.nan] * 3),
    ],
)
def test_measurement_effects_are_explicit_post_processing(
    effect: sensors.MeasurementEffect,
    expected: list[float],
) -> None:
    clean = np.asarray([-1.0, 0.0, 1.0])
    measured = effect.apply(clean, np.random.default_rng(1))
    np.testing.assert_allclose(measured, expected, equal_nan=True)
    np.testing.assert_array_equal(clean, [-1.0, 0.0, 1.0])
    assert effect.to_config()["type"] == type(effect).__name__


def test_absolute_gaussian_noise_and_mixed_sensor_quantities() -> None:
    system = systems.ShearBuilding([1.0], [100.0])
    sensor_list = [
        sensors.DisplacementSensor(position=0),
        sensors.VelocitySensor(position=0),
        sensors.Accelerometer(
            position=0,
            noise=sensors.GaussianNoise(standard_deviation=0.1),
        ),
    ]
    time = np.arange(100, dtype=np.float64) / 100.0
    positions = np.asarray([0.0])
    result = system.simulate(
        load=loads.Impulse(position=0, magnitude=1.0, time=0.1),
        sensors=sensor_list,
        time=time,
        positions=positions,
        seed=8,
    )

    np.testing.assert_allclose(result.clean_signal[0], result.displacement[0])
    np.testing.assert_allclose(result.clean_signal[1], result.velocity[0])
    assert not np.array_equal(result.signal[2], result.clean_signal[2])


@pytest.mark.parametrize(
    "operation",
    [
        lambda: loads.WhiteNoise(rms=-1),
        lambda: loads.Harmonic(amplitude=1, frequency=-1),
        lambda: loads.Impulse(position=np.nan, magnitude=1),
        lambda: loads.Chirp(
            amplitude=1, start_frequency=1, end_frequency=2, method="quadratic"
        ),
        lambda: loads.MovingLoad(value=1, speed=0),
        lambda: loads.RunnerLoad(
            mass=70, speed=2, step_frequency=2, contact_duration=1
        ),
        lambda: sensors.GaussianNoise(),
        lambda: sensors.Clipping(1, 0),
        lambda: sensors.Quantization(bits=0, full_scale=1),
        lambda: sensors.Dropout(probability=2),
    ],
)
def test_loads_and_measurements_validate_parameters(operation: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        operation()  # type: ignore[operator]


def test_mdof_rejects_fractional_sensor_and_load_positions() -> None:
    system = systems.ShearBuilding([1.0], [100.0])
    with pytest.raises(ValueError, match="integer"):
        system.observation_vector(0.5)
    with pytest.raises(ValueError, match="integer"):
        system.simulate(
            load=loads.WhiteNoise(position=0.5, rms=1.0),
            sensors=[],
            time=[0.0, 0.1],
            positions=[0.5],
        )


def test_load_protocol_configuration_and_time_validation() -> None:
    load = loads.WhiteNoise(rms=1)
    assert load.to_config()["rms"] == 1
    with pytest.raises(ValueError, match="empty"):
        SumLoad(())
    assert load.__add__(object()) is NotImplemented

    with pytest.raises(ValueError, match="at least two"):
        validate_time([0])
    with pytest.raises(ValueError, match="equally spaced"):
        validate_time([0, 1, 3])
    with pytest.raises(ValueError, match="non-empty"):
        validate_positions([])


def test_empty_sensors_and_simulation_configuration_validation() -> None:
    system = systems.ShearBuilding([1.0], [100.0])
    time = np.arange(10, dtype=np.float64) / 10.0
    positions = np.asarray([0.0])
    result = system.simulate(
        load=loads.Harmonic(position=0, amplitude=1, frequency=1),
        sensors=[],
        time=time,
        positions=positions,
    )
    assert result.signal.shape == (0, 10)

    with pytest.raises(TypeError, match="system"):
        simulate(
            system=object(),  # type: ignore[arg-type]
            load=loads.WhiteNoise(rms=1),
            sensors=[],
            time=time,
            positions=positions,
        )
    with pytest.raises(TypeError, match="load"):
        simulate(
            system=system,
            load=object(),  # type: ignore[arg-type]
            sensors=[],
            time=time,
            positions=positions,
        )
    with pytest.raises(TypeError, match="sensors"):
        simulate(
            system=system,
            load=loads.WhiteNoise(rms=1),
            sensors=[object()],  # type: ignore[list-item]
            time=time,
            positions=positions,
        )
    with pytest.raises(ValueError, match="at least two"):
        system.simulate(
            load=loads.WhiteNoise(rms=1),
            sensors=[],
            time=[0.0],
            positions=positions,
        )
    with pytest.raises(ValueError, match="positions"):
        system.simulate(
            load=loads.WhiteNoise(rms=1),
            sensors=[],
            time=time,
            positions=[],
        )


def test_more_load_validation_and_edge_cases() -> None:
    time = np.arange(0.0, 1.0, 0.1)
    positions = np.asarray([0.0])
    with pytest.raises(ValueError, match="overlap"):
        loads.Chirp(
            amplitude=1,
            start_frequency=1,
            end_frequency=2,
            start_time=2,
        ).generate(time, positions)
    with pytest.raises(ValueError, match="match time"):
        loads.TimeSeries(values=[1, 2]).generate(time, positions)
    with pytest.raises(ValueError, match="sample_times"):
        loads.TimeSeries(values=[1, 2], sample_times=[0, 0])
    stationary = loads.RunnerLoad(
        mass=70,
        speed=2,
        step_frequency=2,
        contact_duration=0.2,
        start_position=2,
    )
    with pytest.raises(ValueError, match="start_position"):
        stationary.generate(time, positions)


def test_sensor_validation_and_partial_dropout() -> None:
    with pytest.raises(ValueError, match="finite"):
        sensors.Accelerometer(position=np.nan)
    with pytest.raises(TypeError, match="MeasurementEffect"):
        sensors.Accelerometer(position=0, effects=[object()])  # type: ignore[list-item]
    clean = np.ones(100)
    dropped = sensors.Dropout(0.5).apply(clean, np.random.default_rng(2))
    assert 0 < np.count_nonzero(dropped == 0.0) < 100
    assert sensors.GaussianNoise(snr_db=20).apply(
        np.zeros(3), np.random.default_rng(1)
    ).tolist() == [0.0, 0.0, 0.0]
