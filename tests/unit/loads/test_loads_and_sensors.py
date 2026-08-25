from __future__ import annotations

import pickle

import numpy as np
import pytest

from dynaresp import loads, sensors, systems
from dynaresp.axes import validate_positions, validate_time
from dynaresp.loads.base import SumLoad
from dynaresp.simulation import SimulationResult, SimulationSpec, run_simulation


def _simulate(
    *,
    system: systems.StructuralSystem,
    load: loads.Load,
    sensors: list[sensors.Sensor],
    time: np.ndarray | list[float],
    positions: np.ndarray | list[float],
    seed: int | None = None,
) -> SimulationResult:
    """Keep solver-focused tests concise while exercising the explicit API."""
    return run_simulation(
        SimulationSpec(
            system=system,
            load=load,
            sensors=tuple(sensors),
            time=time,
            positions=positions,
        ),
        seed=seed,
    )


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


def test_runner_keeps_one_linear_sized_point_force_component() -> None:
    time = np.arange(0.0, 60.0, 0.01)
    history = loads.RunnerLoad(
        mass=70.0,
        speed=3.0,
        step_frequency=2.0,
        contact_duration=0.2,
    ).generate(time, np.linspace(0.0, 200.0, 21))

    assert len(history.point_forces) == 1
    component = history.point_forces[0]
    assert component.positions.shape == time.shape
    assert component.values.shape == time.shape
    assert component.active.shape == time.shape
    assert (
        component.positions.nbytes + component.values.nbytes + component.active.nbytes
        == 17 * time.size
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
    result = _simulate(
        system=system,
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
        _simulate(
            system=system,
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
    result = _simulate(
        system=system,
        load=loads.Harmonic(position=0, amplitude=1, frequency=1),
        sensors=[],
        time=time,
        positions=positions,
    )
    assert result.signal.shape == (0, 10)

    with pytest.raises(TypeError, match="system"):
        _simulate(
            system=object(),  # type: ignore[arg-type]
            load=loads.WhiteNoise(rms=1),
            sensors=[],
            time=time,
            positions=positions,
        )
    with pytest.raises(TypeError, match="load"):
        _simulate(
            system=system,
            load=object(),  # type: ignore[arg-type]
            sensors=[],
            time=time,
            positions=positions,
        )
    with pytest.raises(TypeError, match="sensors"):
        _simulate(
            system=system,
            load=loads.WhiteNoise(rms=1),
            sensors=[object()],  # type: ignore[list-item]
            time=time,
            positions=positions,
        )
    with pytest.raises(ValueError, match="at least two"):
        _simulate(
            system=system,
            load=loads.WhiteNoise(rms=1),
            sensors=[],
            time=[0.0],
            positions=positions,
        )
    with pytest.raises(ValueError, match="positions"):
        _simulate(
            system=system,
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
    outside_reporting_grid = loads.RunnerLoad(
        mass=70,
        speed=2,
        step_frequency=2,
        contact_duration=0.2,
        start_position=2,
    )
    history = outside_reporting_grid.generate(time, positions)
    assert not np.any(history.values)
    assert history.point_forces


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


@pytest.mark.parametrize(
    "load",
    [
        loads.Harmonic(
            position=2.3,
            amplitude=10.0,
            frequency=2.0,
        ),
        loads.MovingLoad(
            value=-100.0,
            speed=1.0,
            start_position=0.5,
        ),
        loads.TwoWheelLoad(
            front_load=-100.0,
            rear_load=-80.0,
            speed=1.0,
            wheel_spacing=0.5,
            start_position=1.0,
        ),
        loads.RunnerLoad(
            mass=70.0,
            speed=2.0,
            step_frequency=2.0,
            contact_duration=0.2,
        ),
    ],
)
def test_point_force_projection_is_independent_of_grid_resolution(
    load: loads.Load,
) -> None:
    system = systems.Beam(
        length=5.0,
        material="steel",
        section=("rectangular", 0.1, 0.02),
        n_elements=8,
        n_modes=3,
    )
    time = np.arange(100, dtype=np.float64) / 100.0

    coarse = _simulate(
        system=system,
        load=load,
        sensors=[],
        time=time,
        positions=[0.0, 5.0],
        seed=4,
    )
    fine = _simulate(
        system=system,
        load=load,
        sensors=[],
        time=time,
        positions=np.linspace(0.0, 5.0, 31),
        seed=4,
    )

    np.testing.assert_allclose(coarse.force, fine.force)


def test_fixed_point_force_can_lie_outside_the_reporting_grid() -> None:
    system = systems.Beam(
        length=5.0,
        material="steel",
        section=("rectangular", 0.1, 0.02),
        n_elements=8,
        n_modes=3,
    )
    time = np.arange(20, dtype=np.float64) / 20.0
    load = loads.Harmonic(position=2.3, amplitude=10.0, frequency=2.0)

    narrow = _simulate(
        system=system,
        load=load,
        sensors=[],
        time=time,
        positions=[0.0, 1.0],
    )
    full = _simulate(
        system=system,
        load=load,
        sensors=[],
        time=time,
        positions=[0.0, 5.0],
    )

    assert not np.any(narrow.load_values)
    assert np.any(narrow.force)
    assert narrow.point_forces[0].positions[0] == 2.3
    np.testing.assert_allclose(narrow.force, full.force)


@pytest.mark.parametrize(
    "load",
    [
        loads.MovingLoad(value=-100.0, speed=1.0),
        loads.TwoWheelLoad(
            front_load=-100.0,
            rear_load=-80.0,
            speed=1.0,
            wheel_spacing=0.5,
            start_position=0.5,
        ),
        loads.RunnerLoad(
            mass=70.0,
            speed=2.0,
            step_frequency=2.0,
            contact_duration=0.2,
        ),
    ],
)
def test_moving_force_is_independent_of_reporting_extent(load: loads.Load) -> None:
    system = systems.Beam(
        length=5.0,
        material="steel",
        section=("rectangular", 0.1, 0.02),
        n_elements=8,
        n_modes=3,
    )
    time = np.arange(100, dtype=np.float64) / 100.0

    full = _simulate(
        system=system,
        load=load,
        sensors=[],
        time=time,
        positions=[0.0, 5.0],
    )
    narrow = _simulate(
        system=system,
        load=load,
        sensors=[],
        time=time,
        positions=[2.0, 3.0],
    )

    np.testing.assert_allclose(narrow.force, full.force)


def test_exact_only_point_component_is_additive_through_sum_load() -> None:
    class ExactOnly(loads.Load):
        def _generate(
            self,
            time: np.ndarray,
            positions: np.ndarray,
            rng: np.random.Generator,
        ) -> loads.LoadHistory:
            del rng
            component = loads.PointForceComponent(
                positions=np.full(time.size, 2.3),
                values=np.ones(time.size),
                active=np.ones(time.size, dtype=np.bool_),
            )
            return loads.LoadHistory(
                time,
                positions,
                np.zeros((positions.size, time.size)),
                {"type": "ExactOnly"},
                (component,),
            )

    system = systems.Beam(
        length=5.0,
        material="steel",
        section=("rectangular", 0.1, 0.02),
        n_elements=8,
        n_modes=3,
    )
    time = np.arange(4, dtype=np.float64) / 10.0
    zero_field = loads.FunctionLoad(
        lambda inputs: np.zeros((inputs.positions.size, inputs.time.size))
    )
    result = _simulate(
        system=system,
        load=ExactOnly() + zero_field,
        sensors=[],
        time=time,
        positions=[0.0, 1.0],
    )

    expected = np.repeat(system.observation_vector(2.3)[:, None], time.size, axis=1)
    np.testing.assert_allclose(result.force, expected)


def test_simulation_uses_a_loads_public_generate_override() -> None:
    calls: list[int | None] = []

    class PublicOverride(loads.Load):
        def generate(
            self,
            time: np.ndarray | list[float],
            positions: np.ndarray | list[float],
            *,
            seed: int | None = None,
        ) -> loads.LoadHistory:
            calls.append(seed)
            return loads.FunctionLoad(
                lambda inputs: np.ones(
                    (inputs.positions.size, inputs.time.size),
                    dtype=np.float64,
                )
            ).generate(time, positions, seed=seed)

        def _generate(
            self,
            time: np.ndarray,
            positions: np.ndarray,
            rng: np.random.Generator,
        ) -> loads.LoadHistory:
            raise AssertionError("run_simulation bypassed the public override")

    result = _simulate(
        system=systems.ShearBuilding([1.0], [10.0]),
        load=PublicOverride(),
        sensors=[],
        time=np.arange(4, dtype=np.float64) / 10.0,
        positions=[0.0],
    )

    assert len(calls) == 1
    np.testing.assert_array_equal(result.force, np.ones((1, 4)))


def test_load_history_derives_caches_and_pickles_reporting_values() -> None:
    time = np.asarray([0.0, 0.1])
    positions = np.asarray([0.0, 1.0])
    distributed = np.asarray([[1.0, 2.0], [3.0, 4.0]])
    component = loads.PointForceComponent(
        positions=np.asarray([0.1, 0.9]),
        values=np.asarray([5.0, 6.0]),
        active=np.ones(2, dtype=np.bool_),
    )
    history = loads.LoadHistory(
        time,
        positions,
        distributed,
        {"type": "combined"},
        (component,),
    )

    assert "values" not in vars(history)
    np.testing.assert_array_equal(history.values, [[6.0, 2.0], [3.0, 10.0]])
    assert history.values is history.values

    restored = pickle.loads(pickle.dumps(history))
    np.testing.assert_array_equal(restored.distributed_values, distributed)
    np.testing.assert_array_equal(restored.values, history.values)
    assert restored.description == history.description


def test_fixed_point_outside_beam_is_rejected() -> None:
    system = systems.Beam(
        length=5.0,
        material="steel",
        section=("rectangular", 0.1, 0.02),
        n_elements=8,
        n_modes=3,
    )

    with pytest.raises(ValueError, match="beam"):
        _simulate(
            system=system,
            load=loads.Harmonic(position=6.0, amplitude=1.0, frequency=1.0),
            sensors=[],
            time=[0.0, 0.1],
            positions=[0.0, 5.0],
        )


def test_exact_fractional_mdof_load_position_is_rejected() -> None:
    system = systems.ShearBuilding([1.0, 1.0], [100.0, 100.0])

    with pytest.raises(ValueError, match="integer"):
        _simulate(
            system=system,
            load=loads.Harmonic(position=0.5, amplitude=1.0, frequency=1.0),
            sensors=[],
            time=[0.0, 0.1],
            positions=[0.0, 1.0],
        )


def test_absolute_time_is_preserved_but_solver_time_starts_at_zero() -> None:
    time = np.arange(-1.0, 0.0, 0.01)
    result = _simulate(
        system=systems.ShearBuilding([1.0], [100.0]),
        load=loads.Impulse(position=0, magnitude=1.0, time=-0.5),
        sensors=[],
        time=time,
        positions=[0.0],
    )

    np.testing.assert_array_equal(result.time, time)
    assert np.flatnonzero(result.load_values)[0] == 50


@pytest.mark.parametrize("impulse_time", [-0.1, 1.1])
def test_impulse_outside_simulation_window_is_rejected(
    impulse_time: float,
) -> None:
    with pytest.raises(ValueError, match="within"):
        loads.Impulse(magnitude=1.0, time=impulse_time).generate(
            [0.0, 0.5, 1.0],
            [0.0],
        )


def test_load_scalar_inputs_are_normalized_after_validation() -> None:
    load_fields = [
        (loads.WhiteNoise("1", "0", "0"), ("rms", "position", "mean")),
        (
            loads.Harmonic("1", "2", "0", "0", "0"),
            ("amplitude", "frequency", "position", "phase", "start_time"),
        ),
        (loads.Impulse("1", "0", "0"), ("magnitude", "position", "time")),
        (
            loads.Chirp("1", "1", "2", "0", "0", "1"),
            (
                "amplitude",
                "start_frequency",
                "end_frequency",
                "position",
                "start_time",
                "sweep_duration",
            ),
        ),
        (loads.TimeSeries([1], "0", None, "1"), ("position", "scale")),
        (
            loads.MovingLoad("1", "2", "0", "0"),
            ("value", "speed", "start_position", "start_time"),
        ),
        (
            loads.TwoWheelLoad("1", "1", "2", "1", "0", "0"),
            (
                "front_load",
                "rear_load",
                "speed",
                "wheel_spacing",
                "start_position",
                "start_time",
            ),
        ),
        (
            loads.RunnerLoad("70", "2", "2", ".2", "0", "0", "9.81"),
            (
                "mass",
                "speed",
                "step_frequency",
                "contact_duration",
                "start_position",
                "start_time",
                "gravity",
            ),
        ),
    ]

    for load, field_names in load_fields:
        assert all(isinstance(getattr(load, name), float) for name in field_names)


def test_simulation_spec_is_immutable_and_accepts_an_explicit_rng() -> None:
    time = np.asarray([0.0, 0.1])
    positions = np.asarray([0.0])
    sensor_items = [sensors.Accelerometer(position=0)]
    spec = SimulationSpec(
        system=systems.ShearBuilding([1.0], [100.0]),
        load=loads.WhiteNoise(rms=1.0),
        sensors=tuple(sensor_items),
        time=time,
        positions=positions,
    )
    time[0] = 9.0
    positions[0] = 9.0
    sensor_items.clear()

    np.testing.assert_array_equal(spec.time, [0.0, 0.1])
    np.testing.assert_array_equal(spec.positions, [0.0])
    assert len(spec.sensors) == 1
    with pytest.raises(ValueError, match="read-only"):
        spec.time[0] = 1.0

    first = run_simulation(spec, rng=np.random.default_rng(3))
    second = run_simulation(spec, rng=np.random.default_rng(3))
    np.testing.assert_array_equal(first.signal, second.signal)
    with pytest.raises(ValueError, match="seed or rng"):
        run_simulation(spec, seed=3, rng=np.random.default_rng(3))


def test_non_dataclass_effect_configuration_and_finite_parameters() -> None:
    class IdentityEffect(sensors.MeasurementEffect):
        def apply(
            self,
            signal: np.ndarray,
            rng: np.random.Generator,
        ) -> np.ndarray:
            del rng
            return signal.copy()

    assert IdentityEffect().to_config() == {"type": "IdentityEffect"}
    assert np.isnan(sensors.Dropout(0.5, np.nan).value)
    assert sensors.Bias("1").value == 1.0  # type: ignore[arg-type]
    assert sensors.Quantization(np.int64(2), "1").bits == 2  # type: ignore[arg-type]

    invalid_effects = [
        lambda: sensors.Bias(np.nan),
        lambda: sensors.Sensitivity(np.inf),
        lambda: sensors.Clipping(np.nan, 1.0),
        lambda: sensors.Clipping(0.0, np.inf),
        lambda: sensors.Quantization(2, np.inf),
        lambda: sensors.Dropout(np.nan),
        lambda: sensors.Dropout(0.5, np.inf),
    ]
    for make_effect in invalid_effects:
        with pytest.raises((TypeError, ValueError)):
            make_effect()
