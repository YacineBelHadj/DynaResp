from __future__ import annotations

import numpy as np
import pytest

from dynaresp import loads, sensors, systems
from dynaresp.simulation import SimulationResult, SimulationSpec, run_simulation


def _simulate(
    *,
    system: systems.StructuralSystem,
    load: loads.Load,
    sensors: list[sensors.Sensor],
    time: np.ndarray,
    positions: np.ndarray,
    seed: int | None = None,
) -> SimulationResult:
    return run_simulation(
        SimulationSpec(system, load, tuple(sensors), time, positions),
        seed=seed,
    )


def test_mdof_system_assembles_attached_masses() -> None:
    system = systems.MDOFSystem()
    returned = system.attach_mass(
        name="m1",
        mass=10.0,
        to="ground",
        stiffness=100.0,
        damping=2.0,
    )
    system.attach_mass(
        name="m2",
        mass=20.0,
        to="m1",
        stiffness=50.0,
        damping=1.0,
    )

    assert returned is system
    np.testing.assert_allclose(system.M, np.diag([10.0, 20.0]))
    np.testing.assert_allclose(system.K, [[150.0, -50.0], [-50.0, 50.0]])
    np.testing.assert_allclose(system.C, [[3.0, -1.0], [-1.0, 1.0]])
    assert system.labels == ("m1", "m2")
    assert system.to_config()["attachments"]


def test_direct_mdof_and_shear_building_share_public_contract() -> None:
    direct = systems.MDOFSystem(
        M=np.diag([2.0, 1.0]),
        C=np.diag([0.1, 0.2]),
        K=np.asarray([[3.0, -1.0], [-1.0, 1.0]]),
        labels=["a", "b"],
    )
    shear = systems.ShearBuilding(
        masses=[2.0, 1.0],
        stiffnesses=[2.0, 1.0],
        damping_ratio=0.02,
        labels=["a", "b"],
    )

    np.testing.assert_allclose(direct.K, shear.K)
    assert direct.modal_analysis([0, 1]).mode_shapes.shape == (2, 2)


def test_mdof_modal_signs_are_canonical() -> None:
    system = systems.MDOFSystem(
        M=np.eye(2),
        C=np.zeros((2, 2)),
        K=np.asarray([[3.0, -1.0], [-1.0, 1.0]]),
    )

    mode_shapes = system.modal_analysis([0, 1]).mode_shapes
    pivots = np.argmax(np.abs(mode_shapes), axis=1)

    assert np.all(mode_shapes[np.arange(system.ndof), pivots] >= 0.0)


def test_shear_building_configuration_is_defensively_read_only() -> None:
    masses = np.asarray([2.0, 1.0])
    stiffnesses = np.asarray([20.0, 10.0])
    system = systems.ShearBuilding(masses, stiffnesses, damping_ratio=0.03)

    masses[:] = 99.0
    stiffnesses[:] = 99.0
    returned_masses = system.masses
    returned_stiffnesses = system.stiffnesses
    returned_masses[:] = 88.0
    returned_stiffnesses[:] = 88.0

    np.testing.assert_array_equal(system.masses, [2.0, 1.0])
    np.testing.assert_array_equal(system.stiffnesses, [20.0, 10.0])
    assert system.damping_ratio == 0.03
    for name, value in (
        ("masses", np.ones(2)),
        ("stiffnesses", np.ones(2)),
        ("damping_ratio", 0.5),
    ):
        with pytest.raises(AttributeError):
            setattr(system, name, value)


def test_single_simulation_contains_signal_and_physical_ground_truth() -> None:
    system = systems.ShearBuilding(
        masses=[1000.0, 900.0, 800.0],
        stiffnesses=[1.0e6, 8.0e5, 6.0e5],
    )
    sensor_list = [
        sensors.Accelerometer(
            position=index,
            noise=sensors.GaussianNoise(snr_db=30.0),
        )
        for index in range(3)
    ]
    time = np.arange(100, dtype=np.float64) / 100.0
    positions = np.arange(3, dtype=np.float64)
    result = _simulate(
        system=system,
        load=loads.WhiteNoise(position=0, rms=10.0),
        sensors=sensor_list,
        time=time,
        positions=positions,
        seed=5,
    )
    repeated = _simulate(
        system=system,
        load=loads.WhiteNoise(position=0, rms=10.0),
        sensors=sensor_list,
        time=time,
        positions=positions,
        seed=5,
    )

    assert result.signal.shape == (3, 100)
    assert result.displacement.shape == (3, 100)
    assert result.mass_matrix.shape == (3, 3)
    assert result.mode_shapes.shape == (3, 3)
    assert result.system_properties["type"] == "ShearBuilding"
    assert not np.array_equal(result.signal, result.clean_signal)
    np.testing.assert_array_equal(result.signal, repeated.signal)
    np.testing.assert_array_equal(result.time, time)
    np.testing.assert_array_equal(result.positions, positions)


def test_element_beam_reproduces_simply_supported_bending_frequency() -> None:
    beam = systems.Beam(
        length=5.0,
        young_modulus=210.0e9,
        density=7850.0,
        area=0.002,
        second_moment=6.6666667e-8,
        n_elements=30,
        n_modes=4,
    )
    analytical = (
        np.pi**2
        / (2.0 * np.pi * beam.length**2)
        * np.sqrt(beam.young_modulus * beam.second_moment / (beam.density * beam.area))
    )
    frequencies = beam.natural_frequencies

    assert frequencies[0] == pytest.approx(analytical, rel=2e-3)
    assert beam.modal_analysis([0.0, 2.5, 5.0]).mode_shapes.shape == (4, 3)


def test_beam_retains_small_positive_modes_when_requesting_high_modes() -> None:
    beam = systems.Beam(
        length=5.0,
        young_modulus=210.0e9,
        density=7850.0,
        area=0.002,
        second_moment=6.6666667e-8,
        n_elements=60,
        n_modes=100,
    )

    assert beam.natural_frequencies[0] > 0.0


def test_beam_configuration_is_read_only_after_construction() -> None:
    beam = systems.Beam(
        length=5.0,
        material="steel",
        section=("rectangular", 0.1, 0.02),
        n_elements=12,
        n_modes=4,
    )
    expected_config = beam.to_config()
    expected_frequencies = beam.natural_frequencies

    for name in (
        "length",
        "young_modulus",
        "density",
        "area",
        "second_moment",
        "material",
        "section",
        "damping_ratio",
        "n_elements",
        "n_modes",
        "stiffness_reductions",
    ):
        with pytest.raises(AttributeError, match="read-only"):
            setattr(beam, name, 0)

    assert beam.to_config() == expected_config
    np.testing.assert_array_equal(beam.natural_frequencies, expected_frequencies)


def test_local_stiffness_reduction_lowers_a_natural_frequency() -> None:
    healthy = systems.Beam(
        length=5.0,
        material="steel",
        section=("rectangular", 0.1, 0.02),
        n_elements=12,
        n_modes=4,
    )
    damaged = systems.Beam(
        length=5.0,
        material="steel",
        section=("rectangular", 0.1, 0.02),
        n_elements=12,
        n_modes=4,
        stiffness_reductions={2: 0.4},
    )

    assert damaged.natural_frequencies[0] < healthy.natural_frequencies[0]
    np.testing.assert_allclose(damaged.element_edges, np.linspace(0, 5, 13))
    assert damaged.stiffness_reductions == {2: 0.4}
    assert damaged.to_config()["stiffness_reductions"] == [
        {"element": 2, "start": 5 / 6, "end": 5 / 4, "reduction": 0.4}
    ]


@pytest.mark.parametrize(
    "load",
    [
        loads.WhiteNoise(position=2.5, rms=10.0),
        loads.Harmonic(position=2.5, amplitude=10.0, frequency=2.0),
        loads.Impulse(position=2.5, magnitude=1.0),
        loads.Chirp(
            position=2.5,
            amplitude=10.0,
            start_frequency=1.0,
            end_frequency=5.0,
        ),
        loads.MovingLoad(value=-500.0, speed=4.0),
        loads.TwoWheelLoad(
            front_load=-500.0,
            rear_load=-450.0,
            speed=4.0,
            wheel_spacing=1.0,
        ),
        loads.RunnerLoad(
            mass=75.0,
            speed=3.0,
            step_frequency=2.5,
            contact_duration=0.2,
        ),
    ],
)
def test_every_public_load_can_excite_a_beam(load: loads.Load) -> None:
    beam = systems.Beam(
        length=5.0,
        material="steel",
        section=("rectangular", 0.1, 0.02),
        n_elements=8,
        n_modes=3,
    )
    time = np.arange(50, dtype=np.float64) / 50.0
    positions = np.linspace(0.0, 5.0, 41)
    result = _simulate(
        system=beam,
        load=load,
        sensors=[sensors.Accelerometer(position=2.5)],
        time=time,
        positions=positions,
        seed=4,
    )

    assert result.signal.shape == (1, 50)
    assert result.force.shape == (3, 50)
    assert np.all(np.isfinite(result.signal))


@pytest.mark.parametrize(
    "operation",
    [
        lambda: systems.MDOFSystem(M=np.eye(2), C=np.eye(2)),
        lambda: systems.MDOFSystem().attach_mass(name="m1", mass=-1, stiffness=1),
        lambda: systems.Beam(
            length=1, material="unobtainium", section=("circular", 0.1)
        ),
        lambda: systems.Beam(
            length=1, material="steel", section=("triangle", 0.1, 0.1)
        ),
    ],
)
def test_public_systems_reject_invalid_definitions(operation: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        operation()  # type: ignore[operator]


@pytest.mark.parametrize(
    "operation",
    [
        lambda: systems.MDOFSystem(M=[[1, 0]], C=[[1, 0]], K=[[1, 0]]),
        lambda: systems.MDOFSystem(M=np.eye(2), C=np.eye(3), K=np.eye(2)),
        lambda: systems.MDOFSystem(M=[[1, 1], [0, 1]], C=np.eye(2), K=np.eye(2)),
        lambda: systems.MDOFSystem(M=[[0]], C=[[0]], K=[[1]]),
        lambda: systems.MDOFSystem(M=[[1]], C=[[0]], K=[[-1]]),
        lambda: systems.MDOFSystem(
            M=np.eye(2), C=np.eye(2), K=np.eye(2), labels=["one"]
        ),
        lambda: systems.ShearBuilding([1, 2], [1]),
        lambda: systems.ShearBuilding([1], [1], damping_ratio=-1),
    ],
)
def test_mdof_matrix_and_chain_validation(operation: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        operation()  # type: ignore[operator]


def test_mdof_runtime_validation() -> None:
    empty = systems.MDOFSystem()
    with pytest.raises(RuntimeError, match="attach"):
        empty.matrices()
    with pytest.raises(ValueError, match="previously attached"):
        empty.attach_mass(name="m2", mass=1, to="m1", stiffness=1)

    assembled = systems.MDOFSystem().attach_mass(name="m1", mass=1, stiffness=1)
    with pytest.raises(ValueError, match="unique"):
        assembled.attach_mass(name="m1", mass=1, stiffness=1)
    with pytest.raises(ValueError, match="finite"):
        assembled.attach_mass(name="m2", mass=np.nan, stiffness=1)

    direct = systems.MDOFSystem(M=[[1]], C=[[0]], K=[[2]])
    with pytest.raises(RuntimeError, match="matrix-defined"):
        direct.attach_mass(name="m2", mass=1, stiffness=1)
    with pytest.raises(ValueError, match="all DOF"):
        direct.modal_analysis([1])
    with pytest.raises(ValueError, match="outside"):
        direct.observation_vector(1)


@pytest.mark.parametrize(
    "operation",
    [
        lambda: systems.Beam(
            length=-1,
            young_modulus=1,
            density=1,
            area=1,
            second_moment=1,
        ),
        lambda: systems.Beam(length=1, material="steel"),
        lambda: systems.Beam(
            length=1,
            material="steel",
            section=("circular", 0.1),
            damping_ratio=-1,
        ),
        lambda: systems.Beam(
            length=1,
            material="steel",
            section=("circular", 0.1),
            n_elements=True,
        ),
        lambda: systems.Beam(
            length=1,
            material="steel",
            section=("circular", 0.1),
            n_elements=1,
        ),
        lambda: systems.Beam(
            length=1,
            material="steel",
            section=("circular", 0.1),
            n_elements=2,
            n_modes=5,
        ),
        lambda: systems.Beam(
            length=1,
            material="steel",
            section=("circular", 0.1),
            stiffness_reductions={20: 0.1},
        ),
        lambda: systems.Beam(
            length=1,
            material="steel",
            section=("circular", 0.1),
            stiffness_reductions={0: 1.0},
        ),
        lambda: systems.Beam(
            length=1,
            material="steel",
            section=("circular", 0.1),
            stiffness_reductions=[0.1],  # type: ignore[arg-type]
        ),
        lambda: systems.Beam(
            length=1,
            material="steel",
            section=("circular", 0.1),
            stiffness_reductions={True: 0.1},
        ),
    ],
)
def test_beam_definition_validation(operation: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        operation()  # type: ignore[operator]


def test_beam_runtime_validation_and_high_level_section() -> None:
    beam = systems.Beam(
        length=2,
        material="aluminium",
        section=("circular", 0.1),
        n_elements=4,
        n_modes=3,
    )
    assert beam.area == pytest.approx(np.pi * 0.1**2 / 4)
    np.testing.assert_allclose(beam.M, np.eye(3))
    with pytest.raises(ValueError, match="lie on"):
        beam.observation_vector(3)
    with pytest.raises(ValueError, match="non-empty"):
        beam.modal_analysis([])
