from __future__ import annotations

import numpy as np
import pytest

from dynaresp import loads, sensors, systems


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
    assert direct.modal_analysis().mode_shapes.shape == (2, 2)
    assert shear.parameter_shape("masses") == (2,)
    varied = shear.with_parameters({"damping_ratio": 0.05})
    assert varied.damping_ratio == 0.05
    np.testing.assert_allclose(varied.M, shear.M)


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
    result = system.simulate(
        load=loads.WhiteNoise(dof=0, rms=10.0),
        sensors=sensor_list,
        duration=1.0,
        sampling_rate=100.0,
        seed=5,
    )
    repeated = system.simulate(
        load=loads.WhiteNoise(dof=0, rms=10.0),
        sensors=sensor_list,
        duration=1.0,
        sampling_rate=100.0,
        seed=5,
    )

    assert result.signal.shape == (3, 100)
    assert result.displacement.shape == (3, 100)
    assert result.mass_matrix.shape == (3, 3)
    assert result.mode_shapes.shape == (3, 3)
    assert result.system_properties["type"] == "ShearBuilding"
    assert not np.array_equal(result.signal, result.clean_signal)
    np.testing.assert_array_equal(result.signal, repeated.signal)


@pytest.mark.parametrize(
    ("beam_type", "first_beta", "zero_modes"),
    [
        (systems.CantileverBeam, 1.875104, 0),
        (systems.SimplySupportedBeam, np.pi, 0),
        (systems.FixedFixedBeam, 4.730041, 0),
        (systems.FixedPinnedBeam, 3.926602, 0),
        (systems.FreeFreeBeam, 4.730041, 2),
    ],
)
def test_beam_boundaries_reproduce_first_analytical_bending_frequency(
    beam_type: type[systems.BeamSystem],
    first_beta: float,
    zero_modes: int,
) -> None:
    beam = beam_type(
        length=5.0,
        young_modulus=210.0e9,
        density=7850.0,
        area=0.002,
        second_moment=6.6666667e-8,
        n_elements=30,
        n_modes=4,
    )
    analytical = (
        first_beta**2
        / (2.0 * np.pi * beam.length**2)
        * np.sqrt(beam.young_modulus * beam.second_moment / (beam.density * beam.area))
    )
    frequencies = beam.natural_frequencies

    np.testing.assert_allclose(frequencies[:zero_modes], 0.0, atol=1e-4)
    assert frequencies[zero_modes] == pytest.approx(analytical, rel=2e-3)
    assert beam.modal_analysis([0.0, 2.5, 5.0]).mode_shapes.shape == (4, 3)


def test_local_beam_damage_lowers_a_natural_frequency() -> None:
    healthy = systems.CantileverBeam(
        length=5.0,
        material="steel",
        section=("rectangular", 0.1, 0.02),
        n_elements=12,
        n_modes=4,
    )
    damaged = healthy.with_parameters({"damage.position": 1.0, "damage.severity": 0.4})

    assert damaged.natural_frequencies[0] < healthy.natural_frequencies[0]
    assert damaged.to_config()["damage"] == {
        "position": 1.0,
        "severity": 0.4,
        "model": "single_element_stiffness_reduction",
    }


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
    beam = systems.SimplySupportedBeam(
        length=5.0,
        material="steel",
        section=("rectangular", 0.1, 0.02),
        n_elements=8,
        n_modes=3,
    )
    result = beam.simulate(
        load=load,
        sensors=[sensors.Accelerometer(position=2.5)],
        duration=1.0,
        sampling_rate=50.0,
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
        lambda: systems.CantileverBeam(
            length=1, material="unobtainium", section=("circular", 0.1)
        ),
        lambda: systems.CantileverBeam(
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


def test_mdof_runtime_validation_and_matrix_variation() -> None:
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
    with pytest.raises(ValueError, match="vary assembled"):
        assembled.with_parameters({"M": [[2.0]]})

    direct = systems.MDOFSystem(M=[[1]], C=[[0]], K=[[2]])
    with pytest.raises(RuntimeError, match="matrix-defined"):
        direct.attach_mass(name="m2", mass=1, stiffness=1)
    varied = direct.with_parameters({"K": [[3.0]]})
    np.testing.assert_allclose(varied.K, [[3.0]])
    with pytest.raises(KeyError, match="unknown"):
        direct.with_parameters({"mass": 2})
    with pytest.raises(KeyError, match="unknown"):
        direct.parameter_shape("mass")
    with pytest.raises(ValueError, match="all DOF"):
        direct.modal_analysis([1])
    with pytest.raises(ValueError, match="one row"):
        direct.project_load([0], np.ones((2, 3)))
    with pytest.raises(ValueError, match="outside"):
        direct.project_load([1], np.ones((1, 3)))
    with pytest.raises(ValueError, match="outside"):
        direct.observation_vector(1)


@pytest.mark.parametrize(
    "operation",
    [
        lambda: systems.CantileverBeam(
            length=-1,
            young_modulus=1,
            density=1,
            area=1,
            second_moment=1,
        ),
        lambda: systems.CantileverBeam(length=1, material="steel"),
        lambda: systems.CantileverBeam(
            length=1,
            material="steel",
            section=("circular", 0.1),
            damping_ratio=-1,
        ),
        lambda: systems.CantileverBeam(
            length=1,
            material="steel",
            section=("circular", 0.1),
            n_elements=True,
        ),
        lambda: systems.CantileverBeam(
            length=1,
            material="steel",
            section=("circular", 0.1),
            n_elements=1,
        ),
        lambda: systems.FixedFixedBeam(
            length=1,
            material="steel",
            section=("circular", 0.1),
            n_elements=2,
            n_modes=3,
        ),
        lambda: systems.CantileverBeam(
            length=1,
            material="steel",
            section=("circular", 0.1),
            damage=systems.Damage(position=None, severity=0.1),
        ),
        lambda: systems.CantileverBeam(
            length=1,
            material="steel",
            section=("circular", 0.1),
            damage=systems.Damage(position=2, severity=0.1),
        ),
    ],
)
def test_beam_definition_validation(operation: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        operation()  # type: ignore[operator]


def test_beam_runtime_validation_and_high_level_section() -> None:
    beam = systems.CantileverBeam(
        length=2,
        material="aluminium",
        section=("circular", 0.1),
        n_elements=4,
        n_modes=3,
    )
    assert beam.area == pytest.approx(np.pi * 0.1**2 / 4)
    assert beam.node_positions.shape == (5,)
    np.testing.assert_allclose(beam.M, np.eye(3))
    with pytest.raises(ValueError, match="lie on"):
        beam.observation_vector(3)
    with pytest.raises(ValueError, match="one row"):
        beam.project_load([1], np.ones((2, 3)))
    with pytest.raises(ValueError, match="finite"):
        beam.project_load([1], np.asarray([[1, np.nan]]))
    with pytest.raises(ValueError, match="non-empty"):
        beam.modal_analysis([])
    with pytest.raises(KeyError, match="unknown"):
        beam.parameter_shape("width")
    with pytest.raises(KeyError, match="unknown"):
        beam.with_parameters({"width": 1})
