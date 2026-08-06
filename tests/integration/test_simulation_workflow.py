"""End-to-end tests for MDOF and beam simulation."""

import numpy as np
import pytest

from dynaresp import MDOF, Beam, step_force


def test_excite_mdof_free_vibration() -> None:
    model = MDOF(
        mass=[[1.0]],
        damping=[[0.0]],
        stiffness=[[4.0]],
    )
    time_dimension = np.linspace(0.0, 2.0, 201)
    force = np.zeros((1, time_dimension.size))

    response = model.excite(
        force,
        time_dimension,
        initial_displacement=[1.0],
    )

    expected_displacement = np.cos(2.0 * time_dimension)
    expected_velocity = -2.0 * np.sin(2.0 * time_dimension)
    expected_acceleration = -4.0 * np.cos(2.0 * time_dimension)

    np.testing.assert_allclose(
        response.displacement[0],
        expected_displacement,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        response.velocity[0],
        expected_velocity,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        response.acceleration[0],
        expected_acceleration,
        atol=1e-10,
    )
    assert response.displacement.shape == (1, time_dimension.size)


def test_excite_beam_and_reconstruct_at_positions() -> None:
    beam = Beam(
        length=10.0,
        young_modulus=200.0e9,
        density=7_850.0,
        area=0.01,
        second_moment=1.0e-6,
        damping=0.0,
        n_modes=2,
    )
    time_dimension = np.linspace(0.0, 0.1, 11)
    modal_force = np.zeros((beam.ndof, time_dimension.size))

    response = beam.excite(
        modal_force,
        time_dimension,
        initial_displacement=[1.0, 0.0],
    )
    physical_displacement = response.at_positions(
        [0.0, 5.0, 10.0],
        quantity="displacement",
    )
    physical_velocity = response.at_positions([5.0], quantity="velocity")
    physical_acceleration = response.at_positions([5.0], quantity="acceleration")

    assert response.displacement.shape == (beam.ndof, time_dimension.size)
    assert physical_displacement.shape == (3, time_dimension.size)
    assert physical_velocity.shape == (1, time_dimension.size)
    assert physical_acceleration.shape == (1, time_dimension.size)
    np.testing.assert_allclose(
        physical_displacement[:, 0],
        np.array([0.0, 1.0, 0.0]),
        atol=1e-12,
    )

    beam.n_modes = 3
    assert response.model.n_modes == 2
    assert response.at_positions([5.0]).shape == (1, time_dimension.size)


def test_excite_validates_force_and_time_dimensions() -> None:
    model = MDOF(
        mass=np.eye(2),
        damping=np.eye(2),
        stiffness=np.eye(2),
    )

    with pytest.raises(ValueError, match="force"):
        model.excite(
            np.zeros((1, 3)),
            np.array([0.0, 0.1, 0.2]),
        )

    with pytest.raises(ValueError, match="equally spaced"):
        model.excite(
            np.zeros((2, 3)),
            np.array([0.0, 0.1, 0.25]),
        )

    with pytest.raises(ValueError, match="two values"):
        model.excite(np.zeros((2, 1)), np.array([0.0]))

    with pytest.raises(ValueError, match="non-negative"):
        model.excite(np.zeros((2, 2)), np.array([-0.1, 0.0]))

    with pytest.raises(ValueError, match="strictly increasing"):
        model.excite(np.zeros((2, 3)), np.array([0.0, 0.1, 0.1]))

    with pytest.raises(ValueError, match="initial_displacement"):
        model.excite(
            np.zeros((2, 2)),
            np.array([0.0, 0.1]),
            initial_displacement=[0.0],
        )

    with pytest.raises(ValueError, match="initial_velocity"):
        model.excite(
            np.zeros((2, 2)),
            np.array([0.0, 0.1]),
            initial_velocity=[0.0],
        )


def test_response_position_reconstruction_requires_a_beam() -> None:
    model = MDOF(
        mass=[[1.0]],
        damping=[[0.0]],
        stiffness=[[1.0]],
    )
    time_dimension = np.array([0.0, 0.1])
    response = model.excite(np.zeros((1, 2)), time_dimension)

    with pytest.raises(TypeError, match="Beam"):
        response.at_positions([0.0])

    with pytest.raises(ValueError, match="quantity"):
        beam = Beam(
            length=1.0,
            young_modulus=1.0,
            density=1.0,
            area=1.0,
            second_moment=1.0,
            n_modes=1,
        )
        beam_response = beam.excite(np.zeros((1, 2)), time_dimension)
        beam_response.at_positions([0.5], quantity="force")


def test_initial_conditions_start_at_the_first_supplied_time() -> None:
    model = MDOF(
        mass=[[1.0]],
        damping=[[0.0]],
        stiffness=[[1.0]],
    )
    response = model.excite(
        np.zeros((1, 2)),
        np.array([10.0, 10.1]),
        initial_displacement=[1.0],
    )

    assert response.displacement[0, 0] == pytest.approx(1.0)
    np.testing.assert_array_equal(response.time_dimension, [10.0, 10.1])


def test_discontinuous_forces_use_zero_order_hold_by_default() -> None:
    model = MDOF(
        mass=[[1.0]],
        damping=[[0.0]],
        stiffness=[[1.0]],
    )
    times = np.array([0.0, 0.5, 1.0, 1.5])
    force = step_force(
        times,
        space_dimension=model.space_dimension,
        dof=0,
        amplitude=1.0,
        start_time=1.0,
    )

    response = model.excite(force, times)

    assert response.displacement[0, 2] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("keyword", "value", "message"),
    [
        ("time_dimension", np.array([0.0, np.nan]), "finite values"),
        ("force", np.array([[0.0, np.nan]]), "force must contain"),
        ("initial_displacement", [np.nan], "initial_displacement"),
        ("initial_velocity", [np.nan], "initial_velocity"),
    ],
)
def test_excite_rejects_non_finite_values(
    keyword: str,
    value: object,
    message: str,
) -> None:
    model = MDOF(
        mass=[[1.0]],
        damping=[[0.0]],
        stiffness=[[1.0]],
    )
    arguments = {
        "force": np.zeros((1, 2)),
        "time_dimension": np.array([0.0, 0.1]),
    }
    arguments[keyword] = value

    with pytest.raises(ValueError, match=message):
        model.excite(**arguments)
