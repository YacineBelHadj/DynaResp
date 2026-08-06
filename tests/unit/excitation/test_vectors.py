"""Tests for combined, distributed, and moving force-history matrices."""

import numpy as np
import pytest

from dynaresp import (
    combine_forces,
    distributed_force,
    force_matrix,
    harmonic_distributed_load,
    moving_distributed_load,
    moving_force,
    point_force,
    uniform_load,
)


def test_force_matrix_places_a_history_at_one_dof() -> None:
    result = force_matrix(
        space_dimension=np.arange(3),
        dof=1,
        values=np.array([10.0, 20.0]),
    )

    expected = np.array(
        [
            [0.0, 0.0],
            [10.0, 20.0],
            [0.0, 0.0],
        ]
    )
    np.testing.assert_array_equal(result, expected)

    with pytest.raises(ValueError, match="at least one"):
        force_matrix(np.array([]), 0, np.array([10.0]))
    with pytest.raises(ValueError, match="inside"):
        force_matrix(np.arange(3), -1, np.array([10.0]))
    with pytest.raises(ValueError, match="one-dimensional"):
        force_matrix(np.arange(3), 1, np.ones((1, 2)))


def test_combine_forces_adds_matrices() -> None:
    result = combine_forces(
        np.array([[1.0, 2.0], [0.0, 0.0]]),
        np.array([[0.0, 0.0], [3.0, 4.0]]),
    )

    np.testing.assert_array_equal(result, np.array([[1.0, 2.0], [3.0, 4.0]]))

    with pytest.raises(ValueError, match="at least one"):
        combine_forces()


def test_distributed_force_is_evaluated_over_space_and_time() -> None:
    result = distributed_force(
        time_dimension=np.array([1.0, 2.0]),
        space_dimension=np.arange(3),
        function=lambda x, time: x * time,
    )

    expected = np.array(
        [
            [0.0, 0.0],
            [1.0, 2.0],
            [2.0, 4.0],
        ]
    )
    np.testing.assert_array_equal(result, expected)

    with pytest.raises(ValueError, match="one-dimensional"):
        distributed_force(
            np.array([0.0]),
            space_dimension=np.ones((1, 2)),
            function=lambda x, time: x,
        )

    with pytest.raises(ValueError, match="space-by-time"):
        distributed_force(
            np.array([0.0, 1.0]),
            space_dimension=np.arange(3),
            function=lambda x, time: np.ones(3),
        )


def test_uniform_load_covers_space_and_time() -> None:
    result = uniform_load(
        time_dimension=np.array([0.0, 1.0]),
        space_dimension=np.arange(3),
        amplitude=3.0,
    )

    np.testing.assert_array_equal(result, np.full((3, 2), 3.0))


def test_harmonic_distributed_load_has_a_spatial_profile() -> None:
    result = harmonic_distributed_load(
        time_dimension=np.array([0.25, 0.5]),
        space_dimension=np.array([0.0, 0.5, 1.0]),
        amplitude=10.0,
        frequency=1.0,
        spatial_profile=lambda x: x,
    )

    expected = np.array(
        [
            [0.0, 0.0],
            [5.0, 0.0],
            [10.0, 0.0],
        ]
    )
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_moving_distributed_load_moves_over_space_and_time() -> None:
    result = moving_distributed_load(
        time_dimension=np.array([0.0, 1.0, 2.0]),
        space_dimension=np.arange(3),
        amplitude=8.0,
        width=0.5,
        speed=1.0,
    )

    np.testing.assert_array_equal(result, 8.0 * np.eye(3))

    with pytest.raises(ValueError, match="positive"):
        moving_distributed_load(
            np.array([0.0]),
            space_dimension=np.arange(1),
            amplitude=1.0,
            width=0.0,
            speed=1.0,
        )


def test_point_force_repeats_over_the_time_dimension() -> None:
    mode_shapes = lambda position: np.array(
        [
            np.sin(np.pi * position / 10.0),
            np.sin(2.0 * np.pi * position / 10.0),
        ]
    )

    result = point_force(
        time_dimension=np.array([0.0, 1.0]),
        space_dimension=np.arange(2),
        mode_shapes=mode_shapes,
        position=5.0,
        amplitude=100.0,
    )

    np.testing.assert_allclose(
        result,
        np.array([[100.0, 100.0], [0.0, 0.0]]),
        atol=1e-12,
    )

    with pytest.raises(ValueError, match="space_dimension"):
        point_force(
            np.array([0.0]),
            space_dimension=np.arange(3),
            mode_shapes=mode_shapes,
            position=5.0,
            amplitude=100.0,
        )


def test_moving_force_computes_one_position_per_time() -> None:
    result = moving_force(
        time_dimension=np.array([1.0, 3.0]),
        space_dimension=np.arange(2),
        mode_shapes=lambda position: np.full(2, position),
        length=10.0,
        amplitude=5.0,
        speed=5.0,
    )

    np.testing.assert_array_equal(result, np.array([[25.0, 0.0], [25.0, 0.0]]))


def test_distributed_load_dimensions_are_validated() -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        distributed_force(
            np.ones((1, 2)),
            space_dimension=np.arange(2),
            function=lambda x, time: x * time,
        )

    with pytest.raises(ValueError, match="one-dimensional"):
        uniform_load(np.ones((1, 2)), space_dimension=np.arange(2), amplitude=1.0)

    with pytest.raises(ValueError, match="at least one"):
        uniform_load(np.array([0.0]), space_dimension=np.array([]), amplitude=1.0)


def test_harmonic_distributed_load_dimensions_are_validated() -> None:
    uniform = harmonic_distributed_load(
        np.array([0.25]),
        space_dimension=np.arange(2),
        amplitude=2.0,
        frequency=1.0,
    )
    np.testing.assert_allclose(uniform, np.array([[2.0], [2.0]]))

    with pytest.raises(ValueError, match="one-dimensional"):
        harmonic_distributed_load(
            np.array([0.0]),
            space_dimension=np.ones((1, 2)),
            amplitude=1.0,
            frequency=1.0,
        )

    with pytest.raises(ValueError, match="spatial_profile"):
        harmonic_distributed_load(
            np.array([0.0]),
            space_dimension=np.arange(2),
            amplitude=1.0,
            frequency=1.0,
            spatial_profile=lambda x: np.ones(1),
        )


def test_moving_load_dimensions_are_validated() -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        moving_distributed_load(
            np.array([0.0]),
            space_dimension=np.ones((1, 2)),
            amplitude=1.0,
            width=1.0,
            speed=1.0,
        )

    with pytest.raises(ValueError, match="at least one"):
        moving_force(
            np.array([0.0]),
            space_dimension=np.array([]),
            mode_shapes=lambda position: np.ones(1),
            length=1.0,
            amplitude=1.0,
            speed=1.0,
        )

    with pytest.raises(ValueError, match="positive"):
        moving_force(
            np.array([0.0]),
            space_dimension=np.arange(1),
            mode_shapes=lambda position: np.ones(1),
            length=0.0,
            amplitude=1.0,
            speed=1.0,
        )

    with pytest.raises(ValueError, match="space_dimension"):
        moving_force(
            np.array([0.0]),
            space_dimension=np.arange(2),
            mode_shapes=lambda position: np.ones(1),
            length=1.0,
            amplitude=1.0,
            speed=1.0,
        )
