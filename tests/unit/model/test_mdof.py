"""Tests for the matrix-defined MDOF model."""

import numpy as np
import pytest

from dynaresp import MDOF, MassesInSeries


def test_mdof_stores_the_system_matrices() -> None:
    mass = np.diag([2.0, 1.0])
    damping = np.array([[0.3, -0.1], [-0.1, 0.2]])
    stiffness = np.array([[30.0, -10.0], [-10.0, 10.0]])

    model = MDOF(
        mass=mass,
        damping=damping,
        stiffness=stiffness,
        labels=("lower", "upper"),
    )

    assert model.ndof == 2
    np.testing.assert_array_equal(model.space_dimension, np.array([0.0, 1.0]))
    np.testing.assert_array_equal(model.mass, mass)
    np.testing.assert_array_equal(model.damping, damping)
    np.testing.assert_array_equal(model.stiffness, stiffness)
    assert model.labels == ("lower", "upper")


def test_mdof_creates_default_labels() -> None:
    model = MDOF(
        mass=np.eye(2),
        damping=np.eye(2),
        stiffness=np.eye(2),
    )

    assert model.labels == ("dof_0", "dof_1")


def test_mdof_requires_compatible_square_matrices() -> None:
    with pytest.raises(ValueError, match="square"):
        MDOF(
            mass=np.ones((2, 3)),
            damping=np.eye(2),
            stiffness=np.eye(2),
        )

    with pytest.raises(ValueError, match="same shape"):
        MDOF(
            mass=np.eye(2),
            damping=np.eye(3),
            stiffness=np.eye(2),
        )

    with pytest.raises(ValueError, match="one label"):
        MDOF(
            mass=np.eye(2),
            damping=np.eye(2),
            stiffness=np.eye(2),
            labels=("only-one",),
        )


def test_mdof_requires_physically_consistent_modal_matrices() -> None:
    with pytest.raises(ValueError, match="symmetric"):
        MDOF(
            mass=np.eye(2),
            damping=np.zeros((2, 2)),
            stiffness=np.array([[2.0, 100.0], [1.0, 3.0]]),
        )

    with pytest.raises(ValueError, match="positive definite"):
        MDOF(
            mass=np.diag([1.0, 0.0]),
            damping=np.zeros((2, 2)),
            stiffness=np.eye(2),
        )

    with pytest.raises(ValueError, match="positive semidefinite"):
        MDOF(
            mass=np.eye(2),
            damping=np.zeros((2, 2)),
            stiffness=np.diag([1.0, -1.0]),
        )


def test_masses_in_series_assembles_the_matrices() -> None:
    model = MassesInSeries(
        mass=[2.0, 1.0],
        stiffness=[20.0, 10.0],
        damping=[0.2, 0.1],
        labels=("lower", "upper"),
    )

    np.testing.assert_array_equal(model.mass, np.diag([2.0, 1.0]))
    np.testing.assert_array_equal(
        model.stiffness,
        np.array([[30.0, -10.0], [-10.0, 10.0]]),
    )
    np.testing.assert_allclose(
        model.damping,
        np.array([[0.3, -0.1], [-0.1, 0.1]]),
    )
    assert model.labels == ("lower", "upper")


def test_masses_in_series_validates_the_lists() -> None:
    with pytest.raises(ValueError, match="same length"):
        MassesInSeries(
            mass=[2.0, 1.0],
            stiffness=[20.0],
            damping=[0.2, 0.1],
        )

    with pytest.raises(ValueError, match="positive"):
        MassesInSeries(
            mass=[2.0, 0.0],
            stiffness=[20.0, 10.0],
            damping=[0.2, 0.1],
        )

    with pytest.raises(ValueError, match="non-negative"):
        MassesInSeries(
            mass=[2.0, 1.0],
            stiffness=[20.0, 10.0],
            damping=[0.2, -0.1],
        )
