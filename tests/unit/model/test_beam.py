"""Tests for the analytical Euler-Bernoulli beam model."""

import numpy as np
import pytest

from dynaresp import Beam


def test_beam_builds_modal_system_matrices() -> None:
    beam = Beam(
        length=10.0,
        young_modulus=200.0e9,
        density=7_850.0,
        area=0.01,
        second_moment=1.0e-6,
        boundary="simply_supported",
        damping=0.02,
        n_modes=2,
    )

    mode_numbers = np.array([1.0, 2.0])
    expected_omega = (mode_numbers * np.pi / beam.length) ** 2 * np.sqrt(
        beam.young_modulus * beam.second_moment / (beam.density * beam.area)
    )
    modal_mass = beam.density * beam.area * beam.length / 2.0

    assert beam.ndof == 2
    np.testing.assert_array_equal(beam.space_dimension, np.array([0.0, 1.0]))
    np.testing.assert_allclose(beam.natural_angular_frequencies, expected_omega)
    np.testing.assert_allclose(
        beam.natural_frequencies,
        expected_omega / (2.0 * np.pi),
    )
    np.testing.assert_allclose(beam.mass, modal_mass * np.eye(2))
    np.testing.assert_allclose(
        beam.stiffness,
        np.diag(modal_mass * expected_omega**2),
    )
    np.testing.assert_allclose(
        beam.damping,
        np.diag(2.0 * beam.damping_ratio * modal_mass * expected_omega),
    )


def test_beam_evaluates_mode_shapes_at_physical_positions() -> None:
    beam = Beam(
        length=10.0,
        young_modulus=200.0e9,
        density=7_850.0,
        area=0.01,
        second_moment=1.0e-6,
        n_modes=2,
    )

    np.testing.assert_allclose(
        beam.mode_shapes(5.0),
        np.array([1.0, 0.0]),
        atol=1e-12,
    )
    assert beam.mode_shapes(np.array([0.0, 5.0, 10.0])).shape == (2, 3)


def test_beam_validates_its_physical_parameters() -> None:
    with pytest.raises(ValueError, match="positive"):
        Beam(
            length=0.0,
            young_modulus=200.0e9,
            density=7_850.0,
            area=0.01,
            second_moment=1.0e-6,
        )

    with pytest.raises(ValueError, match="simply_supported"):
        Beam(
            length=10.0,
            young_modulus=200.0e9,
            density=7_850.0,
            area=0.01,
            second_moment=1.0e-6,
            boundary="cantilever",
        )


def test_beam_derived_properties_follow_mutations() -> None:
    beam = Beam(
        length=10.0,
        young_modulus=200.0e9,
        density=7_850.0,
        area=0.01,
        second_moment=1.0e-6,
        damping=0.02,
        n_modes=2,
    )
    original_mass = beam.mass.copy()
    original_frequencies = beam.natural_frequencies.copy()

    beam.density = 7_000.0
    beam.young_modulus = 100.0e9
    beam.n_modes = 3

    assert beam.ndof == 3
    assert beam.modal_mass == 350.0
    np.testing.assert_array_equal(beam.space_dimension, np.arange(3))
    assert beam.mass.shape == (3, 3)
    assert beam.stiffness.shape == (3, 3)
    assert beam.damping.shape == (3, 3)
    assert not np.array_equal(beam.mass[:2, :2], original_mass)
    assert not np.array_equal(
        beam.natural_frequencies[:2],
        original_frequencies,
    )


def test_beam_mutations_and_positions_remain_validated() -> None:
    beam = Beam(
        length=10.0,
        young_modulus=200.0e9,
        density=7_850.0,
        area=0.01,
        second_moment=1.0e-6,
        n_modes=2,
    )

    with pytest.raises(ValueError, match="length"):
        beam.length = -10.0
    with pytest.raises(ValueError, match="positive integer"):
        beam.n_modes = 2.5  # type: ignore[assignment]
    with pytest.raises(ValueError, match="beam span"):
        beam.mode_shapes(10.1)
