"""Tests for discrete force-history matrices."""

import numpy as np
import pytest

from dynaresp import (
    chirp_force,
    constant_force,
    gaussian_pulse_force,
    harmonic_force,
    pulse_force,
    step_force,
    tabulated_force,
    white_noise_force,
)


def test_constant_force_returns_space_by_time() -> None:
    result = constant_force(
        time_dimension=np.array([0.0, 1.0]),
        space_dimension=np.arange(3),
        dof=1,
        amplitude=5.0,
    )

    expected = np.array(
        [
            [0.0, 0.0],
            [5.0, 5.0],
            [0.0, 0.0],
        ]
    )
    np.testing.assert_array_equal(result, expected)


def test_step_force_switches_on_at_its_start_time() -> None:
    result = step_force(
        time_dimension=np.array([0.5, 1.0]),
        space_dimension=np.arange(2),
        dof=0,
        amplitude=3.0,
        start_time=1.0,
    )

    np.testing.assert_array_equal(result, np.array([[0.0, 3.0], [0.0, 0.0]]))


def test_pulse_force_is_active_only_inside_its_interval() -> None:
    result = pulse_force(
        time_dimension=np.array([0.5, 1.0]),
        space_dimension=np.arange(2),
        dof=1,
        amplitude=4.0,
        start_time=0.0,
        duration=1.0,
    )

    np.testing.assert_array_equal(result, np.array([[0.0, 0.0], [4.0, 0.0]]))

    with pytest.raises(ValueError, match="positive"):
        pulse_force(
            np.array([0.0]),
            space_dimension=np.arange(2),
            dof=0,
            amplitude=1.0,
            start_time=0.0,
            duration=0.0,
        )


def test_gaussian_pulse_reaches_its_amplitude_at_the_center() -> None:
    result = gaussian_pulse_force(
        time_dimension=np.array([2.0]),
        space_dimension=np.arange(2),
        dof=0,
        amplitude=12.0,
        center_time=2.0,
        standard_deviation=0.25,
    )

    np.testing.assert_allclose(result, np.array([[12.0], [0.0]]))

    with pytest.raises(ValueError, match="positive"):
        gaussian_pulse_force(
            np.array([0.0]),
            space_dimension=np.arange(2),
            dof=0,
            amplitude=1.0,
            center_time=0.0,
            standard_deviation=0.0,
        )


def test_harmonic_force_uses_frequency_in_hertz() -> None:
    result = harmonic_force(
        time_dimension=np.array([0.0, 0.25]),
        space_dimension=np.arange(3),
        dof=2,
        amplitude=2.0,
        frequency=1.0,
    )

    expected = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 2.0],
        ]
    )
    np.testing.assert_allclose(result, expected)


def test_chirp_force_has_a_finite_time_window() -> None:
    result = chirp_force(
        time_dimension=np.array([0.5, 1.0, 3.0]),
        space_dimension=np.arange(2),
        dof=0,
        amplitude=5.0,
        start_frequency=1.0,
        end_frequency=4.0,
        duration=2.0,
        start_time=1.0,
        phase=np.pi / 2.0,
    )

    np.testing.assert_allclose(
        result,
        np.array([[0.0, 5.0, 0.0], [0.0, 0.0, 0.0]]),
    )

    with pytest.raises(ValueError, match="positive"):
        chirp_force(
            np.array([0.0]),
            space_dimension=np.arange(2),
            dof=0,
            amplitude=1.0,
            start_frequency=1.0,
            end_frequency=2.0,
            duration=0.0,
        )


def test_white_noise_force_returns_one_sample_per_time() -> None:
    time_dimension = np.array([0.0, 0.1])
    first = white_noise_force(
        time_dimension,
        space_dimension=np.arange(2),
        dof=1,
        generator=np.random.default_rng(42),
        standard_deviation=2.0,
        mean=1.0,
    )
    second = white_noise_force(
        time_dimension,
        space_dimension=np.arange(2),
        dof=1,
        generator=np.random.default_rng(42),
        standard_deviation=2.0,
        mean=1.0,
    )

    assert first.shape == (2, 2)
    np.testing.assert_array_equal(first, second)

    with pytest.raises(ValueError, match="non-negative"):
        white_noise_force(
            time_dimension,
            space_dimension=np.arange(2),
            dof=0,
            generator=np.random.default_rng(0),
            standard_deviation=-1.0,
        )


def test_tabulated_force_interpolates_and_is_zero_outside() -> None:
    result = tabulated_force(
        time_dimension=np.array([0.5, 2.0]),
        space_dimension=np.arange(2),
        dof=1,
        sample_time=np.array([0.0, 1.0]),
        sample_values=np.array([0.0, 10.0]),
    )

    np.testing.assert_array_equal(result, np.array([[0.0, 0.0], [5.0, 0.0]]))

    with pytest.raises(ValueError, match="strictly increasing"):
        tabulated_force(
            time_dimension=np.array([0.5]),
            space_dimension=np.arange(1),
            dof=0,
            sample_time=np.array([1.0, 0.0]),
            sample_values=np.array([10.0, 0.0]),
        )


def test_time_dimension_must_be_one_dimensional() -> None:
    invalid_time = np.ones((1, 2))

    with pytest.raises(ValueError, match="one-dimensional"):
        chirp_force(
            invalid_time,
            space_dimension=np.arange(2),
            dof=0,
            amplitude=1.0,
            start_frequency=1.0,
            end_frequency=2.0,
            duration=1.0,
        )

    with pytest.raises(ValueError, match="one-dimensional"):
        white_noise_force(
            invalid_time,
            space_dimension=np.arange(2),
            dof=0,
            generator=np.random.default_rng(0),
            standard_deviation=1.0,
        )
