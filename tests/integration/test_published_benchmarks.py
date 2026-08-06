"""Reproductions of published structural-dynamics benchmarks.

Sources:
- https://ocw.mit.edu/courses/2-003sc-engineering-dynamics-fall-2011/resources/9cpa6wg6mro/
- https://repository.gatech.edu/entities/publication/7b233795-3014-42f6-9563-eaed6a2671de
"""

import numpy as np

from dynaresp import Beam, MassesInSeries


def test_mit_two_dof_free_vibration_benchmark() -> None:
    """Reproduce MIT OCW's equal-mass, equal-stiffness two-DOF example."""
    model = MassesInSeries(
        mass=[1.0, 1.0],
        stiffness=[10.0, 10.0],
        damping=[0.0, 0.0],
    )
    expected_angular_frequencies = np.sqrt(
        10.0
        * np.array(
            [
                (3.0 - np.sqrt(5.0)) / 2.0,
                (3.0 + np.sqrt(5.0)) / 2.0,
            ]
        )
    )
    first_mode = np.array([(np.sqrt(5.0) - 1.0) / 2.0, 1.0])

    np.testing.assert_allclose(
        model.natural_angular_frequencies,
        expected_angular_frequencies,
        rtol=1e-14,
    )
    np.testing.assert_allclose(
        model.mode_shapes[0, 0] / model.mode_shapes[0, 1],
        first_mode[0],
        rtol=1e-14,
    )

    time = np.linspace(0.0, 4.0 * np.pi / expected_angular_frequencies[0], 1001)
    response = model.excite(
        np.zeros((2, time.size)),
        time,
        initial_displacement=first_mode,
    )
    expected_displacement = first_mode[:, np.newaxis] * np.cos(
        expected_angular_frequencies[0] * time
    )
    np.testing.assert_allclose(response.displacement, expected_displacement, atol=3e-14)


def test_georgia_tech_simply_supported_beam_benchmark() -> None:
    """Reproduce the undamaged analytical Euler-Bernoulli column in Table 3."""
    width = 0.1
    height = 0.2
    model = Beam(
        length=3.0,
        young_modulus=62.1e9,
        density=2700.0,
        area=width * height,
        second_moment=width * height**3 / 12.0,
        n_modes=7,
    )
    published_frequencies = np.array(
        [48.33, 193.30, 434.93, 773.22, 1208.4, 1739.7, 2368.0]
    )

    # The publication rounds its values, so allow its largest rounding discrepancy.
    np.testing.assert_allclose(
        model.natural_frequencies,
        published_frequencies,
        rtol=2.1e-4,
    )
