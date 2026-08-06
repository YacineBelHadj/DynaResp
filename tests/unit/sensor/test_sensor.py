"""Tests for position-based response sensors."""

import numpy as np
import pytest

from dynaresp import MDOF, Beam, Sensor


def test_sensor_measures_an_mdof_dof() -> None:
    model = MDOF(
        mass=np.eye(2),
        damping=np.zeros((2, 2)),
        stiffness=np.eye(2),
    )
    response = model.excite(
        np.zeros((2, 2)),
        np.array([0.0, 0.1]),
        initial_displacement=[1.0, 0.0],
    )
    sensor = Sensor("dis", location=0)

    measurement = sensor.measure(response)

    np.testing.assert_array_equal(measurement, response.displacement[0])


def test_sensor_measures_a_beam_position() -> None:
    beam = Beam(
        length=10.0,
        young_modulus=200.0e9,
        density=7_850.0,
        area=0.01,
        second_moment=1.0e-6,
        n_modes=2,
    )
    response = beam.excite(
        np.zeros((2, 2)),
        np.array([0.0, 0.01]),
        initial_displacement=[1.0, 0.0],
    )
    sensor = Sensor("acc", location=5.0)

    measurement = sensor.measure(response)

    np.testing.assert_allclose(
        measurement,
        response.at_positions([5.0], quantity="acceleration")[0],
    )


def test_sensor_only_accepts_response_quantities() -> None:
    with pytest.raises(ValueError, match="acc, vel, or dis"):
        Sensor("mode_shape", location=0.0)


def test_sensor_rejects_locations_outside_the_response_model() -> None:
    model = MDOF(
        mass=np.eye(2),
        damping=np.zeros((2, 2)),
        stiffness=np.eye(2),
    )
    response = model.excite(np.zeros((2, 2)), np.array([0.0, 0.1]))

    with pytest.raises(ValueError, match="integer"):
        Sensor("dis", location=0.9).measure(response)
    with pytest.raises(ValueError, match="outside"):
        Sensor("dis", location=-1).measure(response)

    beam = Beam(
        length=10.0,
        young_modulus=200.0e9,
        density=7_850.0,
        area=0.01,
        second_moment=1.0e-6,
        n_modes=1,
    )
    beam_response = beam.excite(np.zeros((1, 2)), np.array([0.0, 0.1]))
    with pytest.raises(ValueError, match="beam span"):
        Sensor("dis", location=11.0).measure(beam_response)
