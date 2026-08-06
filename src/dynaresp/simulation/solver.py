"""Linear structural simulation using scipy.signal.lsim."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import linalg, signal

from dynaresp.model import MDOF, Beam

FloatArray = NDArray[np.float64]


class Response:
    """Displacement, velocity, and acceleration histories."""

    def __init__(
        self,
        model: MDOF | Beam,
        time_dimension: FloatArray,
        displacement: FloatArray,
        velocity: FloatArray,
        acceleration: FloatArray,
        force: FloatArray,
    ) -> None:
        self.model = deepcopy(model)
        self.time_dimension = time_dimension.copy()
        self.displacement = displacement.copy()
        self.velocity = velocity.copy()
        self.acceleration = acceleration.copy()
        self.force = force.copy()

    def at_positions(
        self,
        position: ArrayLike,
        quantity: str = "displacement",
    ) -> FloatArray:
        """Reconstruct a modal beam response at physical positions."""
        if not isinstance(self.model, Beam):
            raise TypeError("at_positions is only available for a Beam response")

        if quantity == "displacement":
            modal_response = self.displacement
        elif quantity == "velocity":
            modal_response = self.velocity
        elif quantity == "acceleration":
            modal_response = self.acceleration
        else:
            raise ValueError("quantity must be displacement, velocity, or acceleration")

        positions = np.atleast_1d(np.asarray(position, dtype=np.float64))
        shapes = self.model.mode_shapes(positions)
        return shapes.T @ modal_response


def excite(
    model: MDOF | Beam,
    force: ArrayLike,
    time_dimension: ArrayLike,
    initial_displacement: ArrayLike | None = None,
    initial_velocity: ArrayLike | None = None,
    interpolate_force: bool = False,
) -> Response:
    """Apply a force history to a linear MDOF or modal beam model."""
    times = np.asarray(time_dimension, dtype=np.float64)
    forces = np.asarray(force, dtype=np.float64)

    if times.ndim != 1 or times.size < 2:
        raise ValueError("time_dimension must be one-dimensional with two values")
    if not np.all(np.isfinite(times)):
        raise ValueError("time_dimension must contain finite values")
    if times[0] < 0.0:
        raise ValueError("time_dimension must be non-negative")

    time_steps = np.diff(times)
    if np.any(time_steps <= 0.0):
        raise ValueError("time_dimension must be strictly increasing")
    if not np.allclose(time_steps, time_steps[0]):
        raise ValueError("time_dimension must be equally spaced")
    if forces.shape != (model.ndof, times.size):
        raise ValueError("force must have shape (model.ndof, len(time_dimension))")
    if not np.all(np.isfinite(forces)):
        raise ValueError("force must contain finite values")

    if initial_displacement is None:
        displacement_0 = np.zeros(model.ndof, dtype=np.float64)
    else:
        displacement_0 = np.asarray(initial_displacement, dtype=np.float64)
        if displacement_0.shape != (model.ndof,):
            raise ValueError("initial_displacement must contain model.ndof values")
        if not np.all(np.isfinite(displacement_0)):
            raise ValueError("initial_displacement must contain finite values")

    if initial_velocity is None:
        velocity_0 = np.zeros(model.ndof, dtype=np.float64)
    else:
        velocity_0 = np.asarray(initial_velocity, dtype=np.float64)
        if velocity_0.shape != (model.ndof,):
            raise ValueError("initial_velocity must contain model.ndof values")
        if not np.all(np.isfinite(velocity_0)):
            raise ValueError("initial_velocity must contain finite values")

    identity = np.eye(model.ndof, dtype=np.float64)
    zeros = np.zeros((model.ndof, model.ndof), dtype=np.float64)

    mass_inverse_stiffness = linalg.solve(model.mass, model.stiffness)
    mass_inverse_damping = linalg.solve(model.mass, model.damping)
    mass_inverse = linalg.solve(model.mass, identity)

    state_matrix = np.block(
        [
            [zeros, identity],
            [-mass_inverse_stiffness, -mass_inverse_damping],
        ]
    )
    input_matrix = np.vstack([zeros, mass_inverse])
    displacement_output = np.hstack([identity, zeros])
    velocity_output = np.hstack([zeros, identity])
    acceleration_output = np.hstack([-mass_inverse_stiffness, -mass_inverse_damping])
    output_matrix = np.vstack(
        [
            displacement_output,
            velocity_output,
            acceleration_output,
        ]
    )
    direct_matrix = np.vstack([zeros, zeros, mass_inverse])
    initial_state = np.concatenate([displacement_0, velocity_0])

    system = signal.StateSpace(
        state_matrix,
        input_matrix,
        output_matrix,
        direct_matrix,
    )
    simulation_times = times - times[0]
    _, output_history, _ = signal.lsim(
        system,
        U=forces.T,
        T=simulation_times,
        X0=initial_state,
        interp=interpolate_force,
    )

    outputs = np.asarray(output_history, dtype=np.float64)
    displacement = outputs[:, : model.ndof].T
    velocity = outputs[:, model.ndof : 2 * model.ndof].T
    acceleration = outputs[:, 2 * model.ndof :].T

    return Response(
        model=model,
        time_dimension=times,
        displacement=displacement,
        velocity=velocity,
        acceleration=acceleration,
        force=forces,
    )
