"""Analytical simply supported Euler-Bernoulli beam model."""

from __future__ import annotations

from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from dynaresp.simulation.solver import Response

FloatArray = NDArray[np.float64]


def _positive_float(name: str, value: float) -> float:
    converted = float(value)
    if not np.isfinite(converted) or converted <= 0.0:
        raise ValueError(f"{name} must be a finite positive value")
    return converted


class Beam:
    """A simply supported Euler-Bernoulli beam represented in modal space."""

    def __init__(
        self,
        length: float,
        young_modulus: float,
        density: float,
        area: float,
        second_moment: float,
        boundary: str = "simply_supported",
        damping: float = 0.0,
        n_modes: int = 4,
    ) -> None:
        if boundary != "simply_supported":
            raise ValueError("boundary must be 'simply_supported'")

        self._length = 1.0
        self._young_modulus = 1.0
        self._density = 1.0
        self._area = 1.0
        self._second_moment = 1.0
        self._damping_ratio = 0.0
        self._n_modes = 1
        self._boundary = boundary

        self.length = length
        self.young_modulus = young_modulus
        self.density = density
        self.area = area
        self.second_moment = second_moment
        self.damping_ratio = damping
        self.n_modes = n_modes

    @property
    def length(self) -> float:
        """Return the beam span."""
        return self._length

    @length.setter
    def length(self, value: float) -> None:
        self._length = _positive_float("length", value)

    @property
    def young_modulus(self) -> float:
        """Return Young's modulus."""
        return self._young_modulus

    @young_modulus.setter
    def young_modulus(self, value: float) -> None:
        self._young_modulus = _positive_float("young_modulus", value)

    @property
    def density(self) -> float:
        """Return the material density."""
        return self._density

    @density.setter
    def density(self, value: float) -> None:
        self._density = _positive_float("density", value)

    @property
    def area(self) -> float:
        """Return the cross-sectional area."""
        return self._area

    @area.setter
    def area(self, value: float) -> None:
        self._area = _positive_float("area", value)

    @property
    def second_moment(self) -> float:
        """Return the second moment of area."""
        return self._second_moment

    @second_moment.setter
    def second_moment(self, value: float) -> None:
        self._second_moment = _positive_float("second_moment", value)

    @property
    def boundary(self) -> str:
        """Return the supported boundary condition."""
        return self._boundary

    @property
    def damping_ratio(self) -> float:
        """Return the modal damping ratio."""
        return self._damping_ratio

    @damping_ratio.setter
    def damping_ratio(self, value: float) -> None:
        converted = float(value)
        if not np.isfinite(converted) or converted < 0.0:
            raise ValueError("damping must be a finite non-negative value")
        self._damping_ratio = converted

    @property
    def n_modes(self) -> int:
        """Return the number of retained modes."""
        return self._n_modes

    @n_modes.setter
    def n_modes(self, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError("n_modes must be a positive integer")
        self._n_modes = int(value)

    @property
    def ndof(self) -> int:
        """Return the current number of modal DOFs."""
        return self.n_modes

    @property
    def space_dimension(self) -> FloatArray:
        """Return the current modal coordinate vector."""
        return np.arange(self.ndof, dtype=np.float64)

    @property
    def mode_numbers(self) -> FloatArray:
        """Return one-based analytical mode numbers."""
        return np.arange(
            1,
            self.n_modes + 1,
            dtype=np.float64,
        )

    @property
    def wave_numbers(self) -> FloatArray:
        """Return the current modal wave numbers."""
        return self.mode_numbers * np.pi / self.length

    @property
    def natural_angular_frequencies(self) -> FloatArray:
        """Return the current natural angular frequencies."""
        bending_speed = float(
            np.sqrt(
                self.young_modulus * self.second_moment / (self.density * self.area)
            )
        )
        return self.wave_numbers**2 * bending_speed

    @property
    def natural_frequencies(self) -> FloatArray:
        """Return the current natural frequencies in hertz."""
        return self.natural_angular_frequencies / (2.0 * np.pi)

    @property
    def modal_mass(self) -> float:
        """Return the mass associated with each unnormalized sine mode."""
        return self.density * self.area * self.length / 2.0

    @property
    def mass(self) -> FloatArray:
        """Return the current modal mass matrix."""
        return self.modal_mass * np.eye(
            self.n_modes,
            dtype=np.float64,
        )

    @property
    def stiffness(self) -> FloatArray:
        """Return the current modal stiffness matrix."""
        return np.diag(self.modal_mass * self.natural_angular_frequencies**2)

    @property
    def damping(self) -> FloatArray:
        """Return the current modal damping matrix."""
        return np.diag(
            2.0
            * self.damping_ratio
            * self.modal_mass
            * self.natural_angular_frequencies
        )

    def mode_shapes(self, position: float | ArrayLike) -> FloatArray:
        """Evaluate every sine mode at one or more physical positions."""
        positions = np.asarray(position, dtype=np.float64)
        if positions.ndim > 1:
            raise ValueError("position must be a scalar or one-dimensional")
        if not np.all(np.isfinite(positions)):
            raise ValueError("position must contain finite values")
        if np.any((positions < 0.0) | (positions > self.length)):
            raise ValueError("position must be inside the beam span")

        shapes = np.sin(self.wave_numbers[:, np.newaxis] * positions.reshape(1, -1))
        if positions.ndim == 0:
            return shapes[:, 0]
        return shapes

    def excite(
        self,
        force: ArrayLike,
        time_dimension: ArrayLike,
        initial_displacement: ArrayLike | None = None,
        initial_velocity: ArrayLike | None = None,
        interpolate_force: bool = False,
    ) -> Response:
        """Apply a modal force history and return the beam response."""
        from dynaresp.simulation.solver import excite

        return excite(
            model=self,
            force=force,
            time_dimension=time_dimension,
            initial_displacement=initial_displacement,
            initial_velocity=initial_velocity,
            interpolate_force=interpolate_force,
        )
