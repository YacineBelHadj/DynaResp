"""Matrix-defined multi-degree-of-freedom model."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import linalg

if TYPE_CHECKING:
    from dynaresp.simulation.solver import Response

FloatArray = NDArray[np.float64]


class MDOF:
    """A structural model defined directly by M, C, and K matrices."""

    def __init__(
        self,
        mass: ArrayLike,
        damping: ArrayLike,
        stiffness: ArrayLike,
        labels: Sequence[str] | None = None,
    ) -> None:
        mass_matrix = np.asarray(mass, dtype=np.float64)
        damping_matrix = np.asarray(damping, dtype=np.float64)
        stiffness_matrix = np.asarray(stiffness, dtype=np.float64)

        if (
            mass_matrix.ndim != 2
            or mass_matrix.shape[0] != mass_matrix.shape[1]
            or mass_matrix.shape[0] == 0
        ):
            raise ValueError("mass must be a non-empty square matrix")
        if (
            damping_matrix.shape != mass_matrix.shape
            or stiffness_matrix.shape != mass_matrix.shape
        ):
            raise ValueError("mass, damping, and stiffness must have the same shape")
        if not all(
            np.all(np.isfinite(matrix))
            for matrix in (mass_matrix, damping_matrix, stiffness_matrix)
        ):
            raise ValueError("mass, damping, and stiffness must contain finite values")
        if not np.allclose(mass_matrix, mass_matrix.T, rtol=1e-10, atol=1e-12):
            raise ValueError("mass must be symmetric")
        if not np.allclose(
            stiffness_matrix, stiffness_matrix.T, rtol=1e-10, atol=1e-12
        ):
            raise ValueError("stiffness must be symmetric")

        # Modal analysis and time integration must use the same symmetric matrices.
        mass_matrix = 0.5 * (mass_matrix + mass_matrix.T)
        stiffness_matrix = 0.5 * (stiffness_matrix + stiffness_matrix.T)
        try:
            linalg.cholesky(mass_matrix, lower=True)
        except linalg.LinAlgError as error:
            raise ValueError("mass must be positive definite") from error

        eigenvalues = np.asarray(
            linalg.eigvalsh(stiffness_matrix, mass_matrix),
            dtype=np.float64,
        )
        tolerance = (
            np.finfo(np.float64).eps
            * max(1.0, float(np.max(np.abs(eigenvalues))))
            * mass_matrix.shape[0]
            * 10.0
        )
        if np.any(eigenvalues < -tolerance):
            raise ValueError("stiffness must be positive semidefinite")

        self.ndof = mass_matrix.shape[0]
        self.space_dimension: FloatArray = np.arange(
            self.ndof,
            dtype=np.float64,
        )
        self.mass: FloatArray = mass_matrix.copy()
        self.damping: FloatArray = damping_matrix.copy()
        self.stiffness: FloatArray = stiffness_matrix.copy()
        self.mass.setflags(write=False)
        self.damping.setflags(write=False)
        self.stiffness.setflags(write=False)

        if labels is None:
            self.labels = tuple(f"dof_{dof}" for dof in range(self.ndof))
        else:
            if len(labels) != self.ndof:
                raise ValueError("labels must contain one label per DOF")
            if any(not isinstance(label, str) or not label for label in labels):
                raise ValueError("labels must be non-empty strings")
            self.labels = tuple(labels)

    @property
    def natural_angular_frequencies(self) -> FloatArray:
        """Return the undamped natural angular frequencies."""
        frequencies_squared = np.asarray(
            linalg.eigvalsh(self.stiffness, self.mass),
            dtype=np.float64,
        )
        return np.sqrt(np.maximum(frequencies_squared, 0.0))

    @property
    def natural_frequencies(self) -> FloatArray:
        """Return the undamped natural frequencies in hertz."""
        return self.natural_angular_frequencies / (2.0 * np.pi)

    @property
    def mode_shapes(self) -> FloatArray:
        """Return the mass-normalized mode shapes, one mode per row."""
        _, shapes = linalg.eigh(self.stiffness, self.mass)
        return np.asarray(shapes.T, dtype=np.float64)

    def excite(
        self,
        force: ArrayLike,
        time_dimension: ArrayLike,
        initial_displacement: ArrayLike | None = None,
        initial_velocity: ArrayLike | None = None,
        interpolate_force: bool = False,
    ) -> Response:
        """Apply a force history and return the structural response."""
        from dynaresp.simulation.solver import excite

        return excite(
            model=self,
            force=force,
            time_dimension=time_dimension,
            initial_displacement=initial_displacement,
            initial_velocity=initial_velocity,
            interpolate_force=interpolate_force,
        )


class MassesInSeries(MDOF):
    """A chain of masses connected by one spring and damper per level."""

    def __init__(
        self,
        mass: ArrayLike,
        stiffness: ArrayLike,
        damping: ArrayLike,
        labels: Sequence[str] | None = None,
    ) -> None:
        mass_values = np.asarray(mass, dtype=np.float64)
        stiffness_values = np.asarray(stiffness, dtype=np.float64)
        damping_values = np.asarray(damping, dtype=np.float64)

        if (
            mass_values.ndim != 1
            or stiffness_values.ndim != 1
            or damping_values.ndim != 1
        ):
            raise ValueError("mass, stiffness, and damping must be one-dimensional")
        if not all(
            np.all(np.isfinite(values))
            for values in (mass_values, stiffness_values, damping_values)
        ):
            raise ValueError("mass, stiffness, and damping must contain finite values")
        if (
            mass_values.size == 0
            or stiffness_values.size != mass_values.size
            or damping_values.size != mass_values.size
        ):
            raise ValueError("mass, stiffness, and damping must have the same length")
        if np.any(mass_values <= 0.0) or np.any(stiffness_values <= 0.0):
            raise ValueError("mass and stiffness values must be positive")
        if np.any(damping_values < 0.0):
            raise ValueError("damping values must be non-negative")

        self.mass_values: FloatArray = mass_values.copy()
        self.stiffness_values: FloatArray = stiffness_values.copy()
        self.damping_values: FloatArray = damping_values.copy()
        self.mass_values.setflags(write=False)
        self.stiffness_values.setflags(write=False)
        self.damping_values.setflags(write=False)

        mass_matrix = np.diag(mass_values)
        stiffness_matrix = np.zeros(
            (mass_values.size, mass_values.size),
            dtype=np.float64,
        )
        damping_matrix = np.zeros_like(stiffness_matrix)

        for level in range(mass_values.size):
            stiffness_matrix[level, level] += stiffness_values[level]
            damping_matrix[level, level] += damping_values[level]

            if level > 0:
                lower_level = level - 1
                stiffness_matrix[lower_level, lower_level] += stiffness_values[level]
                stiffness_matrix[level, lower_level] -= stiffness_values[level]
                stiffness_matrix[lower_level, level] -= stiffness_values[level]

                damping_matrix[lower_level, lower_level] += damping_values[level]
                damping_matrix[level, lower_level] -= damping_values[level]
                damping_matrix[lower_level, level] -= damping_values[level]

        super().__init__(
            mass=mass_matrix,
            damping=damping_matrix,
            stiffness=stiffness_matrix,
            labels=labels,
        )
