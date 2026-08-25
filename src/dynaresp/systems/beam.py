"""A simply supported beam assembled from bending elements."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike
from scipy import linalg

from dynaresp.types import FloatArray
from dynaresp.validation import positive_float

from .base import ModalProperties, StructuralSystem

_MATERIALS: dict[str, tuple[float, float]] = {
    "steel": (210.0e9, 7850.0),
    "aluminium": (69.0e9, 2700.0),
    "aluminum": (69.0e9, 2700.0),
    "concrete": (30.0e9, 2400.0),
}


def _section_properties(section: tuple[object, ...]) -> tuple[float, float]:
    if len(section) == 3 and section[0] == "rectangular":
        width = positive_float("section width", section[1])
        height = positive_float("section height", section[2])
        return width * height, width * height**3 / 12.0
    if len(section) == 2 and section[0] == "circular":
        diameter = positive_float("section diameter", section[1])
        return np.pi * diameter**2 / 4.0, np.pi * diameter**4 / 64.0
    raise ValueError(
        "section must be ('rectangular', width, height) or ('circular', diameter)"
    )


@dataclass(frozen=True)
class _ReducedModel:
    frequencies_hz: FloatArray
    modes: FloatArray
    free_dofs: FloatArray


class Beam(StructuralSystem):
    """Uniform simply supported Euler-Bernoulli beam in modal coordinates.

    Args:
        length: Beam span in the caller's length unit.
        young_modulus: Elastic modulus. May override a material preset.
        density: Mass density. May override a material preset.
        area: Cross-sectional area. May override a section preset.
        second_moment: Cross-sectional second moment of area. May override a
            section preset.
        material: Optional ``"steel"``, ``"aluminium"``/``"aluminum"``, or
            ``"concrete"`` preset for modulus and density.
        section: Optional ``("rectangular", width, height)`` or
            ``("circular", diameter)`` preset for geometric properties.
        damping_ratio: Modal viscous damping ratio applied to every retained
            mode.
        n_elements: Number of equal-length bending elements in the internal
            finite-element mesh.
        n_modes: Number of mass-normalized modes retained by the solver.
        stiffness_reductions: Fractional bending-stiffness loss by zero-based
            element index; values must satisfy ``0 <= reduction < 1``.

    Notes:
        The internal mesh is independent of the public ``positions`` axis used
        for loads, sensors, and reported mode shapes. Configuration is locked
        after construction so cached matrices cannot become stale.
    """

    def __setattr__(self, name: str, value: object) -> None:
        if self.__dict__.get("_configuration_locked", False):
            raise AttributeError("Beam configuration is read-only")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if self.__dict__.get("_configuration_locked", False):
            raise AttributeError("Beam configuration is read-only")
        object.__delattr__(self, name)

    def __init__(
        self,
        *,
        length: float,
        young_modulus: float | None = None,
        density: float | None = None,
        area: float | None = None,
        second_moment: float | None = None,
        material: str | None = None,
        section: tuple[object, ...] | None = None,
        damping_ratio: float = 0.02,
        n_elements: int = 20,
        n_modes: int = 8,
        stiffness_reductions: Mapping[int, float] | None = None,
    ) -> None:
        self.length = positive_float("length", length)

        if material is not None:
            try:
                material_e, material_density = _MATERIALS[material.lower()]
            except KeyError as error:
                raise ValueError(
                    f"unknown material {material!r}; use explicit properties"
                ) from error
            young_modulus = material_e if young_modulus is None else young_modulus
            density = material_density if density is None else density
        if section is not None:
            section_area, section_moment = _section_properties(section)
            area = section_area if area is None else area
            second_moment = section_moment if second_moment is None else second_moment
        if any(
            value is None for value in (young_modulus, density, area, second_moment)
        ):
            raise ValueError(
                "provide young_modulus, density, area, and second_moment, or "
                "use material and section"
            )
        assert young_modulus is not None
        assert density is not None
        assert area is not None
        assert second_moment is not None
        self.young_modulus = positive_float("young_modulus", young_modulus)
        self.density = positive_float("density", density)
        self.area = positive_float("area", area)
        self.second_moment = positive_float("second_moment", second_moment)
        self.material = material
        self.section = section

        self.damping_ratio = float(damping_ratio)
        if not np.isfinite(self.damping_ratio) or self.damping_ratio < 0.0:
            raise ValueError("damping_ratio must be finite and non-negative")
        if isinstance(n_elements, bool) or not isinstance(n_elements, int):
            raise TypeError("n_elements must be an integer")
        if n_elements < 2:
            raise ValueError("n_elements must be at least 2")
        if isinstance(n_modes, bool) or not isinstance(n_modes, int):
            raise TypeError("n_modes must be an integer")
        if n_modes < 1:
            raise ValueError("n_modes must be positive")
        self.n_elements = n_elements
        self.n_modes = n_modes
        self._stiffness_reductions = self._validate_reductions(stiffness_reductions)

        if self.n_modes > self._free_indices().size:
            raise ValueError("n_modes exceeds the unconstrained beam DOFs")
        self._configuration_locked = True

    def _validate_reductions(
        self,
        reductions: Mapping[int, float] | None,
    ) -> dict[int, float]:
        if reductions is None:
            return {}
        if not isinstance(reductions, Mapping):
            raise TypeError("stiffness_reductions must map element indices to values")

        validated: dict[int, float] = {}
        for raw_element, raw_reduction in reductions.items():
            if isinstance(raw_element, bool) or not isinstance(raw_element, Integral):
                raise TypeError("stiffness reduction element indices must be integers")
            element = int(raw_element)
            if not 0 <= element < self.n_elements:
                raise ValueError(
                    "stiffness reduction element indices must satisfy "
                    "0 <= index < n_elements"
                )
            reduction = float(raw_reduction)
            if not np.isfinite(reduction) or not 0.0 <= reduction < 1.0:
                raise ValueError("stiffness reductions must satisfy 0 <= value < 1")
            validated[element] = reduction
        return dict(sorted(validated.items()))

    @property
    def ndof(self) -> int:
        """Number of retained modal coordinates."""
        return self.n_modes

    @property
    def element_length(self) -> float:
        """Length of each uniform element."""
        return self.length / self.n_elements

    @property
    def element_edges(self) -> FloatArray:
        """Physical coordinates of the element boundaries."""
        return np.linspace(0.0, self.length, self.n_elements + 1)

    @property
    def stiffness_reductions(self) -> dict[int, float]:
        """Fractional stiffness reduction keyed by zero-based element index."""
        return self._stiffness_reductions.copy()

    def _fixed_indices(self) -> tuple[int, ...]:
        last_displacement = 2 * self.n_elements
        return 0, last_displacement

    def _free_indices(self) -> FloatArray:
        all_indices = np.arange(2 * (self.n_elements + 1), dtype=np.int64)
        return np.delete(all_indices, self._fixed_indices())

    @cached_property
    def _full_matrices(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Assemble constrained physical FE mass and stiffness matrices.

        Every node has transverse displacement and rotation DOFs. The returned
        matrices contain only free DOFs after enforcing zero displacement at
        both simple supports; the third array maps them back to the full mesh.
        """
        size = 2 * (self.n_elements + 1)
        mass = np.zeros((size, size), dtype=np.float64)
        stiffness = np.zeros_like(mass)
        element_length = self.element_length
        element_mass = (
            self.density
            * self.area
            * element_length
            / 420.0
            * np.asarray(
                [
                    [156.0, 22.0 * element_length, 54.0, -13.0 * element_length],
                    [
                        22.0 * element_length,
                        4.0 * element_length**2,
                        13.0 * element_length,
                        -3.0 * element_length**2,
                    ],
                    [54.0, 13.0 * element_length, 156.0, -22.0 * element_length],
                    [
                        -13.0 * element_length,
                        -3.0 * element_length**2,
                        -22.0 * element_length,
                        4.0 * element_length**2,
                    ],
                ],
                dtype=np.float64,
            )
        )
        stiffness_template = np.asarray(
            [
                [12.0, 6.0 * element_length, -12.0, 6.0 * element_length],
                [
                    6.0 * element_length,
                    4.0 * element_length**2,
                    -6.0 * element_length,
                    2.0 * element_length**2,
                ],
                [-12.0, -6.0 * element_length, 12.0, -6.0 * element_length],
                [
                    6.0 * element_length,
                    2.0 * element_length**2,
                    -6.0 * element_length,
                    4.0 * element_length**2,
                ],
            ],
            dtype=np.float64,
        )

        for element in range(self.n_elements):
            stiffness_factor = 1.0 - self._stiffness_reductions.get(element, 0.0)
            element_stiffness = (
                stiffness_factor
                * self.young_modulus
                * self.second_moment
                / element_length**3
                * stiffness_template
            )
            indices = np.arange(2 * element, 2 * element + 4)
            mass[np.ix_(indices, indices)] += element_mass
            stiffness[np.ix_(indices, indices)] += element_stiffness

        free = self._free_indices().astype(np.int64)
        return (
            mass[np.ix_(free, free)],
            stiffness[np.ix_(free, free)],
            free.astype(np.float64),
        )

    @cached_property
    def _reduced(self) -> _ReducedModel:
        """Solve and cache the lowest mass-normalized physical modes."""
        mass, stiffness, free = self._full_matrices
        eigenvalues, modes = linalg.eigh(
            stiffness,
            mass,
            subset_by_index=(0, self.n_modes - 1),
        )
        tolerance = 1e-8 * max(1.0, float(np.max(np.abs(eigenvalues))))
        if np.any(eigenvalues < -tolerance):
            raise ValueError("beam discretization produced negative stiffness modes")
        eigenvalues = np.maximum(eigenvalues, 0.0)
        # Eigenvectors are arbitrary up to sign; fix it for stable datasets.
        for mode in range(modes.shape[1]):
            pivot = int(np.argmax(np.abs(modes[:, mode])))
            if modes[pivot, mode] < 0.0:
                modes[:, mode] *= -1.0
        return _ReducedModel(
            frequencies_hz=np.sqrt(eigenvalues) / (2.0 * np.pi),
            modes=np.asarray(modes, dtype=np.float64),
            free_dofs=free,
        )

    @property
    def natural_frequencies(self) -> FloatArray:
        """Retained natural frequencies in hertz, ordered from low to high."""
        return self._reduced.frequencies_hz.copy()

    def matrices(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return diagonal modal ``(M, C, K)`` matrices.

        Mass-normalized modes give an identity mass matrix; damping and
        stiffness are diagonal in the retained modal basis.
        """
        angular = 2.0 * np.pi * self._reduced.frequencies_hz
        mass = np.eye(self.n_modes, dtype=np.float64)
        damping = np.diag(2.0 * self.damping_ratio * angular)
        stiffness = np.diag(angular**2)
        return mass, damping, stiffness

    def _full_interpolation_vector(self, position: float) -> FloatArray:
        """Return cubic Hermite interpolation weights on the full FE mesh."""
        converted = float(position)
        if not np.isfinite(converted) or not 0.0 <= converted <= self.length:
            raise ValueError("position must lie on the beam")
        element_length = self.element_length
        element = min(int(converted / element_length), self.n_elements - 1)
        local = (converted - element * element_length) / element_length
        shapes = np.asarray(
            [
                1.0 - 3.0 * local**2 + 2.0 * local**3,
                element_length * (local - 2.0 * local**2 + local**3),
                3.0 * local**2 - 2.0 * local**3,
                element_length * (-(local**2) + local**3),
            ],
            dtype=np.float64,
        )
        vector = np.zeros(2 * (self.n_elements + 1), dtype=np.float64)
        vector[2 * element : 2 * element + 4] = shapes
        return vector

    def observation_vector(self, position: float) -> FloatArray:
        """Map a coordinate on ``[0, length]`` to retained modal coordinates."""
        full = self._full_interpolation_vector(position)
        free = self._reduced.free_dofs.astype(np.int64)
        return np.asarray(full[free] @ self._reduced.modes, dtype=np.float64)

    def force_vector(self, position: float) -> FloatArray:
        """Map a point load, returning zero while a trajectory is off-span.

        Fixed point loads use the stricter :meth:`observation_vector`; the
        simulation engine uses this method only for moving components that may
        legitimately enter and leave the beam.
        """
        converted = float(position)
        if not np.isfinite(converted):
            raise ValueError("position must be finite")
        if converted < 0.0 or converted > self.length:
            return np.zeros(self.ndof, dtype=np.float64)
        return self.observation_vector(converted)

    def modal_analysis(self, positions: ArrayLike) -> ModalProperties:
        """Evaluate retained physical displacement modes at beam coordinates."""
        locations = np.asarray(positions, dtype=np.float64)
        if locations.ndim != 1 or locations.size == 0:
            raise ValueError("positions must be a non-empty vector")
        shapes = np.stack(
            [self.observation_vector(float(position)) for position in locations]
        ).T
        return ModalProperties(
            frequencies_hz=self.natural_frequencies,
            mode_shapes=np.asarray(shapes, dtype=np.float64),
            positions=locations.copy(),
        )

    def to_config(self) -> dict[str, object]:
        """Return the resolved physical and discretization configuration."""
        reductions = [
            {
                "element": element,
                "start": element * self.element_length,
                "end": (element + 1) * self.element_length,
                "reduction": reduction,
            }
            for element, reduction in self._stiffness_reductions.items()
        ]
        return {
            "type": "Beam",
            "length": self.length,
            "young_modulus": self.young_modulus,
            "density": self.density,
            "area": self.area,
            "second_moment": self.second_moment,
            "damping_ratio": self.damping_ratio,
            "n_elements": self.n_elements,
            "n_modes": self.n_modes,
            "stiffness_reductions": reductions,
        }
