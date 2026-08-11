"""Euler--Bernoulli beams with hidden finite-element/modal discretization."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property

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
class Damage:
    """Localized elemental bending-stiffness reduction."""

    position: float | None = None
    severity: float = 0.0

    def validate(self, length: float) -> None:
        if not np.isfinite(self.severity) or not 0.0 <= self.severity < 1.0:
            raise ValueError("damage severity must satisfy 0 <= severity < 1")
        if self.position is None:
            if self.severity != 0.0:
                raise ValueError(
                    "damage position is required when severity is non-zero"
                )
            return
        if not np.isfinite(self.position) or not 0.0 <= self.position <= length:
            raise ValueError("damage position must lie on the beam")


@dataclass(frozen=True)
class _ReducedModel:
    frequencies_hz: FloatArray
    modes: FloatArray
    free_dofs: FloatArray


class BeamSystem(StructuralSystem):
    """A beam whose discretization and modal projection remain internal."""

    boundary = "simply_supported"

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
        damage: Damage | None = None,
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
        self.damage = damage or Damage()
        self.damage.validate(self.length)

        if self.n_modes > self._free_indices().size:
            raise ValueError("n_modes exceeds the unconstrained beam DOFs")

    @property
    def ndof(self) -> int:
        return self.n_modes

    @property
    def excitation_coordinates(self) -> FloatArray:
        return np.linspace(0.0, self.length, self.n_elements + 1, dtype=np.float64)

    @property
    def node_positions(self) -> FloatArray:
        return self.excitation_coordinates

    def _fixed_indices(self) -> tuple[int, ...]:
        last_displacement = 2 * self.n_elements
        last_rotation = last_displacement + 1
        fixed: dict[str, tuple[int, ...]] = {
            "cantilever": (0, 1),
            "simply_supported": (0, last_displacement),
            "fixed_fixed": (0, 1, last_displacement, last_rotation),
            "fixed_pinned": (0, 1, last_displacement),
            "free_free": (),
        }
        return fixed[self.boundary]

    def _free_indices(self) -> FloatArray:
        all_indices = np.arange(2 * (self.n_elements + 1), dtype=np.int64)
        return np.delete(all_indices, self._fixed_indices())

    @cached_property
    def _full_matrices(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        size = 2 * (self.n_elements + 1)
        mass = np.zeros((size, size), dtype=np.float64)
        stiffness = np.zeros_like(mass)
        element_length = self.length / self.n_elements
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

        damaged_element: int | None = None
        if self.damage.position is not None:
            damaged_element = min(
                int(self.damage.position / element_length),
                self.n_elements - 1,
            )

        for element in range(self.n_elements):
            reduction = (
                1.0 - self.damage.severity if element == damaged_element else 1.0
            )
            element_stiffness = (
                reduction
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
        eigenvalues[eigenvalues < tolerance] = 0.0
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
        return self._reduced.frequencies_hz.copy()

    def matrices(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        angular = 2.0 * np.pi * self._reduced.frequencies_hz
        mass = np.eye(self.n_modes, dtype=np.float64)
        damping = np.diag(2.0 * self.damping_ratio * angular)
        stiffness = np.diag(angular**2)
        return mass, damping, stiffness

    def _full_interpolation_vector(self, position: float) -> FloatArray:
        converted = float(position)
        if not np.isfinite(converted) or not 0.0 <= converted <= self.length:
            raise ValueError("position must lie on the beam")
        element_length = self.length / self.n_elements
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
        full = self._full_interpolation_vector(position)
        free = self._reduced.free_dofs.astype(np.int64)
        return np.asarray(full[free] @ self._reduced.modes, dtype=np.float64)

    def project_load(self, coordinates: ArrayLike, values: ArrayLike) -> FloatArray:
        locations = np.asarray(coordinates, dtype=np.float64)
        force = np.asarray(values, dtype=np.float64)
        if locations.ndim != 1 or force.ndim != 2 or force.shape[0] != locations.size:
            raise ValueError("load values must have one row per physical coordinate")
        if not np.all(np.isfinite(force)):
            raise ValueError("load values must be finite")
        projected = np.zeros((self.n_modes, force.shape[1]), dtype=np.float64)
        for row, location in enumerate(locations):
            projected += self.observation_vector(float(location))[:, None] * force[row]
        return projected

    def modal_analysis(self, positions: ArrayLike | None = None) -> ModalProperties:
        locations = (
            np.linspace(0.0, self.length, 101, dtype=np.float64)
            if positions is None
            else np.asarray(positions, dtype=np.float64)
        )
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

    def parameter_shape(self, name: str) -> tuple[int, ...]:
        if name in {
            "length",
            "young_modulus",
            "density",
            "area",
            "second_moment",
            "damping_ratio",
            "damage.position",
            "damage.severity",
        }:
            return ()
        raise KeyError(f"unknown beam parameter {name!r}")

    def with_parameters(self, parameters: Mapping[str, object]) -> BeamSystem:
        allowed = {
            "length",
            "young_modulus",
            "density",
            "area",
            "second_moment",
            "damping_ratio",
            "damage.position",
            "damage.severity",
        }
        unknown = set(parameters) - allowed
        if unknown:
            raise KeyError(f"unknown beam parameters: {sorted(unknown)}")
        damage = Damage(
            position=(
                self.damage.position
                if "damage.position" not in parameters
                else float(
                    np.asarray(parameters["damage.position"], dtype=np.float64).item()
                )
            ),
            severity=float(
                np.asarray(
                    parameters.get("damage.severity", self.damage.severity),
                    dtype=np.float64,
                ).item()
            ),
        )
        return type(self)(
            length=positive_float("length", parameters.get("length", self.length)),
            young_modulus=positive_float(
                "young_modulus", parameters.get("young_modulus", self.young_modulus)
            ),
            density=positive_float("density", parameters.get("density", self.density)),
            area=positive_float("area", parameters.get("area", self.area)),
            second_moment=positive_float(
                "second_moment",
                parameters.get("second_moment", self.second_moment),
            ),
            damping_ratio=float(
                np.asarray(
                    parameters.get("damping_ratio", self.damping_ratio),
                    dtype=np.float64,
                ).item()
            ),
            n_elements=self.n_elements,
            n_modes=self.n_modes,
            damage=damage,
        )

    def to_config(self) -> dict[str, object]:
        return {
            "type": type(self).__name__,
            "boundary": self.boundary,
            "length": self.length,
            "young_modulus": self.young_modulus,
            "density": self.density,
            "area": self.area,
            "second_moment": self.second_moment,
            "damping_ratio": self.damping_ratio,
            "n_elements": self.n_elements,
            "n_modes": self.n_modes,
            "damage": {
                "position": self.damage.position,
                "severity": self.damage.severity,
                "model": "single_element_stiffness_reduction",
            },
        }


class CantileverBeam(BeamSystem):
    """Clamped-free Euler--Bernoulli beam."""

    boundary = "cantilever"


class SimplySupportedBeam(BeamSystem):
    """Pinned-pinned Euler--Bernoulli beam."""

    boundary = "simply_supported"


class FixedFixedBeam(BeamSystem):
    """Clamped-clamped Euler--Bernoulli beam."""

    boundary = "fixed_fixed"


class FixedPinnedBeam(BeamSystem):
    """Clamped-pinned Euler--Bernoulli beam."""

    boundary = "fixed_pinned"


class FreeFreeBeam(BeamSystem):
    """Unconstrained Euler--Bernoulli beam, including rigid-body modes."""

    boundary = "free_free"
