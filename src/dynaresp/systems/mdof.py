"""Matrix-defined and assembled multi-degree-of-freedom systems."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Self

import numpy as np
from numpy.typing import ArrayLike
from scipy import linalg

from dynaresp.types import FloatArray
from dynaresp.validation import finite_float

from .base import ModalProperties, StructuralSystem


def _matrix(values: ArrayLike, name: str) -> FloatArray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must be a non-empty square matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain finite values")
    return matrix.copy()


def _vector(values: ArrayLike, name: str, *, positive: bool = True) -> FloatArray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1 or vector.size == 0 or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be a non-empty finite vector")
    if positive and np.any(vector <= 0.0):
        raise ValueError(f"{name} must contain positive values")
    return vector.copy()


def _modal_damping(
    mass: FloatArray,
    stiffness: FloatArray,
    damping_ratio: float,
) -> FloatArray:
    ratio = float(damping_ratio)
    if not np.isfinite(ratio) or ratio < 0.0:
        raise ValueError("damping_ratio must be finite and non-negative")
    eigenvalues, vectors = linalg.eigh(stiffness, mass)
    frequencies = np.sqrt(np.maximum(eigenvalues, 0.0))
    return np.asarray(
        mass @ vectors @ np.diag(2.0 * ratio * frequencies) @ vectors.T @ mass,
        dtype=np.float64,
    )


class MDOFSystem(StructuralSystem):
    """An MDOF system built from matrices or incrementally attached masses."""

    def __init__(
        self,
        M: ArrayLike | None = None,
        C: ArrayLike | None = None,
        K: ArrayLike | None = None,
        *,
        labels: Sequence[str] | None = None,
    ) -> None:
        supplied = (M is not None, C is not None, K is not None)
        if any(supplied) and not all(supplied):
            raise ValueError("M, C, and K must be provided together")

        self._attachments: list[dict[str, object]] = []
        if all(supplied):
            assert M is not None and C is not None and K is not None
            mass = _matrix(M, "M")
            damping = _matrix(C, "C")
            stiffness = _matrix(K, "K")
            self._set_matrices(mass, damping, stiffness, labels)
        else:
            if labels is not None:
                raise ValueError("labels require M, C, and K")
            self._M = np.empty((0, 0), dtype=np.float64)
            self._C = np.empty((0, 0), dtype=np.float64)
            self._K = np.empty((0, 0), dtype=np.float64)
            self.labels: tuple[str, ...] = ()

    def _set_matrices(
        self,
        mass: FloatArray,
        damping: FloatArray,
        stiffness: FloatArray,
        labels: Sequence[str] | None,
    ) -> None:
        if damping.shape != mass.shape or stiffness.shape != mass.shape:
            raise ValueError("M, C, and K must have the same shape")
        if not np.allclose(mass, mass.T) or not np.allclose(stiffness, stiffness.T):
            raise ValueError("M and K must be symmetric")
        try:
            linalg.cholesky(mass)
        except linalg.LinAlgError as error:
            raise ValueError("M must be positive definite") from error
        eigenvalues = linalg.eigvalsh(stiffness, mass)
        if np.min(eigenvalues) < -1e-9 * max(1.0, float(np.max(abs(eigenvalues)))):
            raise ValueError("K must be positive semidefinite")
        if labels is None:
            resolved_labels = tuple(f"dof_{index}" for index in range(mass.shape[0]))
        else:
            if len(labels) != mass.shape[0] or any(not label for label in labels):
                raise ValueError("labels must contain one non-empty label per DOF")
            resolved_labels = tuple(labels)
        self._M = 0.5 * (mass + mass.T)
        self._C = damping.copy()
        self._K = 0.5 * (stiffness + stiffness.T)
        self.labels = resolved_labels

    @property
    def ndof(self) -> int:
        return int(self._M.shape[0])

    def attach_mass(
        self,
        *,
        name: str,
        mass: float,
        to: str = "ground",
        stiffness: float,
        damping: float = 0.0,
    ) -> Self:
        """Attach a mass to ground or to a previously attached mass."""
        if self.ndof and not self._attachments:
            raise RuntimeError("cannot attach masses to a matrix-defined system")
        if not name or name == "ground" or name in self.labels:
            raise ValueError("name must be unique and cannot be 'ground'")
        if to != "ground" and to not in self.labels:
            raise ValueError("to must be 'ground' or a previously attached mass")
        values = (float(mass), float(stiffness), float(damping))
        if not all(np.isfinite(value) for value in values):
            raise ValueError("mass, stiffness, and damping must be finite")
        if values[0] <= 0.0 or values[1] <= 0.0 or values[2] < 0.0:
            raise ValueError(
                "mass and stiffness must be positive; damping non-negative"
            )

        self._attachments.append(
            {
                "name": name,
                "mass": values[0],
                "to": to,
                "stiffness": values[1],
                "damping": values[2],
            }
        )
        self._assemble_attachments()
        return self

    def _assemble_attachments(self) -> None:
        count = len(self._attachments)
        mass = np.zeros((count, count), dtype=np.float64)
        damping = np.zeros_like(mass)
        stiffness = np.zeros_like(mass)
        names = [str(item["name"]) for item in self._attachments]
        for index, item in enumerate(self._attachments):
            mass[index, index] = finite_float("mass", item["mass"])
            parent = str(item["to"])
            parent_index = None if parent == "ground" else names.index(parent)
            for matrix, value_name in ((stiffness, "stiffness"), (damping, "damping")):
                value = finite_float(value_name, item[value_name])
                matrix[index, index] += value
                if parent_index is not None:
                    matrix[parent_index, parent_index] += value
                    matrix[index, parent_index] -= value
                    matrix[parent_index, index] -= value
        self._set_matrices(mass, damping, stiffness, names)

    def matrices(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        if self.ndof == 0:
            raise RuntimeError("attach at least one mass before using the system")
        return self._M.copy(), self._C.copy(), self._K.copy()

    def modal_analysis(self, positions: ArrayLike | None = None) -> ModalProperties:
        if positions is not None:
            requested = np.asarray(positions, dtype=np.float64)
            expected = np.arange(self.ndof, dtype=np.float64)
            if requested.shape != expected.shape or not np.array_equal(
                requested, expected
            ):
                raise ValueError("MDOF modal positions must be all DOF indices")
        eigenvalues, vectors = linalg.eigh(self._K, self._M)
        frequencies = np.sqrt(np.maximum(eigenvalues, 0.0)) / (2.0 * np.pi)
        return ModalProperties(
            frequencies_hz=np.asarray(frequencies, dtype=np.float64),
            mode_shapes=np.asarray(vectors.T, dtype=np.float64),
            positions=np.arange(self.ndof, dtype=np.float64),
        )

    def project_load(self, coordinates: ArrayLike, values: ArrayLike) -> FloatArray:
        locations = np.asarray(coordinates, dtype=np.float64)
        force = np.asarray(values, dtype=np.float64)
        if locations.ndim != 1 or force.ndim != 2 or force.shape[0] != locations.size:
            raise ValueError("load values must have one row per coordinate")
        projected = np.zeros((self.ndof, force.shape[1]), dtype=np.float64)
        for row, location in enumerate(locations):
            if not float(location).is_integer():
                raise ValueError("MDOF load coordinates must be integer DOF indices")
            index = int(location)
            if index < 0 or index >= self.ndof:
                raise ValueError("load DOF index is outside the system")
            projected[index] += force[row]
        return projected

    def observation_vector(self, position: float) -> FloatArray:
        converted = float(position)
        if not converted.is_integer():
            raise ValueError("MDOF sensor positions must be integer DOF indices")
        index = int(converted)
        if index < 0 or index >= self.ndof:
            raise ValueError("sensor DOF index is outside the system")
        vector = np.zeros(self.ndof, dtype=np.float64)
        vector[index] = 1.0
        return vector

    def parameter_shape(self, name: str) -> tuple[int, ...]:
        aliases = {"M": self._M, "C": self._C, "K": self._K}
        if name not in aliases:
            raise KeyError(f"unknown MDOF parameter {name!r}")
        return aliases[name].shape

    def with_parameters(self, parameters: Mapping[str, object]) -> MDOFSystem:
        allowed = {"M", "C", "K"}
        unknown = set(parameters) - allowed
        if unknown:
            raise KeyError(f"unknown MDOF parameters: {sorted(unknown)}")
        if self._attachments:
            clone = deepcopy(self)
            if parameters:
                raise ValueError(
                    "vary assembled systems through ShearBuilding or direct M, C, K"
                )
            return clone
        return MDOFSystem(
            M=np.asarray(parameters.get("M", self._M), dtype=np.float64),
            C=np.asarray(parameters.get("C", self._C), dtype=np.float64),
            K=np.asarray(parameters.get("K", self._K), dtype=np.float64),
            labels=self.labels,
        )

    def to_config(self) -> dict[str, object]:
        return {
            "type": type(self).__name__,
            "M": self._M.tolist(),
            "C": self._C.tolist(),
            "K": self._K.tolist(),
            "labels": list(self.labels),
            "attachments": deepcopy(self._attachments),
        }


class ShearBuilding(MDOFSystem):
    """A shear-building chain assembled from story properties."""

    def __init__(
        self,
        masses: ArrayLike,
        stiffnesses: ArrayLike,
        damping_ratio: float = 0.02,
        *,
        labels: Sequence[str] | None = None,
    ) -> None:
        self.masses = _vector(masses, "masses")
        self.stiffnesses = _vector(stiffnesses, "stiffnesses")
        if self.stiffnesses.shape != self.masses.shape:
            raise ValueError("masses and stiffnesses must have the same length")
        self.damping_ratio = float(damping_ratio)
        count = self.masses.size
        mass = np.diag(self.masses)
        stiffness = np.zeros((count, count), dtype=np.float64)
        for story in range(count):
            stiffness[story, story] += self.stiffnesses[story]
            if story > 0:
                stiffness[story - 1, story - 1] += self.stiffnesses[story]
                stiffness[story, story - 1] -= self.stiffnesses[story]
                stiffness[story - 1, story] -= self.stiffnesses[story]
        damping = _modal_damping(mass, stiffness, self.damping_ratio)
        super().__init__(M=mass, C=damping, K=stiffness, labels=labels)

    def parameter_shape(self, name: str) -> tuple[int, ...]:
        if name == "masses":
            return self.masses.shape
        if name == "stiffnesses":
            return self.stiffnesses.shape
        if name == "damping_ratio":
            return ()
        raise KeyError(f"unknown ShearBuilding parameter {name!r}")

    def with_parameters(self, parameters: Mapping[str, object]) -> ShearBuilding:
        allowed = {"masses", "stiffnesses", "damping_ratio"}
        unknown = set(parameters) - allowed
        if unknown:
            raise KeyError(f"unknown ShearBuilding parameters: {sorted(unknown)}")
        return ShearBuilding(
            masses=np.asarray(parameters.get("masses", self.masses), dtype=np.float64),
            stiffnesses=np.asarray(
                parameters.get("stiffnesses", self.stiffnesses), dtype=np.float64
            ),
            damping_ratio=finite_float(
                "damping_ratio", parameters.get("damping_ratio", self.damping_ratio)
            ),
            labels=self.labels,
        )

    def to_config(self) -> dict[str, object]:
        return {
            "type": type(self).__name__,
            "masses": self.masses.tolist(),
            "stiffnesses": self.stiffnesses.tolist(),
            "damping_ratio": self.damping_ratio,
            "labels": list(self.labels),
        }
