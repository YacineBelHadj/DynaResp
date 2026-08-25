"""Public structural-system interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from numpy.typing import ArrayLike

from dynaresp.types import FloatArray


@dataclass(frozen=True)
class ModalProperties:
    """Natural frequencies and mode shapes evaluated at requested positions.

    Attributes:
        frequencies_hz: Vector with shape ``(mode,)``.
        mode_shapes: Physical displacement shapes with shape
            ``(mode, position)``.
        positions: Coordinates corresponding to the last mode-shape axis.
    """

    frequencies_hz: FloatArray
    mode_shapes: FloatArray
    positions: FloatArray


class StructuralSystem(ABC):
    """Strategy interface for a linear time-invariant structural model.

    Implementations provide matrices for
    ``M u'' + C u' + K u = f`` and map physical positions to the generalized
    coordinates ``u``. All matrices use one caller-selected, consistent unit
    system; DynaResp performs no unit conversion.
    """

    @property
    @abstractmethod
    def ndof(self) -> int:
        """Number of generalized coordinates used by the solver."""

    @abstractmethod
    def matrices(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return independent ``(M, C, K)`` arrays of shape ``(ndof, ndof)``."""

    @abstractmethod
    def modal_analysis(self, positions: ArrayLike) -> ModalProperties:
        """Return modes evaluated on the supplied physical or discrete axis."""

    @abstractmethod
    def observation_vector(self, position: float) -> FloatArray:
        """Return ``h(position)`` such that physical response is ``h @ u``."""

    def force_vector(self, position: float) -> FloatArray:
        """Return the generalized force vector for a point load.

        By virtual work this equals :meth:`observation_vector` for a point on
        the structure. Continuous systems override it when a moving force may
        temporarily lie outside their bounded domain.
        """
        return self.observation_vector(position)

    @abstractmethod
    def to_config(self) -> dict[str, object]:
        """Return a JSON-compatible physical-system definition."""

    @property
    def mass_matrix(self) -> FloatArray:
        """Return an independent copy of the generalized mass matrix."""
        return self.matrices()[0].copy()

    @property
    def damping_matrix(self) -> FloatArray:
        """Return an independent copy of the generalized damping matrix."""
        return self.matrices()[1].copy()

    @property
    def stiffness_matrix(self) -> FloatArray:
        """Return an independent copy of the generalized stiffness matrix."""
        return self.matrices()[2].copy()

    @property
    def M(self) -> FloatArray:
        """Mass-matrix shorthand."""
        return self.mass_matrix

    @property
    def C(self) -> FloatArray:
        """Damping-matrix shorthand."""
        return self.damping_matrix

    @property
    def K(self) -> FloatArray:
        """Stiffness-matrix shorthand."""
        return self.stiffness_matrix
