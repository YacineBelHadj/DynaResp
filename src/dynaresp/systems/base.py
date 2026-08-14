"""Public structural-system interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

from numpy.typing import ArrayLike

from dynaresp.types import FloatArray

if TYPE_CHECKING:
    from collections.abc import Sequence

    from dynaresp.loads import Load
    from dynaresp.sensors import Sensor
    from dynaresp.simulation import SimulationResult


@dataclass(frozen=True)
class ModalProperties:
    """Natural frequencies and physical mode shapes."""

    frequencies_hz: FloatArray
    mode_shapes: FloatArray
    positions: FloatArray


class StructuralSystem(ABC):
    """Common interface implemented by discrete and continuous systems."""

    @property
    @abstractmethod
    def ndof(self) -> int:
        """Number of generalized coordinates used by the solver."""

    @abstractmethod
    def matrices(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return mass, damping, and stiffness matrices."""

    @abstractmethod
    def modal_analysis(self, positions: ArrayLike) -> ModalProperties:
        """Return natural frequencies and physical mode shapes."""

    @abstractmethod
    def observation_vector(self, position: float) -> FloatArray:
        """Return the generalized displacement observation vector."""

    @abstractmethod
    def to_config(self) -> dict[str, object]:
        """Return a JSON-compatible physical-system definition."""

    @property
    def mass_matrix(self) -> FloatArray:
        return self.matrices()[0].copy()

    @property
    def damping_matrix(self) -> FloatArray:
        return self.matrices()[1].copy()

    @property
    def stiffness_matrix(self) -> FloatArray:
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

    def simulate(
        self,
        *,
        load: Load,
        sensors: Sequence[Sensor],
        time: ArrayLike | None = None,
        positions: ArrayLike | None = None,
        seed: int | None = None,
    ) -> SimulationResult:
        """Simulate one fully described structural realization."""
        from dynaresp.simulation import simulate

        return simulate(
            system=self,
            load=load,
            sensors=sensors,
            time=time,
            positions=positions,
            seed=seed,
        )
