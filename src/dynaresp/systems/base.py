"""Public structural-system interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from dynaresp.types import FloatArray

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from dynaresp.datasets import StructuralDataset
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
    def modal_analysis(self, positions: ArrayLike | None = None) -> ModalProperties:
        """Return natural frequencies and physical mode shapes."""

    @abstractmethod
    def project_load(self, coordinates: ArrayLike, values: ArrayLike) -> FloatArray:
        """Project a physical load history into generalized coordinates."""

    @abstractmethod
    def observation_vector(self, position: float) -> FloatArray:
        """Return the generalized displacement observation vector."""

    @abstractmethod
    def with_parameters(self, parameters: Mapping[str, object]) -> StructuralSystem:
        """Return a copy with sampled physical parameters applied."""

    @abstractmethod
    def parameter_shape(self, name: str) -> tuple[int, ...]:
        """Return the expected shape of a variable parameter."""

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

    @property
    def excitation_coordinates(self) -> FloatArray:
        """Default coordinate grid used by moving loads."""
        return np.arange(self.ndof, dtype=np.float64)

    def simulate(
        self,
        *,
        load: Load,
        sensors: Sequence[Sensor],
        duration: float,
        sampling_rate: float,
        seed: int | None = None,
    ) -> SimulationResult:
        """Simulate one fully described structural realization."""
        from dynaresp.simulation import simulate

        return simulate(
            system=self,
            load=load,
            sensors=sensors,
            duration=duration,
            sampling_rate=sampling_rate,
            seed=seed,
        )

    def generate_dataset(
        self,
        *,
        n_samples: int,
        vary: Mapping[str, object] | None = None,
        load: Load,
        sensors: Sequence[Sensor],
        duration: float,
        sampling_rate: float,
        output: str | Path | None = None,
        seed: int | None = None,
        workers: int = 1,
    ) -> StructuralDataset:
        """Generate an in-memory or incrementally stored structural dataset."""
        from dynaresp.datasets import DatasetRecipe

        recipe = DatasetRecipe(
            system=self,
            load=load,
            sensors=sensors,
            vary=vary or {},
            duration=duration,
            sampling_rate=sampling_rate,
        )
        return recipe.generate(
            n_samples=n_samples,
            output=output,
            seed=seed,
            workers=workers,
        )
