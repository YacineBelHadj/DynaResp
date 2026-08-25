"""Synthetic structural-dynamics datasets with complete physical ground truth."""

from . import datasets, loads, sensors, systems
from .datasets import (
    StructuralDataset,
    StructuralSample,
    generate_dataset,
    parameter_grid,
)
from .simulation import SimulationResult, SimulationSpec, run_simulation
from .systems import (
    Beam,
    MDOFSystem,
    ShearBuilding,
)

__all__ = [
    "Beam",
    "MDOFSystem",
    "ShearBuilding",
    "SimulationResult",
    "SimulationSpec",
    "StructuralDataset",
    "StructuralSample",
    "datasets",
    "generate_dataset",
    "loads",
    "parameter_grid",
    "run_simulation",
    "sensors",
    "systems",
]
