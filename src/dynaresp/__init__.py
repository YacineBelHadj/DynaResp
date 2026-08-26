"""Synthetic structural-dynamics datasets with selectable physical ground truth."""

from . import datasets, loads, sensors, systems
from .datasets import (
    Record,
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
from .types import CaseValue

__all__ = [
    "Beam",
    "CaseValue",
    "MDOFSystem",
    "Record",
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
