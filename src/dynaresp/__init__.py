"""Synthetic structural-dynamics datasets with complete physical ground truth."""

from . import datasets, loads, sensors, systems
from .axes import set_position_axis, set_time_axis
from .datasets import (
    StructuralDataset,
    StructuralSample,
    Trial,
    generate_dataset,
)
from .simulation import SimulationResult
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
    "StructuralDataset",
    "StructuralSample",
    "Trial",
    "datasets",
    "generate_dataset",
    "loads",
    "sensors",
    "set_position_axis",
    "set_time_axis",
    "systems",
]
