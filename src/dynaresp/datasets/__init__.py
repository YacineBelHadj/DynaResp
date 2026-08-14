"""Dataset generation, samples, storage, and predefined benchmarks."""

from .core import StructuralDataset, StructuralSample
from .generation import Trial, generate_dataset
from .predefined import BeamDamage

__all__ = [
    "BeamDamage",
    "StructuralDataset",
    "StructuralSample",
    "Trial",
    "generate_dataset",
]
