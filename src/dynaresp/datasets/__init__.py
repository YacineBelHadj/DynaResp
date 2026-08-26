"""Generate controlled structural populations and consume their ground truth.

Pass explicit ``cases``, optionally built with :func:`parameter_grid`, to define
every realization. :class:`StructuralDataset` provides the same sample interface
for in-memory and lazy Zarr-backed results.
"""

from .core import StructuralDataset, StructuralSample
from .generation import Record, generate_dataset, parameter_grid
from .predefined import BeamDamage

__all__ = [
    "BeamDamage",
    "Record",
    "StructuralDataset",
    "StructuralSample",
    "generate_dataset",
    "parameter_grid",
]
