"""Structural models."""

from .beam import Beam
from .mdof import MDOF, MassesInSeries

__all__ = ["MDOF", "Beam", "MassesInSeries"]
