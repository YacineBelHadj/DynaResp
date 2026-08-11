"""Compatibility imports for load classes split by spatial behavior."""

from .function import ForceFunction, ForceInput, FunctionLoad
from .moving import MovingLoad, RunnerLoad, TwoWheelLoad
from .point import Chirp, Harmonic, Impulse, TimeSeries, WhiteNoise

__all__ = [
    "Chirp",
    "ForceFunction",
    "ForceInput",
    "FunctionLoad",
    "Harmonic",
    "Impulse",
    "MovingLoad",
    "RunnerLoad",
    "TimeSeries",
    "TwoWheelLoad",
    "WhiteNoise",
]
