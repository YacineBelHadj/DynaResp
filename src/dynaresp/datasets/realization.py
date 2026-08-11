"""Construction of sampled systems and loads for dataset recipes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from dynaresp.distributions import sample_variable
from dynaresp.loads import Load
from dynaresp.systems import StructuralSystem


@dataclass(frozen=True)
class Realization:
    """Concrete components and sampled parameters for one simulation."""

    system: StructuralSystem
    load: Load
    parameters: dict[str, object]


class RealizationFactory:
    """Create independent system and load realizations from variable specs."""

    load_prefix = "load."
    sensor_prefix = "sensors."

    def __init__(
        self,
        system: StructuralSystem,
        load: Load,
        variables: Mapping[str, object] | None = None,
    ) -> None:
        if not isinstance(system, StructuralSystem):
            raise TypeError("system must implement StructuralSystem")
        if not isinstance(load, Load):
            raise TypeError("load must implement Load")
        resolved_variables = dict(variables or {})
        if any(not isinstance(name, str) or not name for name in resolved_variables):
            raise ValueError("variable names must be non-empty strings")
        self.system = system
        self.load = load
        self.variables = resolved_variables
        self.variable_shapes = {
            name: self.parameter_shape(name) for name in self.variables
        }

    def parameter_shape(self, name: str) -> tuple[int, ...]:
        """Return the expected sample shape for a qualified parameter name."""
        if name.startswith(self.load_prefix):
            return self.load.parameter_shape(name.removeprefix(self.load_prefix))
        if name.startswith(self.sensor_prefix):
            raise NotImplementedError(
                "sensor configuration variation is not yet supported; sensor noise "
                "is independently realized for every sample"
            )
        return self.system.parameter_shape(name)

    def create(self, rng: np.random.Generator) -> Realization:
        """Sample parameters and create an independent system/load pair."""
        sampled: dict[str, object] = {}
        system_parameters: dict[str, object] = {}
        load_parameters: dict[str, object] = {}
        for name, variable in self.variables.items():
            value = sample_variable(variable, rng, self.variable_shapes[name])
            sampled[name] = value
            if name.startswith(self.load_prefix):
                load_parameters[name.removeprefix(self.load_prefix)] = value
            else:
                system_parameters[name] = value
        return Realization(
            system=self.system.with_parameters(system_parameters),
            load=self.load.with_parameters(load_parameters),
            parameters=sampled,
        )
