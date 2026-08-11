"""Factories for constructing DynaResp components from configuration data."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .datasets.recipe import DatasetRecipe
from .distributions import Choice, LogUniform, Normal, Uniform
from .loads import (
    Chirp,
    ForceFunction,
    FunctionLoad,
    Harmonic,
    Impulse,
    Load,
    MovingLoad,
    RunnerLoad,
    SumLoad,
    TimeSeries,
    TwoWheelLoad,
    WhiteNoise,
)
from .sensors import (
    Accelerometer,
    Bias,
    Clipping,
    DisplacementSensor,
    Dropout,
    GaussianNoise,
    MeasurementEffect,
    Quantization,
    Sensitivity,
    Sensor,
    VelocitySensor,
)
from .systems import (
    BeamSystem,
    CantileverBeam,
    Damage,
    FixedFixedBeam,
    FixedPinnedBeam,
    FreeFreeBeam,
    MDOFSystem,
    ShearBuilding,
    SimplySupportedBeam,
    StructuralSystem,
)
from .validation import finite_float

Config = Mapping[str, object]


class ComponentFactory:
    """Build package components from their ``to_config`` representation.

    The registries are intentionally public so applications can add simple custom
    components without changing DynaResp's domain modules.
    """

    def __init__(self) -> None:
        self.system_types: dict[str, type[StructuralSystem]] = {
            system_type.__name__: system_type
            for system_type in (
                MDOFSystem,
                ShearBuilding,
                CantileverBeam,
                SimplySupportedBeam,
                FixedFixedBeam,
                FixedPinnedBeam,
                FreeFreeBeam,
            )
        }
        self.load_types: dict[str, type[Load]] = {
            load_type.__name__: load_type
            for load_type in (
                WhiteNoise,
                Harmonic,
                Impulse,
                Chirp,
                TimeSeries,
                MovingLoad,
                TwoWheelLoad,
                RunnerLoad,
                FunctionLoad,
                SumLoad,
            )
        }
        self.sensor_types: dict[str, type[Sensor]] = {
            sensor_type.__name__: sensor_type
            for sensor_type in (
                Sensor,
                Accelerometer,
                VelocitySensor,
                DisplacementSensor,
            )
        }
        self.effect_types: dict[str, type[MeasurementEffect]] = {
            effect_type.__name__: effect_type
            for effect_type in (
                GaussianNoise,
                Bias,
                Sensitivity,
                Clipping,
                Quantization,
                Dropout,
            )
        }
        self.force_functions: dict[str, ForceFunction] = {}

    @staticmethod
    def as_config(value: object, name: str = "config") -> Config:
        """Validate and return a component configuration mapping."""
        if not isinstance(value, Mapping):
            raise TypeError(f"{name} must be a mapping")
        return value

    @staticmethod
    def as_float(value: object, name: str) -> float:
        """Convert one scalar configuration value to a finite float."""
        return finite_float(name, value)

    @classmethod
    def unpack(cls, config: object) -> tuple[str, dict[str, object]]:
        """Extract a component type and its constructor arguments."""
        arguments = dict(cls.as_config(config))
        component_type = arguments.pop("type", None)
        if not isinstance(component_type, str) or not component_type:
            raise ValueError("component config requires a non-empty 'type'")
        return component_type, arguments

    def create_system(self, config: object) -> StructuralSystem:
        """Create a structural system."""
        component_type, arguments = self.unpack(config)
        try:
            constructor = self.system_types[component_type]
        except KeyError as error:
            raise ValueError(f"unknown system type {component_type!r}") from error

        if component_type == "MDOFSystem":
            attachments = arguments.pop("attachments", ())
        else:
            attachments = ()
        if attachments:
            if not isinstance(attachments, Sequence):
                raise TypeError("MDOFSystem attachments must be a sequence")
            system = MDOFSystem()
            for value in attachments:
                attachment = self.as_config(value, "attachment")
                system.attach_mass(
                    name=str(attachment["name"]),
                    mass=self.as_float(attachment["mass"], "attachment mass"),
                    to=str(attachment.get("to", "ground")),
                    stiffness=self.as_float(
                        attachment["stiffness"], "attachment stiffness"
                    ),
                    damping=self.as_float(
                        attachment.get("damping", 0.0), "attachment damping"
                    ),
                )
            return system

        if issubclass(constructor, BeamSystem):
            arguments.pop("boundary", None)
            damage_config = self.as_config(arguments.pop("damage", {}), "damage")
            arguments["damage"] = Damage(
                position=(
                    None
                    if damage_config.get("position") is None
                    else self.as_float(damage_config["position"], "damage position")
                ),
                severity=self.as_float(
                    damage_config.get("severity", 0.0), "damage severity"
                ),
            )
        return constructor(**arguments)

    def create_load(self, config: object) -> Load:
        """Create a load, including recursively composed sum loads."""
        component_type, arguments = self.unpack(config)
        try:
            constructor = self.load_types[component_type]
        except KeyError as error:
            raise ValueError(f"unknown load type {component_type!r}") from error

        if constructor is FunctionLoad:
            function_name = arguments.get("function")
            if not isinstance(function_name, str):
                raise TypeError("FunctionLoad function must be a registered name")
            try:
                arguments["function"] = self.force_functions[function_name]
            except KeyError as error:
                raise ValueError(
                    f"force function {function_name!r} is not registered"
                ) from error
        elif constructor is SumLoad:
            load_configs = arguments.get("loads")
            if not isinstance(load_configs, Sequence):
                raise TypeError("SumLoad loads must be a sequence")
            return SumLoad(tuple(self.create_load(item) for item in load_configs))
        return constructor(**arguments)

    def create_effect(self, config: object) -> MeasurementEffect:
        """Create a sensor measurement effect."""
        component_type, arguments = self.unpack(config)
        try:
            constructor = self.effect_types[component_type]
        except KeyError as error:
            raise ValueError(
                f"unknown measurement effect {component_type!r}"
            ) from error
        return constructor(**arguments)

    def create_sensor(self, config: object) -> Sensor:
        """Create a sensor and its ordered measurement effects."""
        component_type, arguments = self.unpack(config)
        try:
            constructor = self.sensor_types[component_type]
        except KeyError as error:
            raise ValueError(f"unknown sensor type {component_type!r}") from error

        arguments.pop("quantity", None)
        effect_configs = arguments.pop("effects", ())
        if not isinstance(effect_configs, Sequence):
            raise TypeError("sensor effects must be a sequence")
        effects = tuple(self.create_effect(item) for item in effect_configs)
        position = self.as_float(arguments.pop("position"), "sensor position")
        if arguments:
            raise TypeError(f"unknown sensor arguments: {sorted(arguments)}")
        return constructor(position=position, effects=effects)

    def create_variable(self, config: object) -> object:
        """Create a distribution or constant parameter specification."""
        component_type, arguments = self.unpack(config)
        if component_type == "uniform":
            return Uniform(
                self.as_float(arguments["low"], "uniform low"),
                self.as_float(arguments["high"], "uniform high"),
            )
        if component_type == "log_uniform":
            return LogUniform(
                self.as_float(arguments["low"], "log-uniform low"),
                self.as_float(arguments["high"], "log-uniform high"),
            )
        if component_type == "normal":
            return Normal(
                self.as_float(arguments["mean"], "normal mean"),
                self.as_float(
                    arguments["standard_deviation"], "normal standard deviation"
                ),
            )
        if component_type == "choice":
            values = arguments["values"]
            if not isinstance(values, Sequence):
                raise TypeError("choice values must be a sequence")
            return Choice(values)
        if component_type == "constant":
            return arguments["value"]
        if component_type == "callable":
            raise ValueError("callable variables cannot be reconstructed from config")
        raise ValueError(f"unknown variable type {component_type!r}")

    def create_recipe(self, config: object) -> DatasetRecipe:
        """Create a complete dataset recipe."""
        arguments = dict(self.as_config(config, "recipe config"))
        sensors = arguments.get("sensors")
        variables = arguments.get("vary", {})
        if not isinstance(sensors, Sequence):
            raise TypeError("recipe sensors must be a sequence")
        if not isinstance(variables, Mapping):
            raise TypeError("recipe vary must be a mapping")
        return DatasetRecipe(
            system=self.create_system(arguments["system"]),
            load=self.create_load(arguments["load"]),
            sensors=tuple(self.create_sensor(item) for item in sensors),
            vary={
                str(name): self.create_variable(variable)
                for name, variable in variables.items()
            },
            duration=self.as_float(arguments["duration"], "recipe duration"),
            sampling_rate=self.as_float(
                arguments["sampling_rate"], "recipe sampling rate"
            ),
        )


factory = ComponentFactory()
