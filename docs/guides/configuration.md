# Configuration and factories

<p class="lead">
Serialize component definitions as plain configuration and reconstruct them at
one explicit composition boundary.
</p>

## Configuration contract

Built-in systems, loads, sensors, effects, and distributions expose
JSON-compatible configuration:

```python
system_config = system.to_config()
load_config = load.to_config()
sensor_config = sensor.to_config()
recipe_config = recipe.to_config()
```

A recipe configuration has this shape:

```python
{
    "system": {"type": "ShearBuilding", ...},
    "load": {"type": "WhiteNoise", ...},
    "sensors": [{"type": "Accelerometer", ...}],
    "vary": {"damping_ratio": {"type": "uniform", ...}},
    "duration": 10.0,
    "sampling_rate": 100.0,
}
```

## Reconstruct a recipe

```python
from dynaresp import factory

config = recipe.to_config()
restored = factory.create_recipe(config)

assert restored.to_config() == config
```

`ComponentFactory` is intentionally the only module that knows every concrete
built-in type. Domain components do not import the factory or one another.

## Construct individual components

```python
restored_system = factory.create_system(system.to_config())
restored_load = factory.create_load(load.to_config())
restored_sensor = factory.create_sensor(sensor.to_config())
restored_effect = factory.create_effect(effect.to_config())
```

Unknown type names and invalid nested configuration raise clear errors during
construction.

## Custom component registries

Each factory instance owns public registries:

```python
from dynaresp import ComponentFactory

components = ComponentFactory()
components.system_types["MySystem"] = MySystem
components.load_types["MyLoad"] = MyLoad
components.sensor_types["MySensor"] = MySensor
components.effect_types["MyEffect"] = MyEffect
```

Custom constructors should accept the fields emitted by their `to_config()`
implementation.

## Register custom force functions

Python functions cannot be reconstructed safely from a string alone. Register
the exact function before creating a `FunctionLoad` from configuration:

```python
from dynaresp import ComponentFactory, loads

custom_load = loads.FunctionLoad(distributed_force)
config = custom_load.to_config()

components = ComponentFactory()
components.force_functions[custom_load.function_name] = distributed_force
restored_load = components.create_load(config)
```

The function name stored in configuration combines its module and qualified
name to reduce accidental collisions.

## Serialization limits

- Arbitrary parameter-sampling callables are described by name but cannot be
  reconstructed automatically.
- Custom force functions require explicit registry entries.
- Configuration describes definitions, not imported Python source code.
- Large measured time series are serialized as values; store them separately
  when configuration size matters.

These limits keep reconstruction explicit and avoid unsafe dynamic imports.
