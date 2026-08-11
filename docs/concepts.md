# Core concepts

<p class="lead">
DynaResp separates physical definitions, numerical projection, simulation,
measurement, and storage so each component has one clear responsibility.
</p>

## Component boundaries

```mermaid
flowchart TB
    Load[Load definition] -->|LoadHistory: coordinates x time| Project
    System[StructuralSystem] --> Project[System-specific projection]
    Project -->|generalized force| Solve[State-space solver]
    System --> Solve
    Solve --> State[displacement / velocity / acceleration]
    State --> Observe[Sensor observation vectors]
    Sensor[Sensor definitions] --> Observe
    Observe --> Effects[Measurement effects]
    Effects --> Result[SimulationResult]
```

This division is intentional:

- A **load** describes force in physical coordinates and time.
- A **system** owns matrices, load projection, and observation vectors.
- A **sensor** selects displacement, velocity, or acceleration and applies
  measurement effects.
- The **simulation engine** coordinates these components and preserves the
  complete result.

## Coordinate semantics

The same public load and sensor APIs work across system families, but position
has a different interpretation:

| System | Position meaning | Example |
| --- | --- | --- |
| MDOF | Integer generalized-coordinate index | `dof=0`, `position=2` |
| Beam | Physical coordinate along the span | `position=2.5` |

Point loads use `dof` or `position`. Moving loads use the system's
`excitation_coordinates`. The system converts the resulting `LoadHistory` into
generalized force through `project_load()`.

## Array conventions

DynaResp keeps dimensions explicit and stable:

| Quantity | Convention |
| --- | --- |
| Load history | `(coordinates, time)` |
| Generalized force | `(DOF, time)` |
| State histories | `(DOF, time)` |
| Measured signal | `(sensor, time)` |
| Dataset signal | `(sample, sensor, time)` |
| Modal shapes | `(mode, position)` |

No automatic squeezing is performed for single-DOF or single-sensor systems.

## Clean and measured signals

Sensors follow a two-stage measurement model:

1. `measure_clean()` projects a state history to the sensor location.
2. `apply_effects()` applies noise, bias, sensitivity, clipping, quantization,
   or dropout in declared order.

Both `clean_signal` and `signal` are retained. Sensor effects never modify the
structural displacement, velocity, or acceleration histories.

## Configuration and reconstruction

Systems, loads, sensors, effects, distributions, and recipes provide
JSON-compatible configuration through `to_config()`. `ComponentFactory` is the
composition root that reconstructs built-in components from those definitions.

```python
from dynaresp import factory

config = recipe.to_config()
restored = factory.create_recipe(config)
```

Custom force functions require explicit registration because Python callables
cannot be safely reconstructed from JSON. See
[Configuration and factories](guides/configuration.md).

## Reproducible randomness

A dataset seed does not drive one shared mutable random stream. Each sample seed
is derived from the dataset seed and sample index. Loads, sensors, and effects
then receive child generators. Consequently:

- the same recipe and seed reproduce the same samples;
- changing `workers` does not change generated values;
- every stored sample records its effective seed.

Read [Reproducibility](guides/reproducibility.md) for the complete contract.
