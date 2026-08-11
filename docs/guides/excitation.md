# Loads

<p class="lead">
Describe force in physical coordinates and time. The target system is solely
responsible for projecting that force into its generalized coordinates.
</p>

## Shared load representation

Every load produces a `LoadHistory`:

```python
history = load.generate(system, time, np.random.default_rng(42))

history.coordinates  # (n_coordinates,)
history.values  # (n_coordinates, n_time)
history.description  # JSON-compatible load definition
```

```mermaid
flowchart LR
    L[Load] --> H[LoadHistory]
    H -->|MDOF coordinate lookup| M[MDOF generalized force]
    H -->|Beam shape functions| B[Beam modal force]
```

Loads are organized by behavior rather than target system:

- `loads.point`: fixed-location loads;
- `loads.moving`: moving-contact models;
- `loads.function`: custom callback loads.

## Choose a load

| Load | Use case | Spatial behavior | Random |
| --- | --- | --- | --- |
| `WhiteNoise` | Ambient or broadband excitation | One location | Yes |
| `Harmonic` | Rotating equipment, sine testing | One location | No |
| `Impulse` | Idealized hammer input | One location | No |
| `Chirp` | Controlled frequency sweep | One location | No |
| `TimeSeries` | Measured or external force | One location | No |
| `MovingLoad` | Prescribed moving point force | Moving contact | No |
| `TwoWheelLoad` | Two-axle traffic idealization | Two moving contacts | No |
| `RunnerLoad` | Successive foot contacts | Intermittent moving contacts | No |
| `FunctionLoad` | User-defined force field | Arbitrary | Optional |

## Fixed-location loads

Use `dof` for an MDOF system and `position` for a beam:

=== "MDOF"

    ```python
    from dynaresp import loads

    load = loads.Harmonic(
        dof=0,
        amplitude=10.0,
        frequency=2.0,
        phase=0.0,
    )
    ```

=== "Beam"

    ```python
    from dynaresp import loads

    load = loads.Harmonic(
        position=2.5,
        amplitude=100.0,
        frequency=3.0,
    )
    ```

Providing both `dof` and `position` is an error. Omitting both selects DOF 0.

### Measured time series

Provide values on the simulation time grid:

```python
load = loads.TimeSeries(dof=0, values=force_values)
```

Or provide source sample times and let DynaResp interpolate:

```python
load = loads.TimeSeries(
    dof=0,
    values=[0.0, 1.0, 0.0],
    sample_times=[0.0, 0.5, 1.0],
    scale=2.0,
)
```

Values outside the supplied time range are zero.

## Compose loads

Use addition to superpose load definitions:

```python
combined = loads.WhiteNoise(dof=0, rms=5.0) + loads.Harmonic(
    dof=1, amplitude=10.0, frequency=2.0
)
```

Each child load receives an independent random generator. Their histories are
concatenated and the system sums repeated coordinates during projection.

## Custom force functions

`FunctionLoad` passes one structured dataclass to the callback:

```python
import numpy as np

from dynaresp import factory, loads


def distributed_force(inputs: loads.ForceInput) -> np.ndarray:
    spatial_shape = np.sin(np.pi * inputs.coordinates / 5.0)
    time_history = np.sin(2.0 * np.pi * 2.0 * inputs.time)
    return spatial_shape[:, None] * time_history[None, :]


custom_load = loads.FunctionLoad(distributed_force)
factory.force_functions[custom_load.function_name] = distributed_force
```

`ForceInput` contains validated `time`, `coordinates`, and `rng` values. The
callback must return a finite `(coordinates, time)` matrix. Registration is
required only when reconstructing the load from serialized configuration.

## Moving point load

```python
moving = loads.MovingLoad(
    value=-4000.0,
    speed=2.5,
    start_position=0.0,
    start_time=0.0,
)
```

When a contact lies between adjacent coordinates, its force is shared linearly
between them while preserving the total applied force.

## Two wheels

```python
vehicle = loads.TwoWheelLoad(
    front_load=-4000.0,
    rear_load=-3500.0,
    speed=2.5,
    wheel_spacing=1.25,
    start_position=1.25,
)
```

While both wheels are on the coordinate domain, the force field contains two
spatial contacts separated by `wheel_spacing`. During entry and exit, one
wheel may legitimately be outside the domain.

This prescribed-force model does not include suspension, road roughness, or
vehicle-structure interaction.

## Runner contacts

```python
runner = loads.RunnerLoad(
    mass=75.0,
    speed=3.2,
    step_frequency=2.6,
    contact_duration=0.22,
)
```

Each footfall is a finite half-sine pulse at a fixed contact location. Contact
duration cannot exceed the step period. Pulse impulse is selected so the
long-term average vertical force equals body weight.

## Inspect a load before simulation

```python
import numpy as np

time = np.arange(0.0, 3.0, 0.01)
history = vehicle.generate(beam, time, np.random.default_rng(42))

assert history.values.shape == (beam.node_positions.size, time.size)
```

Inspecting `history.values` as a space-time field is preferable to immediately
summing over coordinates, especially for moving-contact validation.
