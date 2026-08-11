# Simulation results

<p class="lead">
Run one complete system-load-sensor definition and retain both the measured
signals and every physical quantity used to generate them.
</p>

## Time grid

`TimeGrid` is the single sampling contract used by simulations and dataset
recipes:

```python
from dynaresp import TimeGrid

grid = TimeGrid(duration=5.0, sampling_rate=200.0)

print(grid.sample_count)  # 1000
print(grid.values.shape)  # (1000,)
```

The grid starts at zero and does not include the endpoint. Duration and rate
must produce at least two samples.

## Run a simulation

```python
result = system.simulate(
    load=load,
    sensors=sensor_layout,
    duration=5.0,
    sampling_rate=200.0,
    seed=42,
)
```

The high-level method delegates to `dynaresp.simulation.simulate()`. Both entry
points use the same engine.

## Execution sequence

1. Validate the system, load, sensors, and time grid.
2. Generate the physical `LoadHistory`.
3. Project the load into generalized coordinates.
4. Solve the second-order linear system through a state-space representation.
5. Observe displacement, velocity, or acceleration at each sensor.
6. Apply measurement effects with independent random streams.
7. Calculate modal properties and assemble `SimulationResult`.

## Result fields

| Field | Shape | Description |
| --- | --- | --- |
| `time` | `(time,)` | Uniform sampling coordinate |
| `signal` | `(sensor, time)` | Measurements after effects |
| `clean_signal` | `(sensor, time)` | Measurements before effects |
| `displacement` | `(DOF, time)` | Generalized displacement |
| `velocity` | `(DOF, time)` | Generalized velocity |
| `acceleration` | `(DOF, time)` | Generalized acceleration |
| `force` | `(DOF, time)` | Projected generalized force |
| `load_coordinates` | `(coordinate,)` | Physical load coordinates |
| `load_values` | `(coordinate, time)` | Physical load field |
| `mass_matrix` | `(DOF, DOF)` | Generating mass matrix |
| `damping_matrix` | `(DOF, DOF)` | Generating damping matrix |
| `stiffness_matrix` | `(DOF, DOF)` | Generating stiffness matrix |
| `frequencies` | `(mode,)` | Natural frequencies in hertz |
| `mode_shapes` | `(mode, position)` | Physical mode shapes |
| `mode_shape_positions` | `(position,)` | Mode-shape coordinate |

Configuration is stored separately in `system_properties`, `load_properties`,
and `sensor_properties`.

## Simulate without sensors

An empty sensor list is valid when only the structural response is needed:

```python
result = system.simulate(
    load=load,
    sensors=[],
    duration=5.0,
    sampling_rate=200.0,
)

assert result.signal.shape == (0, 1000)
```

State histories, forces, matrices, and modes remain available.

## Numerical assumptions

The solver assumes a linear, time-invariant second-order system:

\[
M\ddot{u}(t) + C\dot{u}(t) + Ku(t) = f(t).
\]

The mass matrix must be positive definite. Initial displacement and velocity
are currently zero. Loads are sampled on a uniform time grid and passed to the
state-space solver without input interpolation.
