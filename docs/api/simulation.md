# Simulation API

The simulation layer connects one structural system, one load, and an optional
sensor sequence. Most applications call `simulate` directly or construct a
`TimeGrid` and pass it through a dataset recipe.

```python
from dynaresp.simulation import TimeGrid, simulate

time = TimeGrid(duration=10.0, sampling_rate=200.0)
result = simulate(
    system=system,
    load=load,
    sensors=sensor_layout,
    duration=time.duration,
    sampling_rate=time.sampling_rate,
    seed=42,
)
```

Array shapes and solver assumptions are documented in the
[simulation guide](../guides/simulation.md).

## Time discretization

::: dynaresp.simulation.TimeGrid

## Solver

::: dynaresp.simulation.simulate

## Results

::: dynaresp.simulation.SimulationResult
