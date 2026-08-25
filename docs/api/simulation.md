# Simulation API

The explicit API puts all inputs for one run in a validated specification:

```python
from dynaresp import SimulationSpec, run_simulation

spec = SimulationSpec(
    system=system,
    load=load,
    sensors=tuple(sensor_layout),
    time=time,
    positions=positions,
)
result = run_simulation(spec, seed=42)
```

::: dynaresp.simulation.SimulationSpec

::: dynaresp.simulation.run_simulation

::: dynaresp.simulation.SimulationResult
