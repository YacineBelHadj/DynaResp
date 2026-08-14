# Simulation API

The caller configures both numerical axes:

```python
import dynaresp as dr
from dynaresp.simulation import simulate

dr.set_time_axis(time)
dr.set_position_axis(positions)

result = simulate(
    system=system,
    load=load,
    sensors=sensor_layout,
    seed=42,
)
```

::: dynaresp.set_time_axis

::: dynaresp.set_position_axis

::: dynaresp.simulation.simulate

::: dynaresp.simulation.SimulationResult
