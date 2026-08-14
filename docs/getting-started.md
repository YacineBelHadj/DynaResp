# Quickstart

DynaResp uses caller-defined numerical axes. Like MLflow's URI settings,
`set_time_axis` and `set_position_axis` establish process-wide defaults that
loads, simulations, and datasets reuse.

```python
import numpy as np

import dynaresp as dr

time = np.arange(1000, dtype=float) / 100.0
positions = np.arange(3, dtype=float)
dr.set_time_axis(time)
dr.set_position_axis(positions)

system = dr.systems.ShearBuilding(
    masses=[1000.0, 900.0, 800.0],
    stiffnesses=[1.0e6, 8.0e5, 6.0e5],
    damping_ratio=0.02,
)

result = system.simulate(
    load=dr.loads.WhiteNoise(position=0, rms=10.0),
    sensors=[dr.sensors.Accelerometer(position=i) for i in positions],
    seed=42,
)
```

`result.time` and `result.positions` are copies of the supplied axes.
`result.load_values` has shape `(positions, time)`, while `result.force` is the
projected generalized force with shape `(DOF, time)`.

The same axes are passed to dataset generation:

```python
def build_system(trial: dr.Trial) -> dr.ShearBuilding:
    return dr.ShearBuilding(
        masses=[trial.suggest_float(f"mass_{i}", 800.0, 1200.0) for i in range(3)],
        stiffnesses=[1.0e6, 8.0e5, 6.0e5],
    )


def build_load(_trial: dr.Trial) -> dr.loads.WhiteNoise:
    return dr.loads.WhiteNoise(position=0, rms=10.0)


dataset = dr.generate_dataset(
    n_samples=100,
    system_builder=build_system,
    load_builder=build_load,
    sensors=[dr.sensors.Accelerometer(position=i) for i in positions],
    seed=42,
)
```

Passing `time=` or `positions=` directly to a call overrides the configured
axis for that call.

Continue with [loads](guides/excitation.md), the
[finite-element beam](guides/beam.md), or
[dataset generation](guides/studies.md).
