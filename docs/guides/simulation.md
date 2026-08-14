# Simulation

Define the axes outside the simulation:

```python
import dynaresp as dr

dr.set_time_axis(time)
dr.set_position_axis(positions)

result = system.simulate(
    load=load,
    sensors=sensor_layout,
    seed=42,
)
```

`time` must be finite, strictly increasing, and uniformly sampled. `positions`
must be finite and strictly increasing. Neither axis is generated or inferred.
An explicit `time=` or `positions=` argument overrides its configured default.

The result stores:

| Field | Shape |
| --- | --- |
| `time` | `(time,)` |
| `positions` | `(position,)` |
| `load_values` | `(position, time)` |
| `force` | `(DOF, time)` |
| `displacement`, `velocity`, `acceleration` | `(DOF, time)` |
| `signal`, `clean_signal` | `(sensor, time)` |
| `mode_shapes` | `(mode, position)` |

The model is linear and time invariant:

\[
M\ddot{u}(t) + C\dot{u}(t) + Ku(t) = f(t).
\]

Inputs are held constant between time samples. Initial displacement and
velocity are zero.
