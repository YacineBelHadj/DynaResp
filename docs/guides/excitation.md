# Loads

Every load has the same system-independent interface:

```python
import dynaresp as dr

dr.set_time_axis(time)
dr.set_position_axis(positions)
history = load.generate(seed=42)

history.time  # caller-supplied time axis
history.positions  # caller-supplied position axis
history.values  # shape: (n_positions, n_times)
```

Fixed loads use one `position` argument for both MDOF systems and beams:

```python
load = loads.Harmonic(position=0, amplitude=10.0, frequency=2.0)
```

The supplied location is placed at the nearest point on `positions`. Moving
loads are treated the same way at every time sample. Consequently, a two-wheel
load contains at most two nonzero spatial samples in each time column.

```python
vehicle = loads.TwoWheelLoad(
    front_load=-4000.0,
    rear_load=-3500.0,
    speed=2.5,
    wheel_spacing=1.25,
)

dr.set_time_axis(np.arange(600) / 200)
dr.set_position_axis(np.linspace(0.0, 5.0, 101))
history = vehicle.generate()
```

Use `load.generate(time, positions)` when one load needs axes different from
the configured defaults.

Available loads are `WhiteNoise`, `Harmonic`, `Impulse`, `Chirp`,
`TimeSeries`, `MovingLoad`, `TwoWheelLoad`, `RunnerLoad`, and `FunctionLoad`.
Loads can be added; their fields are summed on the same axes.

Custom functions receive the axes and a random generator:

```python
def force(inputs: loads.ForceInput) -> np.ndarray:
    spatial = np.sin(np.pi * inputs.positions / inputs.positions[-1])
    temporal = np.sin(2 * np.pi * 2.0 * inputs.time)
    return spatial[:, None] * temporal[None, :]


custom = loads.FunctionLoad(force)
```
