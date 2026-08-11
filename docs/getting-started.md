# Quickstart

<p class="lead">
Build one structural model, excite it, measure the response, and inspect the
physical ground truth in a few minutes.
</p>

## 1. Define the system

This three-story shear building produces one generalized coordinate per floor:

```python
from dynaresp import loads, sensors, systems

system = systems.ShearBuilding(
    masses=[1000.0, 900.0, 800.0],
    stiffnesses=[1.0e6, 8.0e5, 6.0e5],
    damping_ratio=0.02,
    labels=["floor_1", "floor_2", "floor_3"],
)
```

Inspect the assembled physics before simulation:

```python
print(system.M)  # Mass matrix
print(system.C)  # Damping matrix
print(system.K)  # Stiffness matrix
print(system.modal_analysis().frequencies_hz)
```

## 2. Define the load and sensors

MDOF positions are integer DOF indices. Here, white noise acts on the first
floor and acceleration is measured on all floors:

```python
load = loads.WhiteNoise(dof=0, rms=10.0)
sensors_layout = [
    sensors.Accelerometer(position=0),
    sensors.Accelerometer(position=1),
    sensors.Accelerometer(
        position=2,
        noise=sensors.GaussianNoise(snr_db=30.0),
    ),
]
```

The noise effect is applied after the clean structural response is computed.

## 3. Run the simulation

```python
result = system.simulate(
    load=load,
    sensors=sensors_layout,
    duration=10.0,
    sampling_rate=100.0,
    seed=42,
)
```

The result uses `(channel, time)` for measured signals and `(DOF, time)` for
state histories:

| Field | Shape | Meaning |
| --- | --- | --- |
| `result.time` | `(1000,)` | Shared time coordinate |
| `result.signal` | `(3, 1000)` | Measurements after sensor effects |
| `result.clean_signal` | `(3, 1000)` | Measurements before sensor effects |
| `result.displacement` | `(3, 1000)` | Generalized displacement |
| `result.velocity` | `(3, 1000)` | Generalized velocity |
| `result.acceleration` | `(3, 1000)` | Generalized acceleration |
| `result.force` | `(3, 1000)` | Generalized force |

## 4. Check the result

```python
import numpy as np

assert result.signal.shape == (3, 1000)
assert np.all(np.isfinite(result.signal))
assert not np.array_equal(result.signal, result.clean_signal)
```

The generating physics is attached to the same object:

```python
result.mass_matrix
result.damping_matrix
result.stiffness_matrix
result.frequencies
result.mode_shapes
result.system_properties
result.load_properties
result.sensor_properties
```

## 5. Turn the setup into a dataset

Vary physical and load parameters with reproducible distributions:

```python
from dynaresp import LogUniform, Uniform

dataset = system.generate_dataset(
    n_samples=8,
    vary={
        "masses": Uniform(800.0, 1200.0),
        "stiffnesses": LogUniform(5.0e5, 2.0e6),
        "load.rms": Uniform(5.0, 20.0),
    },
    load=load,
    sensors=sensors_layout,
    duration=2.0,
    sampling_rate=100.0,
    seed=42,
)

sample = dataset[0]
print(sample.signal.shape)
print(sample.target)
print(sample.metadata["seed"])
```

Next, choose the guide that matches your work:

- [MDOF systems](guides/mdof.md)
- [Beam systems](guides/beam.md)
- [Loads](guides/excitation.md) and [sensors](guides/sensors.md)
- [Dataset generation](guides/studies.md)
