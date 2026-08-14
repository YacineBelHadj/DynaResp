# Dataset generation

<p class="lead">
Build each structural realization in ordinary Python. DynaResp supplies a
seeded trial, runs the simulation, and stores the complete response and the
parameters recorded by that trial.
</p>

## Define the builders

The API follows the same basic pattern as an Optuna objective: your functions
receive a `Trial` and decide what to construct.

```python
import numpy as np

import dynaresp as dr

dr.set_time_axis(np.arange(1000) / 100.0)
dr.set_position_axis(np.arange(3))


def build_system(trial: dr.Trial) -> dr.ShearBuilding:
    masses = [trial.suggest_float(f"mass_{floor}", 800.0, 1200.0) for floor in range(3)]
    stiffnesses = [
        trial.suggest_float(
            f"stiffness_{floor}",
            5.0e5,
            2.0e6,
            log=True,
        )
        for floor in range(3)
    ]
    return dr.ShearBuilding(
        masses=masses,
        stiffnesses=stiffnesses,
        damping_ratio=trial.suggest_float(
            "damping_ratio",
            0.005,
            0.03,
        ),
    )


def build_load(trial: dr.Trial) -> dr.loads.WhiteNoise:
    return dr.loads.WhiteNoise(
        position=0,
        rms=trial.suggest_float("load_rms", 5.0, 20.0, log=True),
    )
```

The same `Trial` is passed to `build_system` and then `build_load`. This makes
conditional and coupled definitions straightforward: the builders can share
ordinary helper functions and the same random generator.

## Generate the data

```python
layout = [dr.sensors.Accelerometer(position=i) for i in range(3)]

dataset = dr.generate_dataset(
    n_samples=10_000,
    system_builder=build_system,
    load_builder=build_load,
    sensors=layout,
    seed=42,
    workers=4,
)
```

`system_builder` must return a `StructuralSystem`; `load_builder` must return a
`Load`. Sensors are supplied directly and their stochastic effects receive an
independent deterministic stream for every sample.

## Trial methods

`Trial` provides a deliberately small Optuna-like interface:

| Method | Result |
| --- | --- |
| `suggest_float(name, low, high)` | Linear uniform float |
| `suggest_float(name, low, high, log=True)` | Log-uniform float |
| `suggest_int(name, low, high)` | Integer including both bounds |
| `suggest_categorical(name, choices)` | One numeric choice |
| `record(name, value)` | Store a custom numeric scalar or array |
| `rng` | The sample's NumPy generator |

All suggested and recorded values become `sample.target` entries and are also
stored under `parameters/` in the dataset.

## Full control with NumPy

Use `trial.rng` for correlations, conditional models, or distributions that do
not fit the suggestion helpers. Call `record` for values that must be retained
as ground truth.

```python
def build_correlated_system(trial: dr.Trial) -> dr.ShearBuilding:
    covariance = np.array([[1.0, 0.7], [0.7, 1.0]])
    latent = trial.rng.multivariate_normal([0.0, 0.0], covariance)
    trial.record("latent", latent)

    masses = 1000.0 + 80.0 * latent
    return dr.ShearBuilding(
        masses=masses,
        stiffnesses=[1.0e6, 8.0e5],
    )
```

Builders may contain arbitrary validation and branching. All samples in one
dataset must still produce the same response shapes and record the same
parameter names, because the result is a rectangular dataset.

## In-memory and Zarr output

Without `output`, records are stacked in memory. For large studies, provide a
new Zarr path:

```python
dataset = dr.generate_dataset(
    n_samples=100_000,
    system_builder=build_system,
    load_builder=build_load,
    sensors=layout,
    output="data/building.zarr",
    seed=42,
    workers=8,
)
```

Samples are committed in index order with a bounded worker buffer. Reopen the
lazy dataset without rerunning the builders:

```python
dataset = dr.StructuralDataset.open("data/building.zarr")
sample = dataset[500]
```

## Inspect and export

```python
sample = dataset[0]

sample.signal
sample.clean_signal
sample.target
sample.system
sample.modal
sample.load
sample.metadata
```

Machine-learning and analysis views remain available:

```python
torch_dataset = dataset.to_torch(
    inputs="signal",
    targets="damping_ratio",
    extras=["frequencies", "stiffness_matrix"],
)
labeled = dataset.to_xarray()
properties = dataset.properties()
```

## Versioned beam-damage benchmark

```python
from dynaresp.datasets import BeamDamage

train = BeamDamage(
    root="data",
    split="train",
    version="1.0",
    generate=True,
)
```

This predefined dataset uses the same public builder API and fixed seeds. Its
beam targets include `damaged_element` and `stiffness_reduction`; inspect
`sample.target` for the complete parameter set.
