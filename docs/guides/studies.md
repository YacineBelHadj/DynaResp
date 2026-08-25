# Dataset generation

<p class="lead">
Build each structural realization in ordinary Python. You supply one parameter
mapping per realization; DynaResp runs the builders and stores the complete
response together with those case values.
</p>

## Define cases and builders

System and load builders receive an ordinary mapping and decide what to
construct. A separate case builder can create random values explicitly with
the deterministic NumPy generator supplied for each sample.

```python
import numpy as np

import dynaresp as dr

time = np.arange(1000) / 100.0
positions = np.arange(3)


def build_case(rng):
    return {
        "masses": rng.uniform(800.0, 1200.0, size=3),
        "stiffnesses": np.exp(rng.uniform(np.log(5.0e5), np.log(2.0e6), size=3)),
        "damping_ratio": rng.uniform(0.005, 0.03),
        "load_rms": np.exp(rng.uniform(np.log(5.0), np.log(20.0))),
    }


def build_system(case):
    return dr.ShearBuilding(
        masses=np.asarray(case["masses"], dtype=float),
        stiffnesses=np.asarray(case["stiffnesses"], dtype=float),
        damping_ratio=float(case["damping_ratio"]),
    )


def build_load(case):
    return dr.loads.WhiteNoise(
        position=0,
        rms=float(case["load_rms"]),
    )
```

The same case is passed to `build_system` and then `build_load`. This makes
conditional and coupled definitions straightforward without hiding how values
were chosen.

## Generate the data

```python
layout = [dr.sensors.Accelerometer(position=i) for i in range(3)]

dataset = dr.generate_dataset(
    n_samples=10_000,
    case_builder=build_case,
    system_builder=build_system,
    load_builder=build_load,
    sensors=layout,
    time=time,
    positions=positions,
    seed=42,
    workers=4,
)
```

`system_builder` must return a `StructuralSystem`; `load_builder` must return a
`Load`. Every numeric case value becomes a `sample.target` entry and is stored
under `parameters/`. Sensors are supplied directly; case generation,
stochastic loads, and effects use a reproducible per-sample generator derived
from the dataset `seed`.

Builders receive the same plain dictionary in pipeline order: system first,
then load. A builder can add a numeric derived value, and every later stage sees
it. The final augmented dictionary is stored as ground truth:

```python
def build_system(case):
    case["total_mass"] = float(np.sum(case["masses"]))
    return dr.ShearBuilding(case["masses"], case["stiffnesses"])


def build_load(case):
    # Added by build_system and later available as sample.target["total_mass"].
    return dr.loads.WhiteNoise(position=0, rms=0.01 * case["total_mass"])
```

DynaResp validates the dictionary's numeric contents when the case enters the
pipeline and again before storage, but does not inspect which builder uses each
value.

`case_builder` is called once per sample and must return a numeric mapping. It
is mutually exclusive with `cases` and requires `n_samples`. Use it for random
or correlated studies that should stream without first allocating a case list.

## Controlled variability without a distribution

Use `cases` when you want chosen values rather than samples from a probability
distribution. Each mapping describes exactly one realization.

```python
cases = [
    {"mass_scale": 0.90, "stiffness_scale": 0.80, "load_rms": 5.0},
    {"mass_scale": 1.00, "stiffness_scale": 1.00, "load_rms": 10.0},
    {"mass_scale": 1.10, "stiffness_scale": 1.20, "load_rms": 15.0},
]


def controlled_system(case):
    mass_scale = float(case["mass_scale"])
    stiffness_scale = float(case["stiffness_scale"])
    return dr.ShearBuilding(
        masses=np.array([1000.0, 900.0, 800.0]) * mass_scale,
        stiffnesses=np.array([1.0e6, 8.0e5, 6.0e5]) * stiffness_scale,
    )


def controlled_load(case):
    return dr.loads.WhiteNoise(
        position=0,
        rms=float(case["load_rms"]),
    )


dataset = dr.generate_dataset(
    cases=cases,
    system_builder=controlled_system,
    load_builder=controlled_load,
    sensors=layout,
    time=time,
    positions=positions,
    seed=42,
)
```

`n_samples` is inferred from `cases`. Every case must contain the same names
and value shapes so the stored arrays remain rectangular.

For a full factorial design, construct the cases with `parameter_grid`:

```python
cases = dr.parameter_grid(
    mass_scale=[0.9, 1.0, 1.1],
    damping_ratio=[0.01, 0.02],
    load_rms=[5.0, 10.0],
)
```

This produces all 12 combinations in stable input order. Use a normal list of
mappings when factors are paired, correlated, conditional, or otherwise not a
Cartesian product.

## Full control with NumPy

Use the supplied NumPy generator for correlations, conditional models, or other
random designs. Put every value that should be retained as ground truth in the
returned mapping.

```python
covariance = np.array([[1.0, 0.7], [0.7, 1.0]])


def build_correlated_case(rng):
    return {
        "latent": rng.multivariate_normal([0.0, 0.0], covariance),
        "load_rms": 10.0,
    }


def build_correlated_system(case):
    latent = np.asarray(case["latent"], dtype=float)
    masses = 1000.0 + 80.0 * latent
    return dr.ShearBuilding(
        masses=masses,
        stiffnesses=[1.0e6, 8.0e5],
    )
```

Builders may contain arbitrary validation and branching. All cases in one
dataset must still contain the same parameter names and shapes and produce the
same response shapes, because the result is rectangular.

## In-memory and Zarr output

Without `output`, records are stacked in memory. For large studies, provide a
new Zarr path:

```python
dataset = dr.generate_dataset(
    n_samples=100_000,
    case_builder=build_case,
    system_builder=build_system,
    load_builder=build_load,
    sensors=layout,
    time=time,
    positions=positions,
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
