# Dataset generation

<p class="lead">
Build each structural realization in ordinary Python. You supply one parameter
mapping per realization; DynaResp runs the complete simulation and records only
the result fields and case values you select.
</p>

Run the [interactive Molab example](https://molab.marimo.io/github/YacineBelHadj/DynaResp/blob/ac4d4442991a0a986d261018fba37731eb644ba9/examples/molab/explore_dynaresp.py)
to explore MDOF and beam models under varying temperature and excitation.
Inspect the axes, force matrix, signals, natural frequencies, and mode shapes;
verify cache reuse; and measure Zarr batch loading with PyTorch. It starts with
64 records and contains no model training. Select **Server** in Molab to execute it.

## Define a system and force together with Optuna

Install the optional dependency with `pip install "dynaresp[optuna]"`.
Pass one function to `make_case` to sample conditions and return
both the structural model and its excitation. This example applies a harmonic
force to the second mass. Its amplitude and the spring stiffness both depend
on the sampled temperature. The two coefficients illustrate a user-defined law.

```python
import numpy as np
import dynaresp as dr

time = np.arange(500) / 100.0  # seconds
positions = np.array([0, 1])  # MDOF indices


def make_case(trial):
    temperature = trial.suggest_float("temperature_C", 0.0, 40.0)
    frequency = trial.suggest_float("frequency_Hz", 1.0, 5.0)
    delta = temperature - 20.0
    stiffness = 3000.0 * (1.0 - 0.002 * delta)
    system = dr.ShearBuilding([2.0, 1.0], [stiffness, 2000.0], damping_ratio=0.02)
    force = np.zeros((positions.size, time.size))
    force[1] = (10.0 + 0.1 * delta) * np.sin(2 * np.pi * frequency * time)
    return system, force


dataset = dr.generate_dataset(
    make_case=make_case,
    n_samples=10,
    time=time,
    positions=positions,
    sensors=[dr.sensors.Accelerometer(position=1)],
    record=[
        dr.Record.signal,
        dr.Record.case_parameter,
        dr.Record.load.values,
        dr.Record.time,
        dr.Record.positions,
    ],
    seed=42,
)
```

For a beam, return a `dr.Beam` and use physical positions along the span.
Each matrix row is a load at one reporting position and each column is a
timestamp. You can also return a DynaResp `Load` to use an exact moving
point force. Set `output="data/run.zarr"` to stream simulations to disk.

DynaResp calls the function with a native Optuna trial in sample order using
a seeded random sampler. Workers can simulate the resulting cases in parallel.
The Optuna study keeps the sampled trial history in memory. When recording case
parameters, suggest the same names in every trial. Numeric choices keep their
values. Choices containing strings, booleans, or `None` are stored as integer
indices into `dataset.metadata["categorical_choices"][name]`.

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
    record=[
        dr.Record.signal,
        dr.Record.modal_parameter.frequencies_hz,
        dr.Record.case_parameter,
        dr.Record.time,
        dr.Record.positions,
        dr.Record.metadata.seed,
        dr.Record.metadata.generation,
    ],
    storage_dtype=np.float32,
    seed=42,
    workers=4,
    progress=True,
)
```

`system_builder` must return a `StructuralSystem`; `load_builder` must return a
`Load`. Sensors are supplied directly; case generation, stochastic loads, and
effects use a reproducible per-sample generator derived from the dataset
`seed`.

Set `progress=True` to display completed samples with `tqdm`; it works with
both serial and parallel generation.

## Select recorded fields

`record` is required. It accepts typed leaf fields from `Record`, grouped into
`response`, `system_parameter`, `modal_parameter`, `load`, and `metadata`
families. The family objects are namespaces, not selectors: use
`Record.system_parameter.mass_matrix`, for example, rather than
`Record.system_parameter`. See the [schema reference](schema.md) for the full
selector tree and shapes.

`Record.case_parameter` selects every numeric value in the final case mapping.
Those values are stored once under `parameters/` and exposed through both the
parameter and target views. Without that selector, `sample.target` and
the parameter mappings are empty, and `parameters` is absent from
`sample.metadata`.

The selection happens after `run_simulation` has produced its normal float64
result. It reduces the retained in-memory or Zarr dataset, but it does not skip
solver work or change simulation precision. `storage_dtype` defaults to
`np.float64`; another NumPy floating dtype such as `np.float32` casts only
selected floating arrays. Integer case values and the per-sample seed keep
exact integer values in `int64` and `uint64` storage, respectively.

For example, a bridge-monitoring campaign can retain measured signals, modal
frequencies, cases, axes, and provenance without writing response histories,
load rasters, matrices, or mode shapes:

```python
bridge = dr.generate_dataset(
    cases=bridge_cases,
    system_builder=build_beam,
    load_builder=build_bridge_load,
    sensors=accelerometers,
    time=time_axis,
    positions=reporting_positions,
    record=[
        dr.Record.signal,
        dr.Record.modal_parameter.frequencies_hz,
        dr.Record.case_parameter,
        dr.Record.time,
        dr.Record.positions,
        dr.Record.metadata.seed,
        dr.Record.metadata.generation,
    ],
    storage_dtype=np.float32,
    output="data/bridge.zarr",
    seed=42,
    workers=4,
)
```

Builders receive the same plain dictionary in pipeline order: system first,
then load. A builder can add a numeric derived value, and every later stage sees
it. When `Record.case_parameter` is selected, the final augmented dictionary is
stored as ground truth:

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
    record=[
        dr.Record.signal,
        dr.Record.case_parameter,
    ],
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
random designs. Put every value that should be available to the builders in the
returned mapping; select `Record.case_parameter` when those values should also
be retained as ground truth.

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
dataset must still contain the same parameter names and shapes, and every
selected array must keep a stable shape because the stored result is rectangular.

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
    record=[
        dr.Record.signal,
        dr.Record.modal_parameter.frequencies_hz,
        dr.Record.case_parameter,
        dr.Record.time,
        dr.Record.positions,
        dr.Record.metadata.seed,
        dr.Record.metadata.generation,
    ],
    storage_dtype=np.float32,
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

### Reuse a generated dataset

Add `output="data/run.zarr"` and `cache_key="experiment-v1"` to your
`generate_dataset` call. The first call writes the store. A matching call
reopens it before drawing trials or simulating samples. Concurrent calls for
the same cache path wait for the writer. With `seed=None`, repeated calls
reuse the first random realization.

The cache checks the axes, sample count, exact case values, seed, sensor
configuration, fields, storage dtype, builder names, and DynaResp version.
Your key identifies the implementation of the builders, captured values, and
any files or other inputs they read. Use a new key and output path when you
change those inputs. A mismatch raises an error and preserves the store.
To train on an existing store from this or an earlier release, open it directly.

### Train from Zarr with PyTorch

```python
import dynaresp as dr
from torch.utils.data import DataLoader

dataset = dr.StructuralDataset.open("data/run.zarr")
training = dataset.to_torch(inputs="signal", targets="temperature_C")
loader = DataLoader(training, batch_size=32, shuffle=True, num_workers=2)
for signal, temperature in loader:
    # signal is (batch, sensor, time); temperature has one value per sample.
    pass
```

Install `dynaresp[torch]` for this example. Select `Record.signal` and
`Record.case_parameter` during generation to train on a sampled target.
The loader reads the requested rows and fields, including out-of-order rows
and the final partial batch. RAM usage includes active batches, decoded Zarr
chunks, and any batches prefetched by workers. Use `num_workers=0` for one
synchronous reader. On platforms using spawn, start multi-worker iteration
inside an `if __name__ == "__main__"` block.

### Inspect a sample

```python
sample = dataset[0]

sample.signal
sample.target
sample.modal["frequencies_hz"]
sample.time
sample.positions
sample.metadata["seed"]
sample.metadata["generation"]
```

Unrecorded scalar fields on `StructuralSample` are `None`; unrecorded grouped
fields are absent from the `system`, `modal`, and `load` dictionaries. Accessing
an unrecorded dataset property or requesting it through an adapter raises a
clear `KeyError`.

Machine-learning and analysis views remain available:

```python
torch_dataset = dataset.to_torch(
    inputs="signal",
    targets="damping_ratio",
    extras=["frequencies"],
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
`sample.target` for its recorded parameter set.
