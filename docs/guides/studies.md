# Dataset generation

<p class="lead">
Turn one simulation definition into a deterministic collection of measured
signals, physical states, sampled parameters, targets, and metadata.
</p>

## Define a recipe

Use the system convenience method for the shortest path:

```python
from dynaresp import LogUniform, Uniform, loads, sensors

dataset = system.generate_dataset(
    n_samples=10_000,
    vary={
        "masses": Uniform(800.0, 1200.0),
        "stiffnesses": LogUniform(5.0e5, 2.0e6),
        "damping_ratio": Uniform(0.005, 0.03),
        "load.rms": Uniform(5.0, 20.0),
    },
    load=loads.WhiteNoise(dof=0, rms=10.0),
    sensors=[sensors.Accelerometer(position=i) for i in range(3)],
    duration=10.0,
    sampling_rate=100.0,
    seed=42,
)
```

Or retain a reusable `DatasetRecipe` explicitly:

```python
from dynaresp import DatasetRecipe

recipe = DatasetRecipe(
    system=system,
    load=load,
    sensors=sensor_layout,
    vary={"damping_ratio": Uniform(0.005, 0.03)},
    duration=10.0,
    sampling_rate=100.0,
)

dataset = recipe.generate(n_samples=1000, seed=42)
```

## Variable specifications

| Specification | Meaning |
| --- | --- |
| `Uniform(low, high)` | Uniform samples on `[low, high)` |
| `LogUniform(low, high)` | Uniform in logarithmic space |
| `Normal(mean, standard_deviation)` | Normal samples |
| `Choice(values)` | Select one complete population member |
| Scalar | Constant value, broadcast to the parameter shape |
| Sequence | Shorthand choice population |
| SciPy-like object | Calls `rvs(size=..., random_state=rng)` |
| Callable | Calls the custom sampler with a NumPy generator |

A scalar distribution applied to a vector parameter draws one independent
value per component. `Choice` selects one complete member whose shape must
match the parameter.

## Parameter names

Unprefixed names target the system:

```python
vary = {
    "masses": Uniform(800.0, 1200.0),
    "damping_ratio": Uniform(0.005, 0.03),
}
```

Prefix load parameters with `load.`:

```python
vary = {"load.rms": LogUniform(5.0, 20.0)}
```

Beam damage uses dotted names:

```python
vary = {
    "damage.position": Uniform(0.5, 4.5),
    "damage.severity": Uniform(0.0, 0.30),
}
```

Sensor configuration variation is not currently supported. Stochastic sensor
effects are independently realized for every sample.

## In-memory generation

Without `output`, records are stacked into NumPy arrays:

```python
dataset = recipe.generate(
    n_samples=100,
    seed=42,
    workers=1,
)
```

Use this mode for experiments that comfortably fit in memory.

## Incremental Zarr generation

```python
dataset = recipe.generate(
    n_samples=100_000,
    output="data/building.zarr",
    workers=8,
    seed=42,
)
```

Each completed sample is written directly to chunked Zarr arrays. Only a
bounded future buffer is retained, and records are committed in sample-index
order. The output path must not already exist.

Reopen without running a simulation:

```python
from dynaresp import StructuralDataset

dataset = StructuralDataset.open("data/building.zarr")
sample = dataset[500]
```

Zarr-backed sample arrays remain lazy until indexed or converted.

## Inspect a sample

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

Every varied value is stored both as a physical parameter and an ML-friendly
target. Dots become underscores, so `damage.severity` becomes
`damage_severity`.

Use `dataset.summary()` for a compact overview and see the
[dataset schema](schema.md) for every stored array.

## Machine-learning and analysis views

=== "PyTorch"

    ```python
    torch_dataset = dataset.to_torch(
        inputs="signal",
        targets="damage_severity",
        extras=["frequencies", "stiffness_matrix"],
    )
    ```

    The adapter remains sample-indexed and does not materialize a complete
    Zarr dataset.

=== "xarray"

    ```python
    labeled = dataset.to_xarray()
    ```

    Produces labeled signal, clean-signal, modal-frequency, and scalar-
    parameter variables.

=== "pandas"

    ```python
    properties = dataset.properties()
    ```

    Produces scalar physical parameters and modal frequencies as columns.

Install `dynaresp[torch]` or `dynaresp[analysis]` for these optional adapters.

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

Later calls without `generate=True` reopen the existing Zarr dataset. Train and
test splits use distinct fixed seeds.
