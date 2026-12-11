# DynaResp

[![PyPI](https://img.shields.io/pypi/v/dynaresp.svg)](https://pypi.org/project/dynaresp/)
[![Python](https://img.shields.io/pypi/pyversions/dynaresp.svg)](https://pypi.org/project/dynaresp/)
[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-blue.svg)](https://yacinebelhadj.github.io/DynaResp/)
[![License](https://img.shields.io/pypi/l/dynaresp.svg)](LICENSE)

DynaResp generates synthetic structural-dynamics datasets with explicitly
selected measurements and physical ground truth. Its high-level workflow is
deliberately small:

```text
system + load + sensors -> simulation -> dataset -> Zarr / PyTorch / xarray
```

The package handles matrix assembly, beam discretization, modal projection,
time integration, measurement effects, deterministic sampling, and incremental
storage. A simulation still computes the complete physical result; dataset
generation retains only the fields the user selects.

## Install

DynaResp supports Python 3.11 through 3.13.

```bash
pip install dynaresp
```

Pandas and xarray integrations are optional:

```bash
pip install "dynaresp[analysis]"
```

PyTorch integration is installed separately because PyTorch is large:

```bash
pip install "dynaresp[torch]"
```

## One simulation

```python
import numpy as np

import dynaresp as dr

time = np.arange(1000) / 100
positions = np.arange(3)

system = dr.systems.ShearBuilding(
    masses=[1000, 900, 800],
    stiffnesses=[1e6, 8e5, 6e5],
    damping_ratio=0.02,
)

spec = dr.SimulationSpec(
    system=system,
    load=dr.loads.WhiteNoise(position=0, rms=10),
    sensors=(
        dr.sensors.Accelerometer(position=0),
        dr.sensors.Accelerometer(position=1),
        dr.sensors.Accelerometer(
            position=2,
            noise=dr.sensors.GaussianNoise(snr_db=30),
        ),
    ),
    time=time,
    positions=positions,
)
result = dr.run_simulation(spec, seed=42)

print(result.signal.shape)  # (3, 1000)
print(result.clean_signal.shape)  # (3, 1000)
print(result.mass_matrix)
print(result.frequencies)
print(result.mode_shapes)
```

MDOF sensor positions are integer DOF indices. Beam sensor positions are
physical coordinates along the span.

## Beams and moving loads

```python
import numpy as np

import dynaresp as dr

time = np.arange(600) / 200
positions = np.linspace(0, 5, 101)

beam = dr.Beam(
    length=5,
    material="steel",
    section=("rectangular", 0.1, 0.02),
    damping_ratio=0.01,
    n_modes=6,
)

spec = dr.SimulationSpec(
    system=beam,
    load=dr.loads.TwoWheelLoad(
        front_load=-4000,
        rear_load=-3500,
        speed=2.5,
        wheel_spacing=1.2,
    ),
    sensors=(dr.sensors.Accelerometer(position=2.5),),
    time=time,
    positions=positions,
)
result = dr.run_simulation(spec)
```

Every load receives caller-supplied axes. Point and moving forces retain their
exact physical coordinates during projection; `load_values` remains a
nearest-grid diagnostic representation. `Beam` is uniform, simply supported,
and assembled from bending elements.

## Generate a dataset

A **case** is one realization of the structural model and its excitation. Running
that case produces sensor time histories and physical results. One case becomes
one dataset record, containing only the fields selected in `record`.

For example, `n_samples=64` means 64 simulation records. With three sensors and
256 timestamps, each record's signal has shape `(3, 256)`, and the complete
signal array has shape `(64, 3, 256)`. A timestamp, sensor, or vibration mode is
not a separate case. Different cases can share the same parameter values.

### How to define cases

| Input | What you provide | How many cases? |
| --- | --- | --- |
| `make_case(trial)` | One function that samples conditions and returns `(system, load)`; the load can be a force matrix | Set `n_samples` |
| `case_builder(rng)` | A function returning a sampled parameter mapping, plus separate system and load builders | Set `n_samples` |
| `cases` | An explicit list or grid of parameter mappings, plus separate system and load builders | Inferred from the supplied cases |

Choose one of these interfaces per generation call. All cases share the explicit
`time` and `positions` axes and sensor layout. Keep recorded parameter names and
array shapes consistent across the dataset.

To define a sampled structural model and a force matrix together, pass
`make_case(trial)` to `generate_dataset` after installing `dynaresp[optuna]`.
The trial supplies methods such as `suggest_float` to sample conditions; you
write the functions that turn those conditions into structure and force.
No optimization objective or model training is needed. See the
[Optuna example](https://yacinebelhadj.github.io/DynaResp/guides/studies/#define-a-system-and-force-together-with-optuna)
for a two-mass system with temperature-dependent stiffness and excitation.

The following example uses `case_builder(rng)` to draw masses, stiffnesses,
damping, and force RMS for each of 10,000 cases:

```python
import numpy as np

import dynaresp as dr

time = np.arange(1000) / 100
positions = np.arange(3)


def build_case(rng):
    return {
        "masses": rng.uniform(800, 1200, size=3),
        "stiffnesses": np.exp(rng.uniform(np.log(5e5), np.log(2e6), size=3)),
        "damping_ratio": rng.uniform(0.005, 0.03),
        "load_rms": np.exp(rng.uniform(np.log(5), np.log(20))),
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


dataset = dr.generate_dataset(
    n_samples=10_000,
    case_builder=build_case,
    system_builder=build_system,
    load_builder=build_load,
    sensors=[dr.sensors.Accelerometer(position=i) for i in range(3)],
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
    output="data/shear-building.zarr",
    cache_key="shear-building-v1",
    seed=42,
    workers=4,
    progress=True,
)
```

### Controlled variability

Use exact cases when the study is an experimental design rather than a random
distribution:

```python
cases = dr.parameter_grid(
    mass_scale=[0.9, 1.0, 1.1],
    stiffness_scale=[0.8, 1.0, 1.2],
)


def controlled_system(case):
    mass_scale = float(case["mass_scale"])
    stiffness_scale = float(case["stiffness_scale"])
    return dr.ShearBuilding(
        masses=np.array([1000, 900, 800]) * mass_scale,
        stiffnesses=np.array([1e6, 8e5, 6e5]) * stiffness_scale,
    )


dataset = dr.generate_dataset(
    cases=cases,
    system_builder=controlled_system,
    load_builder=lambda _case: dr.loads.Harmonic(
        position=0,
        amplitude=10,
        frequency=2,
    ),
    sensors=[dr.sensors.Accelerometer(position=i) for i in range(3)],
    time=time,
    positions=positions,
    record=[
        dr.Record.signal,
        dr.Record.case_parameter,
    ],
    seed=42,
)
```

`cases` may also be an ordinary list of mappings for paired, conditional, or
otherwise coupled values. `n_samples` is inferred from the cases. For random or
correlated populations, pass `case_builder(rng)`, which returns one mapping per
sample using DynaResp's deterministic NumPy generator. `cases` and
`case_builder` are mutually exclusive; `case_builder` requires `n_samples`.
The system and load builders receive the same mutable dictionary in that order,
so either can append numeric derived values that flow to later stages. Selecting
`Record.case_parameter` stores those final values once and exposes them through
`sample.target`. With `make_case`, this selection stores the parameters suggested
through the trial; local derived variables are not recorded automatically.
`target` is a view of the recorded case parameters and does not imply a
supervised-learning task.

`record` is required and accepts typed leaf fields from `Record`. The family
objects organize related leaves; for example, select
`Record.modal_parameter.frequencies_hz`, not `Record.modal_parameter`. The
simulation runs in its normal float64 pipeline, then the selected floating
arrays are cast to `storage_dtype` at the recording boundary. Integer case
values use lossless `int64` storage, and `metadata/seed` remains `uint64`.

When `output` is provided, samples are written incrementally to Zarr and are
not accumulated in RAM. Every sample seed is derived only from the dataset seed
and sample index, so generated values are identical for `workers=1` and
`workers=16`.

```python
from dynaresp import StructuralDataset

dataset = StructuralDataset.open("data/shear-building.zarr")
sample = dataset[172]

print(sample.signal)
print(sample.target)
print(sample.modal["frequencies_hz"])
print(sample.time)
print(sample.metadata["seed"])
```

Local damage is defined directly on the beam by mapping zero-based element
indices to fractional stiffness reductions:

```python
damaged = dr.Beam(
    length=5,
    material="steel",
    section=("rectangular", 0.1, 0.02),
    n_elements=20,
    n_modes=6,
    stiffness_reductions={8: 0.25},
)
```

## Cache reuse and batch loading

Run the generation call again with the same output path and cache key to
reuse its completed dataset. Change the key and output path when you modify
the builders or any external data they read. Changed axes, recording selections,
sample count, seed, sensors, or storage dtype require a new output path as well.

The Molab notebook's **extra cases** value counts additional `make_case` calls
during a second, identical generation request:

- A fresh request for 64 records builds 64 cases and saves them to Zarr.
- Repeating that request builds **0 extra cases** and reuses the saved records.
- The dataset still contains 64 records. This check verifies cache reuse, not
  physical accuracy; it does not add samples to the dataset.

Another script can open the store directly and iterate over PyTorch batches.

```python
from torch.utils.data import DataLoader

dataset = dr.StructuralDataset.open("data/shear-building.zarr")
loader = DataLoader(
    dataset.to_torch(targets="damping_ratio"), batch_size=32, shuffle=True
)
for signal, damping_ratio in loader:
    # signal.shape is (batch, sensor, time)
    pass
```

The loader reads the selected fields for each batch from disk. For full-array
analysis you can also use the xarray and pandas adapters.

```python
xarray_dataset = dataset.to_xarray()
properties = dataset.properties()
```

## Documentation and notebook

The normal documentation and executable notebook are built together:

```bash
uv sync --group docs
uv run --group docs mkdocs serve
```

Open `http://127.0.0.1:8000/`. A strict static build is:

```bash
uv run --group docs mkdocs build --strict
```

The generated `site/` directory is deployable to GitHub Pages. The included
Pages workflow builds both Markdown pages and the notebook online.

## Agent skills

The package includes reusable skills for coding assistants: `dynaresp-models`,
`dynaresp-datasets`, and `dynaresp-zarr`. They cover physical setup, condition
sampling, cache reuse, and lazy batch loading.

```bash
python -m dynaresp.skills list
python -m dynaresp.skills install .agents/skills
```

Choose the installation directory your agent uses for skill discovery. Pip
installation alone does not activate skills, and the installer preserves local
edits. See the [agent skills guide](docs/guides/agent-skills.md) for examples and
the Python interface.

## Tutorial notebooks

The [Molab package exploration](https://molab.marimo.io/github/YacineBelHadj/DynaResp/blob/ac4d4442991a0a986d261018fba37731eb644ba9/examples/molab/explore_dynaresp.py)
lets you switch between MDOF and beam models, sample temperature and forcing,
inspect signals and mode shapes, verify Zarr cache reuse, and measure PyTorch
batch loading from disk. Select **Server** in Molab to run it. It starts with
64 records, lets you change the dataset and batch sizes, and contains no model
training.

### Cases in the Molab notebook

Choose **MDOF** or **Beam** to generate a population of that structure. The
notebook starts with 64 cases and uses `time = np.arange(256) / 128.0`: 256
timestamps sampled at 128 Hz. These axes and model settings are editable in
the notebook code.

| Setting | MDOF cases | Beam cases |
| --- | --- | --- |
| Structure | Three-story shear building: **3 DOFs**, one displacement per mass | Simply supported, 5 m steel beam; 10 elements and **4 retained modes** |
| Base properties | Masses `[1000, 900, 800]` kg; story stiffnesses `[1e6, 8e5, 6e5]` N/m | Rectangular section `0.08 × 0.015` m; Young's modulus `210e9` Pa |
| Damping ratio | `0.02` | `0.02` |
| Spatial axis | DOF indices `[0, 1, 2]` | 41 positions from 0 to 5 m |
| Response sensors | Accelerometers at DOFs `[0, 1, 2]` | Accelerometers at `[1.25, 2.5, 3.75]` m |
| Applied force | Harmonic force on DOF `2` | Harmonic force at `3.75` m |
| Force matrix per case | `(3, 256)` | `(41, 256)` |
| Signal per case | `(3, 256)` | `(3, 256)` |
| Mode shapes per case | `(3 modes, 3 positions)` | `(4 modes, 41 positions)` |
| Natural frequencies per case | 3 values in Hz | 4 values in Hz |

Each call to `make_case(trial)` samples temperature from 0–40 °C, force
amplitude from 10–30 N, and force frequency from 2–20 Hz. Temperature sets
`stiffness_scale = 1 - 0.002 * (temperature - 20)`. The MDOF case multiplies
all story stiffnesses by this scale; the beam case multiplies Young's modulus
by it. At 30 °C, for example, the scale is `0.98`. This is an editable example
law, not a calibrated material relationship.

Structural parameters stay constant during each case, while the applied force
varies with time. This uniform stiffness scaling changes natural frequencies
but leaves the mode shapes essentially unchanged, apart from numerical precision
and sign. Changing the force changes the response, not the structure's natural
frequencies or mode shapes.

Use **Record to inspect** to view a case's sampled parameters, force and
acceleration histories, natural frequencies, and mode shapes. They are saved
under `.notebook-output/dynaresp/`, for example in
`MDOF-64-explore-v2-modal.zarr`. Changing **Batch size** only changes how many
records are read together; it does not create new cases.

### Other notebooks

The [notebook tutorial series](examples/notebooks/README.md) exercises the
public workflow in five focused steps:

1. [Structural systems and modes](examples/notebooks/01_systems_and_modes.ipynb)
2. [Loads in space and time](examples/notebooks/02_loads.ipynb)
3. [Simulation and sensors](examples/notebooks/03_simulation_and_sensors.ipynb)
4. [Reproducible datasets and adapters](examples/notebooks/04_datasets.ipynb)
5. [EOV and structural population](examples/notebooks/05_beam_population.ipynb)

```bash
uv sync --group notebooks
```

Open the notebooks with VS Code, JupyterLab, or another notebook client using
the repository's `.venv` Python environment. Each notebook is independent,
uses fixed random seeds, and runs from top to bottom.

## Physical scope

- Inputs use a consistent unit system; DynaResp does not perform unit conversion.
- Dynamics are linear and time invariant within one sample.
- Beams use two-node bending elements followed by modal reduction.
- Moving wheels are prescribed forces, not coupled vehicle--bridge interaction.
- Runner contacts are a deliberately idealized sequence of half-sine impulses.
- Sensor effects alter measurements only; `clean_signal` can be recorded when
  the noise-free measurement is needed.

## Development

```bash
uv sync --group dev --group docs
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov=dynaresp
uv run mkdocs build --strict
```
