---
name: dynaresp-datasets
description: Generate DynaResp time-series datasets with environmental and operational variability using Optuna-style make_case callbacks, explicit axes, selectable records, and reproducible sampling. Use when creating or changing a simulation population.
---

# DynaResp variability and datasets

For DynaResp 0.6 APIs, install `dynaresp[optuna]` when using `make_case`.
Keep the physical model and condition law visible in ordinary Python.
The caller supplies time and spatial axes; `generate_dataset` has no
`duration` or `dt_s` arguments.

## Define one case

`make_case(trial)` receives a native Optuna trial and returns `(system, load)`.
The load may be a `dr.loads.Load` or a finite matrix shaped `(position, time)`.
Use `suggest_float`, `suggest_int`, or `suggest_categorical` to define the sampled
parameters. The package uses a seeded random sampler; this workflow samples
physical cases and does not require an optimization objective or a learned model.

This runnable example uses an illustrative temperature law and a variable force:

```python
import numpy as np
import dynaresp as dr

time = np.arange(256, dtype=float) / 128.0
positions = np.array([0.0, 1.0, 2.0])


def make_case(trial):
    temperature = trial.suggest_float("temperature_C", 0.0, 40.0)
    amplitude = trial.suggest_float("force_amplitude_N", 10.0, 30.0)
    frequency = trial.suggest_float("force_frequency_Hz", 2.0, 20.0)
    scale = 1.0 - 0.002 * (temperature - 20.0)
    system = dr.ShearBuilding(
        masses=[1000.0, 900.0, 800.0],
        stiffnesses=np.array([1e6, 8e5, 6e5]) * scale,
        damping_ratio=0.02,
    )
    force = np.zeros((len(positions), len(time)))
    force[-1] = amplitude * np.sin(2 * np.pi * frequency * time)
    return system, force


options = {
    "make_case": make_case,
    "n_samples": 64,
    "time": time,
    "positions": positions,
    "sensors": [dr.sensors.Accelerometer(position=float(p)) for p in positions],
    "record": [
        dr.Record.signal,
        dr.Record.case_parameter,
        dr.Record.time,
        dr.Record.positions,
        dr.Record.load.values,
    ],
    "storage_dtype": np.float32,
    "seed": 42,
    "output": "example-v1.zarr",
    "cache_key": "example-v1",
}
dataset = dr.generate_dataset(**options)
print(dataset.summary())
```

Use the same parameter names and consistent record shapes for every case.
Numeric suggestions are saved by `Record.case_parameter`; categorical choices
with nonnumeric values are encoded, with mappings stored in dataset metadata.
Derived variables such as `scale` are not automatically saved as trial parameters.
For exact or correlated numeric cases and derived recorded values, use the
alternative `cases` or `case_builder(rng)` API with `system_builder(case)` and
`load_builder(case)`. Do not combine these alternatives with `make_case`.

Use the same sampled condition to change both structure and force when that
dependency is part of the user's law. Keep unsupported condition effects out of
the model. For reproducible random force histories, use a `FunctionLoad` callback
and its supplied `ForceInput.rng`, rather than the global NumPy RNG.

## Choose records and scale the run

`record` is required. Select leaf fields such as `Record.signal`,
`Record.modal_parameter.frequencies_hz`, or
`Record.system_parameter.stiffness_matrix`, not selector families.
The stored dataset only exposes selected fields; include time and positions
when they should be retained for later inspection. `sample.target` exposes the
recorded case parameters; its name does not require supervised learning.

Use an `output` Zarr path to stream results instead of collecting the full dataset
in RAM. Estimate signal payload as `n_samples * n_sensors * n_time * dtype_bytes`,
then account for other recorded fields, metadata, compression, and per-case solver
memory. Start with a small run to measure throughput before scaling to 100,000;
report measured sizes and timings separately from estimates.

`workers` controls simulation threads. With deterministic callbacks and supplied
RNGs, the seed and sample index determine the realization independently of worker
count. Retained mode/DOF counts must keep the selected output shapes consistent.
Keep exploration notebooks focused on generation, inspection, and loading unless
the user also asks for model training.
