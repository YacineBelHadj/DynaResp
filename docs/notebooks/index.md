# Notebook series

<p class="lead">
Exercise the complete DynaResp workflow through six focused, executable
notebooks that progress from physical models to versioned ML-ready datasets.
</p>

All notebooks use fixed seeds, small examples, and public APIs. Repository CI
executes the complete series from top to bottom on every push.

## Interactive Marimo tour

Prefer one guided, reactive notebook? The standalone Marimo explorer combines
the complete workflow with controls for physical parameters, boundary
conditions, damage, loads, sensors, random seeds, and dataset size. Its inline
dependencies make it directly runnable in Molab.

[Open the DynaResp explorer in Molab](https://molab.marimo.io/github/YacineBelHadj/DynaResp/blob/main/examples/marimo/dynaresp_explorer.py){ .md-button .md-button--primary }

The sections below remain useful as smaller, independently executable Jupyter
notebooks.

<div class="grid cards" markdown>

-   **01. Structural systems and modes**

    Build shear, attached, and matrix-defined MDOF systems. Compare every beam
    boundary condition, inspect modes, and introduce local stiffness damage.

    [Open notebook](https://github.com/YacineBelHadj/DynaResp/blob/main/examples/notebooks/01_systems_and_modes.ipynb)

-   **02. Loads in space and time**

    Exercise every fixed and moving load, combine loads, define a custom
    `ForceInput` callback, and inspect generalized projection.

    [Open notebook](https://github.com/YacineBelHadj/DynaResp/blob/main/examples/notebooks/02_loads.ipynb)

-   **03. Simulation and sensors**

    Use every sensor quantity and measurement effect while retaining clean
    response, complete physical state, configuration, and deterministic seeds.

    [Open notebook](https://github.com/YacineBelHadj/DynaResp/blob/main/examples/notebooks/03_simulation_and_sensors.ipynb)

-   **04. Datasets and adapters**

    Sample parameters, prove worker-count invariance, write lazy Zarr data, and
    expose pandas, xarray, and optional PyTorch views.

    [Open notebook](https://github.com/YacineBelHadj/DynaResp/blob/main/examples/notebooks/04_datasets.ipynb)

-   **05. Configuration and factories**

    Round-trip complete recipes through JSON, reconstruct components, register
    custom force functions, and extend an isolated factory.

    [Open notebook](https://github.com/YacineBelHadj/DynaResp/blob/main/examples/notebooks/05_configuration_and_factories.ipynb)

-   **06. BeamDamage benchmark**

    Generate versioned train and test splits, inspect damage targets alongside
    modal truth, reopen lazy storage, and prepare learning views.

    [Open notebook](https://github.com/YacineBelHadj/DynaResp/blob/main/examples/notebooks/06_beam_damage_benchmark.ipynb)

</div>

## Coverage map

| Capability | Notebook |
| --- | --- |
| Systems, matrices, modes, boundaries, damage | 01 |
| Point, measured, custom, combined, and moving loads | 02 |
| Simulation, sensors, effects, ground truth | 03 |
| Variation, reproducibility, storage, adapters | 04 |
| Configuration, reconstruction, extension points | 05 |
| Versioned structural-health-monitoring workflow | 06 |

The shorter [end-to-end workflow](shm-excitation.ipynb) remains available as a
single-notebook introduction.
