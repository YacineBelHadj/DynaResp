# DynaResp tutorial notebooks

This six-part series exercises the complete public workflow while keeping each
notebook focused and independently runnable.

| Notebook | Capabilities |
| --- | --- |
| [01 - Structural systems and modes](01_systems_and_modes.ipynb) | Shear buildings, attached and matrix-defined MDOF systems, five beam boundaries, modal analysis, and damage |
| [02 - Loads in space and time](02_loads.ipynb) | Fixed, measured, combined, moving, two-wheel, runner, and custom `ForceInput` loads |
| [03 - Simulation and sensors](03_simulation_and_sensors.ipynb) | Time grids, all sensor quantities, all measurement effects, complete results, and reproducibility |
| [04 - Datasets and adapters](04_datasets.ipynb) | Distributions, custom sampling, parallel invariance, Zarr, pandas, xarray, and optional PyTorch |
| [05 - Configuration and factories](05_configuration_and_factories.ipynb) | JSON round-tripping, component construction, isolated registries, and custom callback registration |
| [06 - BeamDamage benchmark](06_beam_damage_benchmark.ipynb) | Versioned train/test splits, structural-health-monitoring labels, lazy reopening, and ML-ready views |

## Setup

From the repository root:

```bash
uv sync --group notebooks
```

Open the notebooks with VS Code, JupyterLab, or another notebook client and
select the repository's `.venv` Python interpreter. Each notebook uses fixed
seeds, small models, and a consistent SI unit system.

Run the complete series non-interactively with:

```bash
uv run --group notebooks jupyter nbconvert \
  --to notebook \
  --execute examples/notebooks/*.ipynb \
  --output-dir .notebook-output \
  --ExecutePreprocessor.timeout=180
```

PyTorch is intentionally not part of the notebook environment because of its
installation size. The relevant cells detect whether `dynaresp[torch]` is
installed and otherwise print the installation requirement.

## Interactive Marimo tour

For one long, reactive introduction instead of the six-part Jupyter series,
open the [DynaResp explorer in Molab](https://molab.marimo.io/github/YacineBelHadj/DynaResp/blob/main/examples/marimo/dynaresp_explorer.py).
It includes controls for MDOF assembly, beam damage, loads, sensor effects,
simulation seeds, and dataset size, and it runs without local setup.
