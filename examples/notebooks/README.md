# DynaResp tutorial notebooks

These notebooks form a short, progressive introduction to the public API.
Run them in order:

| Notebook | What you learn |
| --- | --- |
| [01 — Systems and modes](01_systems_and_modes.ipynb) | Build MDOF systems and beams, inspect matrices, modes, boundary conditions, and damage. |
| [02 — Loads in space and time](02_loads.ipynb) | Generate fixed and moving loads and understand the space–time load contract. |
| [03 — Simulation and sensors](03_simulation_and_sensors.ipynb) | Simulate a response, add measurement effects, and inspect complete ground truth. |
| [04 — Dataset generation](04_datasets.ipynb) | Vary physical parameters, inspect samples, and write a small Zarr dataset. |

## Setup

From the repository root:

```bash
uv sync --group notebooks
```

Open the notebooks with VS Code, JupyterLab, or another notebook client and
select the Python interpreter in the repository's `.venv`.

The examples use a consistent SI unit system, small models, and fixed random
seeds. Every notebook is designed to run from top to bottom in under a minute.
