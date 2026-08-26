# DynaResp tutorial notebooks

| Notebook | Topic |
| --- | --- |
| [01 - Systems and modes](01_systems_and_modes.ipynb) | MDOF systems and the finite-element beam |
| [02 - Loads](02_loads.ipynb) | Explicit space-time force fields, wheels, and runner contacts |
| [03 - Simulation and sensors](03_simulation_and_sensors.ipynb) | Solver results and measurement effects |
| [04 - Datasets](04_datasets.ipynb) | Case-driven builders, reproducibility, and selective float32 storage |
| [05 - EOV and structural population](05_beam_population.ipynb) | Twenty beam members under controlled temperature, loading, and local damage |

Install the notebook dependencies with `uv sync --group notebooks`, then run
any notebook independently using the repository's `.venv` interpreter.
