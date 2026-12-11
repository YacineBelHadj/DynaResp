# Agent skills

DynaResp bundles three portable Agent Skills with the Python package. Each skill
is a folder containing a `SKILL.md` with discovery metadata and task-specific
instructions. They help coding assistants use the actual API, preserve the user's
axes and physical assumptions, and keep data exploration focused on the request.

| Skill | When to use it |
| --- | --- |
| `dynaresp-models` | Set up MDOF systems or beams, axes, forces, sensors, and single simulations |
| `dynaresp-datasets` | Define condition laws and sample a population with Optuna-style callbacks |
| `dynaresp-zarr` | Reuse caches, reopen stores, and measure lazy PyTorch batch loading |

## Discover and install

List the bundled skills or read one directly:

```bash
python -m dynaresp.skills list
python -m dynaresp.skills show dynaresp-datasets
```

Copy them to a directory your agent reads for skills:

```bash
python -m dynaresp.skills install .agents/skills
```

This creates `.agents/skills/dynaresp-models/SKILL.md` and the other two skill
folders. Select a different destination if your agent uses another discovery
location. Installing DynaResp with pip alone does not configure the agent or
activate these instructions. Reload the agent's skill list if necessary.

Repeated installation reuses identical files. Existing modified instructions
are preserved: installation reports a conflict before writing any skill files.
Choose a separate destination to compare a new package version with local edits.

## Use the skills

Example requests for an agent that supports named skills:

```text
Use $dynaresp-models to simulate my three-story system with these axes and forces.
Use $dynaresp-datasets to generate 1,000 cases using my temperature law.
Use $dynaresp-zarr to inspect this store and measure batches of 32 and 128.
```

For a custom agent runner, load only the relevant instruction text into its
context:

```python
from dynaresp.skills import available_skills, read_skill

names = available_skills()
instructions = read_skill("dynaresp-zarr")
```

The skills use the 0.6 simulation and dataset APIs. They contain editable examples,
not calibrated environmental laws. No model training, external service, or new
runtime dependency is required to read or install them. Optuna and PyTorch remain
optional dependencies for the workflows that use them.
