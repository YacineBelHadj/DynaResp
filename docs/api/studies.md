# Datasets API

The dataset layer repeats a simulation recipe across deterministic sample
indices. Recipes define what varies; realization factories materialize one
independent system, load, and sensor layout; datasets expose the results in
memory or in Zarr.

```python
from dynaresp import DatasetRecipe, StructuralDataset
from dynaresp.datasets import RealizationFactory
```

Start with the [dataset studies guide](../guides/studies.md), then consult the
[schema reference](../guides/schema.md) for stored dimensions and metadata.

## Recipe and realization

::: dynaresp.datasets.DatasetRecipe

::: dynaresp.datasets.Realization

::: dynaresp.datasets.RealizationFactory

## Dataset access

::: dynaresp.datasets.StructuralDataset

::: dynaresp.datasets.StructuralSample

## Predefined studies

::: dynaresp.datasets.BeamDamage
