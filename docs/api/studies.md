# Datasets API

Dataset generation is controlled by two user-defined builders. Both receive a
seeded `Trial`; one returns the structural system and the other returns the
load. Sensors and axes are supplied separately.

```python
import dynaresp as dr

dataset = dr.generate_dataset(
    n_samples=100,
    system_builder=build_system,
    load_builder=build_load,
    sensors=sensor_layout,
    seed=42,
)
```

Start with the [dataset generation guide](../guides/studies.md), then consult
the [schema reference](../guides/schema.md) for stored dimensions and metadata.

## Generation

::: dynaresp.generate_dataset

::: dynaresp.Trial

## Dataset access

::: dynaresp.datasets.StructuralDataset

::: dynaresp.datasets.StructuralSample

## Predefined datasets

::: dynaresp.datasets.BeamDamage
