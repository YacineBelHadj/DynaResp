# Datasets API

Dataset generation is controlled by two user-defined builders. Both receive an
ordinary case mapping; one returns the structural system and the other returns
the load. Sensors and axes are supplied separately, and the required `record`
argument names the leaf fields retained from each completed simulation.

Pass `cases` for an exact design. For a random or correlated study, provide
`n_samples` with `case_builder(rng)`. These two case sources are mutually
exclusive.

```python
import dynaresp as dr

dataset = dr.generate_dataset(
    cases=cases,
    system_builder=build_system,
    load_builder=build_load,
    sensors=sensor_layout,
    time=time,
    positions=positions,
    record=[
        dr.Record.signal,
        dr.Record.case_parameter,
    ],
    seed=42,
)
```

Start with the [dataset generation guide](../guides/studies.md), then consult
the [schema reference](../guides/schema.md) for stored dimensions and metadata.

## Generation

::: dynaresp.Record

::: dynaresp.generate_dataset

::: dynaresp.parameter_grid

## Dataset access

::: dynaresp.datasets.StructuralDataset

::: dynaresp.datasets.StructuralSample

## Predefined datasets

::: dynaresp.datasets.BeamDamage
