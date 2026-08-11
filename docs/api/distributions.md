# Distributions API

Distribution objects describe values that are sampled independently for each
dataset realization. They are immutable, seed-driven specifications rather
than global random-number generators.

```python
from dynaresp import Choice, LogUniform, Normal, Uniform

mass = Uniform(low=900.0, high=1100.0)
damping = LogUniform(low=0.005, high=0.05)
```

Pass distributions wherever a dataset recipe accepts a variable value. See
[dataset studies](../guides/studies.md) for end-to-end examples and
[reproducibility](../guides/reproducibility.md) for seed behavior.

## Distribution protocol

::: dynaresp.distributions.Distribution

## Continuous distributions

::: dynaresp.distributions.Uniform

::: dynaresp.distributions.LogUniform

::: dynaresp.distributions.Normal

## Discrete choices

::: dynaresp.distributions.Choice
