# Loads API

Loads describe excitation independently of the structural model. Every load
produces a `LoadHistory` containing physical positions and a
`(n_positions, n_time)` force array; the solver owns projection onto the
system coordinates.

```python
from dynaresp import loads

load = loads.Harmonic(position=1.0, amplitude=100.0, frequency=3.0)
```

Use the [excitation guide](../guides/excitation.md) to choose between point,
function, and moving loads.

## Shared interface

::: dynaresp.loads.Load

::: dynaresp.loads.LoadHistory

## Fixed-position loads

::: dynaresp.loads.WhiteNoise

::: dynaresp.loads.Harmonic

::: dynaresp.loads.Chirp

::: dynaresp.loads.Impulse

::: dynaresp.loads.TimeSeries

## Custom force functions

::: dynaresp.loads.ForceFunction

::: dynaresp.loads.ForceInput

::: dynaresp.loads.FunctionLoad

## Moving loads

::: dynaresp.loads.MovingLoad

::: dynaresp.loads.TwoWheelLoad

::: dynaresp.loads.RunnerLoad

## Composition

::: dynaresp.loads.SumLoad
