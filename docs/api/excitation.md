# Loads API

Loads describe excitation independently of the structural model. Every load
produces a `LoadHistory` containing a `(n_positions, n_time)` diagnostic field
and, when applicable, exact point-force components. The solver owns projection
onto the system coordinates.

```python
from dynaresp import loads

load = loads.Harmonic(position=1.0, amplitude=100.0, frequency=3.0)
```

Use the [excitation guide](../guides/excitation.md) to choose between point,
function, and moving loads.

## Shared interface

::: dynaresp.loads.Load

::: dynaresp.loads.LoadHistory

::: dynaresp.loads.PointForceComponent

## Fixed-position loads

::: dynaresp.loads.WhiteNoise

::: dynaresp.loads.Harmonic

::: dynaresp.loads.Chirp

::: dynaresp.loads.Impulse

::: dynaresp.loads.TimeSeries

## Custom force matrices and functions

::: dynaresp.loads.MatrixLoad

::: dynaresp.loads.ForceFunction

::: dynaresp.loads.ForceInput

::: dynaresp.loads.FunctionLoad

## Moving loads

::: dynaresp.loads.MovingLoad

::: dynaresp.loads.TwoWheelLoad

::: dynaresp.loads.RunnerLoad

## Composition

::: dynaresp.loads.SumLoad
