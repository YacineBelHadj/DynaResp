# Systems API

Structural systems expose mass, damping, and stiffness matrices together with
the coordinates used to interpret loads and sensor locations. Import concrete
systems from `dynaresp.systems`; the most common types are also available from
the package root.

```python
from dynaresp import CantileverBeam, MDOFSystem, ShearBuilding
from dynaresp.systems import StructuralSystem
```

See [MDOF systems](../guides/mdof.md) and [beam systems](../guides/beam.md) for
construction examples and modeling assumptions.

## Shared interface

::: dynaresp.systems.StructuralSystem

::: dynaresp.systems.ModalProperties

## Discrete systems

::: dynaresp.systems.MDOFSystem

::: dynaresp.systems.ShearBuilding

## Continuous beams

::: dynaresp.systems.CantileverBeam

::: dynaresp.systems.SimplySupportedBeam

::: dynaresp.systems.FixedFixedBeam

::: dynaresp.systems.FixedPinnedBeam

::: dynaresp.systems.FreeFreeBeam

## Damage

::: dynaresp.systems.Damage
