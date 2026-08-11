# Construction API

`ComponentFactory` is the composition root for configuration-driven object
creation. It owns the mapping from short type names to concrete classes, while
domain objects remain independent of factory code and concrete peers.

Use the shared `factory` for normal configuration loading:

```python
from dynaresp import factory

system = factory.create_system(
    {
        "type": "ShearBuilding",
        "masses": [1000.0, 1000.0],
        "stiffnesses": [2.0e6, 2.0e6],
    }
)
```

Create a separate `ComponentFactory` when an application needs isolated
registrations or test-specific extensions. See the
[configuration guide](../guides/configuration.md) for the complete contract.

## Factory class

::: dynaresp.ComponentFactory

The package-level `dynaresp.factory` object is a ready-to-use
`ComponentFactory` instance.
