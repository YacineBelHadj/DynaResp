# Reproducibility

<p class="lead">
Dataset generation uses index-derived random streams so results are stable
across serial and parallel execution.
</p>

## Seed hierarchy

```mermaid
flowchart TB
    D[Dataset seed] --> I[Dataset seed + sample index]
    I --> S[Sample generator]
    S --> L[Load generator]
    S --> M1[Sensor 1 generator]
    S --> M2[Sensor 2 generator]
    M1 --> E1[Effect generators]
    M2 --> E2[Effect generators]
```

For sample index `i`, DynaResp derives a 64-bit sample seed from a NumPy
`SeedSequence([dataset_seed, i])`. Parameter sampling and child seeds then come
from that sample generator.

## Worker-count independence

Records are yielded in sample-index order even when simulations run in a thread
pool. Because each sample seed depends only on the root seed and index, worker
scheduling does not affect values.

```python
import numpy as np

serial = recipe.generate(n_samples=100, seed=42, workers=1)
parallel = recipe.generate(n_samples=100, seed=42, workers=8)

np.testing.assert_array_equal(serial.signal, parallel.signal)
```

## What is recorded

Every dataset stores:

- the root dataset seed;
- one effective seed per sample;
- the complete recipe configuration;
- system, load, and sensor definitions;
- DynaResp package version and schema version.

This is enough to audit how a sample was generated and reconstruct built-in
components through `ComponentFactory`.

## Reproducibility boundaries

Exact reproduction assumes:

- the same DynaResp, NumPy, and SciPy behavior;
- the same recipe and input arrays;
- deterministic user-provided callbacks;
- a consistent floating-point platform;
- unchanged custom component implementations.

Custom callables can introduce external state, global randomness, file access,
or version-dependent behavior. Prefer the supplied `rng` and record any
external inputs separately.

## Recommended practice

1. Always set an explicit dataset seed for published experiments.
2. Store the generated Zarr metadata with the dataset.
3. Record the environment or lock file alongside important datasets.
4. Use `ForceInput.rng` inside custom loads instead of `np.random` globals.
5. Compare serial and parallel generation in tests for custom components.
6. Treat recipe changes as dataset-version changes.
