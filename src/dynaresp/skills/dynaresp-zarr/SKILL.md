---
name: dynaresp-zarr
description: Reuse cached DynaResp Zarr datasets and load them lazily in PyTorch batches. Use for avoiding regeneration, exploring loading capacity, or diagnosing dataset storage and batch-memory behavior.
---

# DynaResp caching and batch loading

These instructions use the DynaResp 0.6 APIs. PyTorch is optional;
`dynaresp[torch]` enables the adapter. Use the existing environment's compatible
PyTorch build when available.

## Generate once, reuse later

Pass both `output="experiment-v1.zarr"` and `cache_key="experiment-v1"` to
`dr.generate_dataset(...)`. Repeating a matching request reopens the completed
store before running the case builders or simulations. Without `cache_key`,
an existing output path is rejected.

The cache checks generation settings such as axes, selected records, sensor
configuration, sample count, seed, dtype, and package version. `cache_key` is the
caller's version for callback implementations, closure values, and external data;
it is not an automatic content hash of arbitrary Python code. Change the key
and use a new output path after changing those inputs. A cache mismatch is an
error; do not delete the user's existing dataset to make the call succeed.

The store is written incrementally to a temporary sibling and moved into place
after successful completion. Matching cache requests share a file lock.
For inspection or loading, bypass generation entirely:

```python
import dynaresp as dr

stored = dr.StructuralDataset.open("experiment-v1.zarr")
print(stored.summary())
print(stored.signal.shape, stored.signal.dtype)
sample = stored[0]
```

Opening the store is lazy. Request only the fields needed for the task. Avoid
`np.asarray(stored.signal)`, `stored.signal[:]`, `list(loader)`, and collecting all
batches when bounded-memory loading is the goal. `to_xarray()` materializes data.

## PyTorch batches

For a store that recorded signals and a `temperature_C` case parameter:

```python
from time import perf_counter
from torch.utils.data import DataLoader

view = stored.to_torch(inputs="signal", targets="temperature_C")
loader = DataLoader(view, batch_size=32, shuffle=False, num_workers=0)
started = perf_counter()
records_read = 0
for signals, temperatures in loader:
    records_read += len(signals)
elapsed = perf_counter() - started
assert records_read == len(stored)
print(records_read, elapsed, tuple(signals.shape))
```

`to_torch` requires a recorded target field; here it carries condition metadata,
not a requirement to train a model. With no extras, a batch is `(inputs, targets)`.
With `extras=["time"]`, it is a dictionary with `signal`, `target`, and `time`
keys. The `signal` key is also used for a custom input field. Values are converted
to float32 on access. Signals are `(batch, sensor, time)`; a scalar parameter is
`(batch,)`.

The adapter groups Zarr reads by requested field and batch. It supports contiguous,
shuffled, duplicate, and partial batches. Begin with `num_workers=0` for a simple
notebook; measure before adding workers. In a multiprocessing script use a main
guard. Prefetched batches and decoded chunks also occupy RAM.

For loading-capacity exploration, expose dataset size and batch size separately.
Measure first-batch latency and a full scan without accumulating data, verify the
record count and partial final batch, and show tensor payload bytes with
`tensor.numel() * tensor.element_size()`. Compare that with the full uncompressed
signal payload from `stored.signal.nbytes` and actual store bytes on disk.
Payload bytes are not peak process RAM. Timings depend on the filesystem cache;
do not present a warm read as a cold-disk benchmark or extrapolation as a measured
100,000-record run. Stop at inspection and loading unless training was requested.

Persist or copy the complete Zarr directory for reuse across ephemeral notebook
sessions; a path in a temporary Molab server is not permanent cloud storage.
