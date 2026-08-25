# Dataset schema

<p class="lead">
Every dataset stores measured data, clean response, generating physics,
sampled parameters, targets, and provenance under stable array paths.
</p>

## Array tree

```text
time
positions
signal
clean_signal
response/
  displacement
  velocity
  acceleration
system/
  mass_matrix
  damping_matrix
  stiffness_matrix
modal/
  frequencies_hz
  mode_shapes
load/
  force
  values
parameters/
  <normalized parameter name>
metadata/
  seed
```

`time` and `positions` are shared by all samples. Every other array has a
leading sample dimension in `StructuralDataset` storage.

## Core shapes

Let `N` be samples, `S` sensors, `T` time points, `D` generalized coordinates,
`M` modes, and `P` positions.

| Path | Shape |
| --- | --- |
| `time` | `(T,)` |
| `positions` | `(P,)` |
| `signal` | `(N, S, T)` |
| `clean_signal` | `(N, S, T)` |
| `response/displacement` | `(N, D, T)` |
| `response/velocity` | `(N, D, T)` |
| `response/acceleration` | `(N, D, T)` |
| `system/mass_matrix` | `(N, D, D)` |
| `system/damping_matrix` | `(N, D, D)` |
| `system/stiffness_matrix` | `(N, D, D)` |
| `modal/frequencies_hz` | `(N, M)` |
| `modal/mode_shapes` | `(N, M, P)` |
| `load/force` | `(N, D, T)` |
| `load/values` | `(N, P, T)` |
| `metadata/seed` | `(N,)` |

All samples in one dataset must have identical field names and shapes.

`load/values` is the rasterized diagnostic field on `positions`. For point and
moving loads, `load/force` is projected from their exact coordinates and need
not equal a projection of this diagnostic raster.

## Parameter and target names

Case parameter names are normalized for storage:

| Case name | Parameter path | Target name |
| --- | --- | --- |
| `masses` | `parameters/masses` | `masses` |
| `load.rms` | `parameters/load_rms` | `load.rms` |
| `stiffness_reduction` | `parameters/stiffness_reduction` | `stiffness_reduction` |

Parameter arrays preserve their sampled shape after the leading sample
dimension. `parameter_keys` and `target_keys` provide their respective logical
names, and both mappings reference the same stored arrays. Older schema-v3
stores with dedicated `target/` arrays remain readable through their metadata.

## Dataset metadata

Dataset-level metadata includes:

- schema version and DynaResp package version;
- sample count and root seed;
- caller-supplied time and position axes;
- case-builder identity when used, plus system-builder and load-builder identities;
- sensor definitions and the generation specification;
- explicit or generated-case variability provenance;
- concrete first-realization system and load definitions;
- mappings from logical parameter/target names to array paths;
- stored array keys for Zarr-backed datasets.

The stored definition captures constants and the first realization. Any value
that varies between realizations must be included in every case mapping so its
per-sample value is retained under `parameters/`.

## `StructuralSample` view

Indexing converts storage paths into a structured sample:

| Attribute | Contents |
| --- | --- |
| `signal` | Measured sensor matrix |
| `clean_signal` | Clean sensor matrix |
| `time` | Shared time coordinate |
| `positions` | Shared position coordinate |
| `target` | ML-friendly values supplied by the case mapping |
| `system` | Matrices and physical properties |
| `modal` | Frequencies and shapes |
| `load` | Generalized force and physical load history |
| `metadata` | Index, seed, version, parameters, generation definition |

```python
sample = dataset[0]
print(sample.system["mass_matrix"])
print(sample.modal["frequencies_hz"])
print(sample.metadata["generation"])
```

## Zarr storage behavior

Zarr output mirrors the path tree as nested groups and arrays. Sample chunks
contain at most 32 records. A new dataset is written to a temporary sibling
and moved into place only after validation; failed writes do not leave a
partial destination. Opening validates metadata, axes, and cross-array shapes
without materializing the sample tensors.
