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
target/
  <normalized target name>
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

## Parameter and target names

Trial parameter names are normalized for storage:

| Trial name | Parameter path | Target name |
| --- | --- | --- |
| `masses` | `parameters/masses` | `masses` |
| `load.rms` | `parameters/load_rms` | `load_rms` |
| `stiffness_reduction` | `parameters/stiffness_reduction` | `stiffness_reduction` |

Parameter arrays preserve their sampled shape after the leading sample
dimension. Targets reference copied values under ML-friendly names.

## Dataset metadata

Dataset-level metadata includes:

- schema version and DynaResp package version;
- sample count and root seed;
- caller-supplied time and position axes;
- system-builder and load-builder identities;
- sensor definitions and the generation specification;
- mappings from logical parameter/target names to array paths;
- stored array keys for Zarr-backed datasets.

## `StructuralSample` view

Indexing converts storage paths into a structured sample:

| Attribute | Contents |
| --- | --- |
| `signal` | Measured sensor matrix |
| `clean_signal` | Clean sensor matrix |
| `time` | Shared time coordinate |
| `positions` | Shared position coordinate |
| `target` | ML-friendly suggested or recorded values |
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
contain at most 32 records. Opening a dataset validates metadata and required
arrays without materializing all sample data.
