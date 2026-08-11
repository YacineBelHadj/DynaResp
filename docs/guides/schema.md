# Dataset schema

<p class="lead">
Every dataset stores measured data, clean response, generating physics,
sampled parameters, targets, and provenance under stable array paths.
</p>

## Array tree

```text
time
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
  positions
load/
  force
  coordinates
  values
parameters/
  <normalized parameter name>
target/
  <normalized target name>
metadata/
  seed
```

`time` is shared by all samples. Every other array has a leading sample
dimension in `StructuralDataset` storage.

## Core shapes

Let `N` be samples, `S` sensors, `T` time points, `D` generalized coordinates,
`M` modes, `P` mode-shape positions, and `L` load coordinates.

| Path | Shape |
| --- | --- |
| `time` | `(T,)` |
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
| `modal/positions` | `(N, P)` |
| `load/force` | `(N, D, T)` |
| `load/coordinates` | `(N, L)` |
| `load/values` | `(N, L, T)` |
| `metadata/seed` | `(N,)` |

All samples in one dataset must have identical field names and shapes.

## Parameter and target names

Variation names are normalized for storage:

| Recipe name | Parameter path | Target name |
| --- | --- | --- |
| `masses` | `parameters/masses` | `masses` |
| `load.rms` | `parameters/load_rms` | `load_rms` |
| `damage.severity` | `parameters/damage_severity` | `damage_severity` |

Parameter arrays preserve their sampled shape after the leading sample
dimension. Targets reference copied values under ML-friendly names.

## Dataset metadata

Dataset-level metadata includes:

- schema version and DynaResp package version;
- sample count and root seed;
- duration and sampling rate;
- system, load, and sensor definitions;
- the complete recipe;
- mappings from logical parameter/target names to array paths;
- stored array keys for Zarr-backed datasets.

## `StructuralSample` view

Indexing converts storage paths into a structured sample:

| Attribute | Contents |
| --- | --- |
| `signal` | Measured sensor matrix |
| `clean_signal` | Clean sensor matrix |
| `time` | Shared time coordinate |
| `target` | ML-friendly varied values |
| `system` | Matrices and physical properties |
| `modal` | Frequencies, shapes, positions |
| `load` | Generalized force and physical load history |
| `metadata` | Index, seed, version, parameters, recipe |

```python
sample = dataset[0]
print(sample.system["mass_matrix"])
print(sample.modal["frequencies_hz"])
print(sample.metadata["recipe"])
```

## Zarr storage behavior

Zarr output mirrors the path tree as nested groups and arrays. Sample chunks
contain at most 32 records. Opening a dataset validates metadata and required
arrays without materializing all sample data.
