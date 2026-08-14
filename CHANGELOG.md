# Changelog

All notable changes to DynaResp are documented in this file.

## 0.3.0 - 2026-08-14

### Added

- Process-wide `set_time_axis` and `set_position_axis` settings, with explicit
  call arguments available as overrides.
- Space-time moving-load models for a single moving force, two wheels, and an
  idealized runner.
- Seeded `Trial` builders for defining systems and loads programmatically
  during dataset generation.
- Per-element beam stiffness reductions and physical `element_edges` for
  locating those reductions.

### Changed

- Renamed the public beam model to `Beam` and kept its finite-element bending
  formulation behind one focused API.
- Made every load generate the same `(position, time)` force field and moved
  generalized or modal projection into the simulation solver.
- Replaced recipe-driven dataset generation with explicit `system_builder`,
  `load_builder`, sensors, and axes.
- Reduced the documentation to four tutorial notebooks plus one executable
  documentation notebook, all using the public API.
- Simplified the package surface and stored dataset generation metadata.

### Removed

- Distribution specifications, realization recipes, component factories, and
  their configuration hierarchy.
- Unused half-sine, blast, Ricker, and Gaussian pulse load classes.
- The marimo explorer and redundant configuration and benchmark notebooks.
- The `EulerBernoulliBeam`, `damage_position`, and `damage_severity` public
  names; use `Beam(stiffness_reductions={element: reduction})` instead.

## 0.2.0 - 2026-08-11

### Added

- A common `StructuralSystem` interface for MDOF and finite-element beam
  models.
- Separate point, moving, and function-based load modules with a shared
  `LoadHistory` representation.
- Structured custom-load inputs through the `ForceInput` dataclass.
- Composable sensor effects for noise, bias, sensitivity, clipping,
  quantization, and dropout.
- Reproducible dataset recipes, indexed samples, incremental Zarr storage, and
  optional PyTorch, xarray, and pandas adapters.
- Configuration round-tripping through the extensible `ComponentFactory`.
- Professional MkDocs documentation, API references, and executable notebook
  tutorials.
- Continuous integration and GitHub Pages workflows.

### Changed

- Reorganized the public package into `systems`, `loads`, `sensors`,
  `simulation`, and `datasets` modules with clearer ownership boundaries.
- Replaced force-function argument lists with one validated `ForceInput`
  object.
- Replaced the original dense NPZ study workflow with explicit recipes and
  scalable Zarr-backed datasets.
- Beam models now use Euler-Bernoulli finite elements followed by modal
  reduction.
- Simulation results now retain clean and measured signals, state histories,
  applied loads, matrices, modes, component configuration, and seeds.

### Removed

- The `model`, `excitation`, and singular `sensor` module layout from version
  0.1.
- The original `Study`, dense `Dataset`, and marimo walkthrough APIs.

## 0.1.0

- Initial public package structure for MDOF and analytical beam simulations.
