# Changelog

All notable changes to DynaResp are documented in this file.

## Unreleased

### Added

- Bundle portable agent skills for structural models, dataset generation, and
  cached Zarr/PyTorch loading, with discovery and installation commands.

### Changed

- Simplify the Molab notebook to package exploration, cache reuse, and batch
  loading measurements without model training.
- Record and display natural frequencies and mode shapes in the Molab notebook,
  using a finer beam position axis while retaining three response sensors.

## 0.6.0 - 2026-12-10

### Added

- Define structure and excitation in one native Optuna trial with `make_case`.
- Supply a force matrix indexed by position and time for MDOF and beam models.
- Reuse a completed Zarr dataset with `output` and `cache_key`.
- Read selected Zarr fields in batches through PyTorch's standard `DataLoader`,
  including shuffled indices and multi-worker loading.

## 0.5.1 - 2026-08-26

### Added

- Opt-in `tqdm` progress reporting for serial and parallel dataset generation.

## 0.5.0 - 2026-08-26

### Added

- Typed `Record` selector families for choosing exactly which simulation,
  coordinate, case-parameter, and metadata fields a dataset retains.
- `storage_dtype` support for compact floating-point storage while preserving
  integer case identifiers and sample seeds.

### Changed

- Dataset schema version 4 validates and exposes partial records without
  requiring signals, mode shapes, response histories, loads, or system matrices.
- Dataset generation now filters complete simulation results only at the
  recording seam and casts only the selected floating-point values.
- `generate_dataset()` now requires an explicit `record` selection.

### Removed

- Schema-version-3 dataset compatibility.

## 0.4.1 - 2026-08-25

### Changed

- Reissued the 0.4 release through GitHub trusted publishing. There are no
  runtime changes from 0.4.0.

## 0.4.0 - 2026-08-25

### Added

- Explicit `SimulationSpec` and `run_simulation` APIs for simulations that do
  not consult process-wide axis defaults.
- Controlled dataset designs through ordinary case mappings and Cartesian
  `parameter_grid()` cases.
- Exact point-force trajectories in load histories and simulation results.

### Changed

- Point and moving loads are projected at their physical coordinates; the
  spatial raster remains a diagnostic and storage representation.
- Dataset validation now checks the complete schema, axes, and cross-array
  shapes, and Zarr writes are transactional.
- Parameter and target views share one stored array per case value.
- Public system and load configuration is protected from accidental mutation
  after validation.
- `LoadHistory` stores distributed values and exact point-force components as
  its canonical state; the diagnostic `values` raster is derived on demand.
- Dataset builders now receive ordinary case mappings. This removes the public
  `Trial` API; random and correlated cases are constructed explicitly with the
  NumPy generator passed to `case_builder`.

### Removed

- Process-wide axis setters and the duplicate `simulate()` convenience APIs;
  simulations now use the single explicit `SimulationSpec` → `run_simulation()`
  path, and loads and datasets require caller-supplied axes.
- Automatic parameter-ownership tracking and duplicated `target/` arrays.

### Fixed

- Moving-load response no longer depends on the extent or resolution of the
  reporting position grid.
- Runner histories retain one vectorized contact component instead of one
  full-length component per footfall.
- Simulation respects custom overrides of the public `Load.generate()` method.
- Beam modal analysis retains valid low-frequency modes and modal-vector signs
  are deterministic.
- Empty sensor layouts produce valid Zarr chunk shapes, and the PyTorch dataset
  adapter can be pickled for worker processes.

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
