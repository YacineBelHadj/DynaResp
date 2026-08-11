# Changelog

All notable changes to DynaResp are documented in this file.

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
