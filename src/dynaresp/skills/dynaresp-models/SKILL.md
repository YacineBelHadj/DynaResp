---
name: dynaresp-models
description: Build and simulate DynaResp MDOF systems and beams with explicit time and space axes, user-defined force matrices, and sensors. Use for structural setup, single simulations, or explaining their physical outputs.
---

# DynaResp models and simulations

Use the installed DynaResp API. These instructions describe the 0.6 API;
check `importlib.metadata.version("dynaresp")` and local signatures if the
environment differs. Install optional dependencies only when the task needs them.

## Model choices and axes

- `dr.ShearBuilding(masses, stiffnesses, damping_ratio=0.02)` accepts one positive
  mass and stiffness per story. The first spring connects to ground; later
  springs connect adjacent stories. All settings belong to the caller.
- `dr.MDOFSystem(M=M, C=C, K=K)` accepts explicit equally sized square matrices.
  Mass and stiffness are symmetric; mass is positive definite and stiffness is
  positive semidefinite. `MDOFSystem().attach_mass(...)` supports explicit topologies.
- `dr.Beam(length=..., material="steel", section=("rectangular", width, height),
  n_elements=..., n_modes=..., damping_ratio=...)` is a simply supported
  Euler–Bernoulli beam. Its internal finite-element mesh differs from the public
  spatial axis. Material and section presets can be overridden with numerical
  `young_modulus`, `density`, `area`, and `second_moment` arguments.
- Always define `time` and `positions` explicitly. Time must contain at least two
  finite, strictly increasing, uniformly spaced timestamps in seconds. Positions
  must be finite and strictly increasing. Use all zero-based DOF indices for MDOF;
  use physical coordinates along the span for beams. Sensors have their own positions.
- Force matrices have shape `(len(positions), len(time))`. A row is the force at
  that spatial coordinate. For a spatial force density, apply appropriate spatial
  weights before supplying nodal forces; the solver does not integrate density
  units automatically. Do not silently transpose the matrix or invent excitation
  parameters such as RPM.

## Minimal simulation

```python
import numpy as np
import dynaresp as dr

time = np.arange(256, dtype=float) / 128.0
positions = np.array([0.0, 1.0, 2.0])
system = dr.ShearBuilding(
    masses=[1000.0, 900.0, 800.0],
    stiffnesses=[1e6, 8e5, 6e5],
    damping_ratio=0.02,
)
force = np.zeros((len(positions), len(time)))
force[-1] = 20.0 * np.sin(2 * np.pi * 5.0 * time)
spec = dr.SimulationSpec(
    system=system,
    load=dr.loads.MatrixLoad(force),
    sensors=tuple(dr.sensors.Accelerometer(position=float(p)) for p in positions),
    time=time,
    positions=positions,
)
result = dr.run_simulation(spec, seed=42)
assert result.signal.shape == (3, len(time))
```

For a beam example, replace the system with
`dr.Beam(length=5.0, material="steel", section=("rectangular", 0.08, 0.015),
n_elements=10, n_modes=4)` and use positions such as `[1.25, 2.5, 3.75]` metres.
Rebuild the force matrix and sensors for that axis.

`SimulationSpec.load` requires a `Load`, so wrap a matrix with `MatrixLoad`.
In contrast, dataset `make_case(trial)` can return a raw force matrix directly.

## Interpret and check results

`result.signal` is `(sensor, time)` in sensor declaration order. It includes
sensor effects; `clean_signal` is before those effects. `load_values` is
`(position, time)`. `force` and the response arrays are in the system's
generalized coordinates; for beams these are modal coordinates, not physical
sensor displacement. Use sensors for physical responses.

The solver is linear and time invariant within each realization, starts at rest,
and holds force samples constant between timestamps. A temperature-dependent
model may differ across realizations; this does not implement stiffness varying
within a single time series. Report any assumed physical law as an example unless
the user supplied or calibrated it.

Inspect shapes, finite values, and signal plots before generating a population.
For exploration requests, show model settings, axes, forces, and responses;
add machine-learning training only when requested.
