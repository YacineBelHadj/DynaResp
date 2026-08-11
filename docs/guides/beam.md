# Beam systems

<p class="lead">
Model uniform Euler-Bernoulli beams in physical coordinates while DynaResp
handles finite-element assembly and modal reduction internally.
</p>

## Boundary conditions

| Class | Boundary condition | Constrained ends |
| --- | --- | --- |
| `CantileverBeam` | Clamped-free | Left displacement and rotation |
| `SimplySupportedBeam` | Pinned-pinned | Displacement at both ends |
| `FixedFixedBeam` | Clamped-clamped | Displacement and rotation at both ends |
| `FixedPinnedBeam` | Clamped-pinned | Left displacement/rotation, right displacement |
| `FreeFreeBeam` | Unconstrained | None; includes rigid-body modes |

```python
from dynaresp import CantileverBeam

beam = CantileverBeam(
    length=5.0,
    young_modulus=210.0e9,
    density=7850.0,
    area=0.002,
    second_moment=6.67e-8,
    damping_ratio=0.01,
    n_elements=20,
    n_modes=6,
)
```

All physical properties must use one consistent unit system.

## Materials and sections

For common uniform sections, use a material and a geometric section instead of
calculating area and second moment manually:

```python
beam = CantileverBeam(
    length=5.0,
    material="steel",
    section=("rectangular", 0.10, 0.02),
    damping_ratio=0.01,
    n_elements=20,
    n_modes=6,
)
```

Built-in materials are `steel`, `aluminium`/`aluminum`, and `concrete`.

| Section | Definition |
| --- | --- |
| Rectangular | `("rectangular", width, height)` |
| Circular | `("circular", diameter)` |

Explicit `young_modulus`, `density`, `area`, or `second_moment` values override
the corresponding material or section value.

## Discretization and reduction

`n_elements` controls the Euler-Bernoulli finite-element mesh.
`n_modes` controls the number of retained mass-normalized modal coordinates.

```mermaid
flowchart LR
    P[Physical beam properties] --> F[Finite-element M and K]
    F --> B[Boundary constraints]
    B --> E[Generalized eigenproblem]
    E --> R[Reduced modal system]
```

The solver sees a reduced model:

```python
mass, damping, stiffness = beam.matrices()

print(mass.shape)  # (n_modes, n_modes)
print(beam.natural_frequencies)
```

The reduced mass matrix is the identity. Damping and stiffness are diagonal in
the retained modal basis.

!!! tip "Convergence"
    Increase `n_elements` until the frequencies of interest stabilize. Then
    choose `n_modes` to retain the frequency range needed by the load and
    sampling rate.

## Physical positions

Beam loads and sensors use positions along `[0, length]`:

```python
from dynaresp import loads, sensors

result = beam.simulate(
    load=loads.Harmonic(position=2.5, amplitude=100.0, frequency=3.0),
    sensors=[
        sensors.DisplacementSensor(position=1.0),
        sensors.Accelerometer(position=2.5),
        sensors.Accelerometer(position=4.0),
    ],
    duration=5.0,
    sampling_rate=200.0,
    seed=7,
)
```

Element shape functions map point forces and observations to the retained modal
coordinates. Loads do not contain beam-specific projection logic.

## Mode shapes at requested positions

```python
modal = beam.modal_analysis(positions=[0.0, 1.0, 2.5, 4.0, 5.0])

print(modal.frequencies_hz.shape)  # (n_modes,)
print(modal.mode_shapes.shape)  # (n_modes, 5 positions)
```

When positions are omitted, mode shapes are returned on a 101-point span grid.

## Local damage model

```python
damaged = beam.with_parameters(
    {
        "damage.position": 1.5,
        "damage.severity": 0.20,
    }
)
```

The element containing `damage.position` receives a fractional bending-
stiffness reduction. Severity must satisfy `0 <= severity < 1`.

!!! warning "Interpretation"
    This is a controlled synthetic-data parameterization, not a crack-
    mechanics model. The stored recipe identifies it as
    `single_element_stiffness_reduction`.

Beam recipes can vary `length`, `young_modulus`, `density`, `area`,
`second_moment`, `damping_ratio`, `damage.position`, and `damage.severity`.
