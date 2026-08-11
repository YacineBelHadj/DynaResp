# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#     "dynaresp @ git+https://github.com/YacineBelHadj/DynaResp.git@v0.2.0",
#     "marimo>=0.23.16,<0.24",
#     "matplotlib>=3.9",
#     "numpy>=1.26",
#     "pandas>=2.2",
#     "xarray>=2024.1",
# ]
# ///

import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    import marimo as mo
    from dynaresp import (
        Choice,
        DatasetRecipe,
        LogUniform,
        Normal,
        StructuralDataset,
        TimeGrid,
        Uniform,
        factory,
        loads,
        sensors,
        systems,
    )

    plt.rcParams.update(
        {
            "axes.grid": True,
            "figure.dpi": 110,
            "figure.figsize": (9.0, 4.0),
        }
    )
    return (
        Choice,
        DatasetRecipe,
        LogUniform,
        Normal,
        Path,
        StructuralDataset,
        TemporaryDirectory,
        TimeGrid,
        Uniform,
        factory,
        json,
        loads,
        mo,
        np,
        pd,
        plt,
        sensors,
        systems,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # DynaResp: an interactive tour from equations to datasets

    This notebook is a slow, practical introduction to **DynaResp**. It starts
    with a two-mass mechanical model, then builds toward beams, moving loads,
    realistic sensors, reproducible simulation, configuration factories, and
    machine-learning-ready datasets.

    You do not need to know the package beforehand. Change the controls and
    watch dependent cells update automatically. Marimo keeps the values on the
    page consistent, so a plot cannot silently show an older model than the code
    above it.

    **Units used in this tour**

    | Quantity | Unit |
    |---|---|
    | Mass | kg |
    | Stiffness | N/m |
    | Damping | N s/m |
    | Force | N |
    | Frequency | Hz |
    | Position and displacement | m |
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. The package's mental model

    DynaResp follows the structural dynamics equation

    \[
    M\ddot q(t) + C\dot q(t) + Kq(t) = f(t).
    \]

    - A **system** owns the matrices and spatial projection rules.
    - A **load** creates force in space and time.
    - A **sensor** observes displacement, velocity, or acceleration.
    - A **measurement effect** changes only the measured signal, not the physics.
    - A **simulation result** keeps measurements and complete physical truth.
    - A **dataset recipe** repeats the experiment with controlled variation.

    The same interfaces work for discrete MDOF models and reduced beam models.
    """)


@app.cell
def _(mo):
    lower_mass = mo.ui.slider(
        600,
        2000,
        step=50,
        value=1200,
        label="Lower mass [kg]",
    )
    upper_mass = mo.ui.slider(
        400,
        1600,
        step=50,
        value=850,
        label="Upper mass [kg]",
    )
    ground_stiffness = mo.ui.slider(
        0.5,
        3.0,
        step=0.05,
        value=1.4,
        label="Ground spring [MN/m]",
    )
    coupling_stiffness = mo.ui.slider(
        0.2,
        2.0,
        step=0.05,
        value=0.75,
        label="Coupling spring [MN/m]",
    )
    mo.vstack(
        [
            mo.md("### Assemble a two-degree-of-freedom system"),
            mo.hstack([lower_mass, upper_mass], widths="equal"),
            mo.hstack([ground_stiffness, coupling_stiffness], widths="equal"),
        ]
    )
    return coupling_stiffness, ground_stiffness, lower_mass, upper_mass


@app.cell
def _(
    coupling_stiffness,
    ground_stiffness,
    lower_mass,
    np,
    systems,
    upper_mass,
):
    lower_damping = 900.0
    coupling_damping = 500.0
    ground_k = ground_stiffness.value * 1.0e6
    coupling_k = coupling_stiffness.value * 1.0e6

    assembled_system = (
        systems.MDOFSystem()
        .attach_mass(
            name="lower",
            mass=float(lower_mass.value),
            to="ground",
            stiffness=ground_k,
            damping=lower_damping,
        )
        .attach_mass(
            name="upper",
            mass=float(upper_mass.value),
            to="lower",
            stiffness=coupling_k,
            damping=coupling_damping,
        )
    )

    direct_system = systems.MDOFSystem(
        M=np.diag([lower_mass.value, upper_mass.value]),
        C=np.array(
            [
                [lower_damping + coupling_damping, -coupling_damping],
                [-coupling_damping, coupling_damping],
            ]
        ),
        K=np.array(
            [
                [ground_k + coupling_k, -coupling_k],
                [-coupling_k, coupling_k],
            ]
        ),
        labels=["lower", "upper"],
    )
    return assembled_system, direct_system


@app.cell
def _(assembled_system, direct_system, mo, np, pd):
    _labels = ["lower", "upper"]
    _matrix_views = []
    for _symbol, _assembled, _direct in zip(
        ("M", "C", "K"),
        assembled_system.matrices(),
        direct_system.matrices(),
        strict=True,
    ):
        _equal = np.allclose(_assembled, _direct)
        _table = pd.DataFrame(_assembled, index=_labels, columns=_labels)
        _matrix_views.append(
            mo.vstack(
                [
                    mo.md(f"**{_symbol} matrix** - equal: `{_equal}`"),
                    mo.ui.table(_table, pagination=False),
                ]
            )
        )

    mo.vstack(
        [
            mo.callout(
                mo.md(
                    r"""
                    A spring or dashpot between two masses contributes to **both**
                    diagonal entries and to two negative off-diagonal entries. That
                    is why the coupling stiffness appears as
                    $k\begin{bmatrix}1&-1\\-1&1\end{bmatrix}$. Leaving it out of
                    the lower diagonal defines a different physical system.
                    """
                ),
                kind="info",
            ),
            mo.hstack(_matrix_views, widths="equal"),
        ]
    )


@app.cell
def _(assembled_system, direct_system, mo, np, pd, plt):
    assembled_modes = assembled_system.modal_analysis()
    direct_modes = direct_system.modal_analysis()

    _frequency_table = pd.DataFrame(
        {
            "mode": [1, 2],
            "assembled [Hz]": assembled_modes.frequencies_hz,
            "direct [Hz]": direct_modes.frequencies_hz,
            "absolute difference": np.abs(
                assembled_modes.frequencies_hz - direct_modes.frequencies_hz
            ),
        }
    )

    _figure, _axis = plt.subplots(figsize=(7.5, 3.8))
    for _mode_index, _shape in enumerate(assembled_modes.mode_shapes, start=1):
        _normalized = _shape / np.max(np.abs(_shape))
        _axis.plot(
            _normalized,
            [1, 2],
            marker="o",
            label=f"mode {_mode_index}",
        )
    _axis.axvline(0.0, color="0.5", linewidth=0.8)
    _axis.set(
        xlabel="Normalized modal amplitude",
        ylabel="Mass",
        title="Two-mass mode shapes",
        yticks=[1, 2],
        yticklabels=["lower", "upper"],
    )
    _axis.legend()
    _figure.tight_layout()

    mo.hstack(
        [mo.ui.table(_frequency_table.round(6), pagination=False), _figure],
        widths="equal",
    )


@app.cell
def _(mo):
    mo.md(r"""
    ### What modal analysis returns

    `modal_analysis()` solves the generalized eigenproblem
    $K\phi=\omega^2M\phi$. Frequencies therefore depend on `M` and `K`.
    The current implementation reports **undamped natural frequencies**;
    `C` affects time simulation but not these values.

    `mode_shapes` is organized as `(mode, position)`. For an MDOF model,
    positions are DOF indices. For a beam, positions are physical coordinates
    supplied by the caller.
    """)


@app.cell
def _(mo):
    story_count = mo.ui.slider(2, 6, step=1, value=4, label="Number of stories")
    building_damping = mo.ui.slider(
        0.0,
        0.08,
        step=0.005,
        value=0.02,
        label="Modal damping ratio",
    )
    mo.vstack(
        [
            mo.md("## 2. A shear building"),
            mo.md(
                "Each story contributes one mass and one lateral spring. "
                "The first spring connects floor 1 to ground; later springs "
                "connect neighboring floors."
            ),
            mo.hstack([story_count, building_damping], widths="equal"),
        ]
    )
    return building_damping, story_count


@app.cell
def _(building_damping, np, story_count, systems):
    _count = int(story_count.value)
    building_system = systems.ShearBuilding(
        masses=np.linspace(1100.0, 800.0, _count),
        stiffnesses=np.linspace(1.2e6, 6.0e5, _count),
        damping_ratio=float(building_damping.value),
        labels=[f"floor_{_index + 1}" for _index in range(_count)],
    )
    building_modes = building_system.modal_analysis()
    return building_modes, building_system


@app.cell
def _(building_modes, building_system, mo, np, pd, plt):
    _figure, _axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    _image = _axes[0].imshow(building_system.K, cmap="viridis")
    _figure.colorbar(_image, ax=_axes[0], label="N/m")
    _axes[0].set(title="Assembled stiffness matrix", xlabel="DOF", ylabel="DOF")

    for _mode_index in range(min(4, building_system.ndof)):
        _shape = building_modes.mode_shapes[_mode_index]
        _shape = _shape / np.max(np.abs(_shape))
        _axes[1].plot(
            _shape,
            np.arange(1, building_system.ndof + 1),
            marker="o",
            label=f"mode {_mode_index + 1}",
        )
    _axes[1].axvline(0.0, color="0.5", linewidth=0.8)
    _axes[1].set(
        title="First mode shapes",
        xlabel="Normalized amplitude",
        ylabel="Floor",
    )
    _axes[1].legend(fontsize=8)
    _figure.tight_layout()

    _frequencies = pd.DataFrame(
        {
            "mode": np.arange(1, building_system.ndof + 1),
            "frequency [Hz]": building_modes.frequencies_hz,
        }
    )
    mo.vstack(
        [
            mo.md(f"The solver has `{building_system.ndof}` generalized coordinates."),
            mo.hstack(
                [mo.ui.table(_frequencies.round(4), pagination=False), _figure],
                widths=[0.28, 0.72],
            ),
        ]
    )


@app.cell
def _(mo):
    beam_boundary = mo.ui.dropdown(
        options=[
            "Simply supported",
            "Cantilever",
            "Fixed-fixed",
            "Fixed-pinned",
            "Free-free",
        ],
        value="Simply supported",
        label="Boundary condition",
    )
    damage_position = mo.ui.slider(
        0.25,
        4.75,
        step=0.25,
        value=2.5,
        label="Damage position [m]",
    )
    damage_severity = mo.ui.slider(
        0.0,
        0.5,
        step=0.025,
        value=0.2,
        label="Stiffness reduction",
    )
    mo.vstack(
        [
            mo.md("## 3. Beams, boundary conditions, and local damage"),
            mo.md(
                "DynaResp assembles Euler-Bernoulli finite elements internally, "
                "then retains a small set of modal coordinates for simulation."
            ),
            beam_boundary,
            mo.hstack([damage_position, damage_severity], widths="equal"),
        ]
    )
    return beam_boundary, damage_position, damage_severity


@app.cell
def _(beam_boundary, damage_position, damage_severity, np, systems):
    beam_types = {
        "Simply supported": systems.SimplySupportedBeam,
        "Cantilever": systems.CantileverBeam,
        "Fixed-fixed": systems.FixedFixedBeam,
        "Fixed-pinned": systems.FixedPinnedBeam,
        "Free-free": systems.FreeFreeBeam,
    }
    beam_parameters = {
        "length": 5.0,
        "material": "steel",
        "section": ("rectangular", 0.10, 0.02),
        "damping_ratio": 0.01,
        "n_elements": 24,
        "n_modes": 6,
    }
    active_beam = beam_types[beam_boundary.value](**beam_parameters)
    damaged_beam = active_beam.with_parameters(
        {
            "damage.position": float(damage_position.value),
            "damage.severity": float(damage_severity.value),
        }
    )
    beam_positions = np.linspace(0.0, active_beam.length, 201)
    healthy_beam_modes = active_beam.modal_analysis(positions=beam_positions)
    damaged_beam_modes = damaged_beam.modal_analysis(positions=beam_positions)
    return (
        active_beam,
        beam_parameters,
        beam_positions,
        beam_types,
        damaged_beam_modes,
        healthy_beam_modes,
    )


@app.cell
def _(
    beam_positions,
    damage_position,
    damaged_beam_modes,
    healthy_beam_modes,
    mo,
    np,
    pd,
    plt,
):
    _frequency_change = 100.0 * (
        damaged_beam_modes.frequencies_hz / healthy_beam_modes.frequencies_hz - 1.0
    )
    _frequency_table = pd.DataFrame(
        {
            "mode": np.arange(1, healthy_beam_modes.frequencies_hz.size + 1),
            "healthy [Hz]": healthy_beam_modes.frequencies_hz,
            "damaged [Hz]": damaged_beam_modes.frequencies_hz,
            "change [%]": _frequency_change,
        }
    )

    _figure, _axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for _mode_index in range(3):
        _healthy = healthy_beam_modes.mode_shapes[_mode_index].copy()
        _damaged = damaged_beam_modes.mode_shapes[_mode_index].copy()
        _healthy /= np.max(np.abs(_healthy))
        _damaged /= np.max(np.abs(_damaged))
        if np.dot(_healthy, _damaged) < 0.0:
            _damaged *= -1.0
        _axes[0].plot(beam_positions, _healthy, label=f"mode {_mode_index + 1}")
        _axes[1].plot(beam_positions, _damaged, label=f"mode {_mode_index + 1}")
    for _axis, _title in zip(
        _axes,
        ("Healthy beam", "Locally damaged beam"),
        strict=True,
    ):
        _axis.axhline(0.0, color="0.5", linewidth=0.8)
        _axis.axvline(
            damage_position.value,
            color="tab:red",
            linewidth=0.9,
            linestyle="--",
        )
        _axis.set(xlabel="Position [m]", ylabel="Normalized shape", title=_title)
        _axis.legend(fontsize=8)
    _figure.tight_layout()

    mo.vstack(
        [
            mo.callout(
                mo.md(
                    "Damage is a fractional stiffness reduction in the finite "
                    "element containing the selected position. It is a useful "
                    "controlled benchmark model, not a complete crack model."
                ),
                kind="warn",
            ),
            mo.hstack(
                [mo.ui.table(_frequency_table.round(4), pagination=False), _figure],
                widths=[0.38, 0.62],
            ),
        ]
    )


@app.cell
def _(beam_parameters, beam_types, mo, pd):
    _rows = []
    for _name, _beam_type in beam_types.items():
        _beam = _beam_type(**beam_parameters)
        _frequencies = _beam.modal_analysis().frequencies_hz
        _rows.append(
            {
                "boundary": _name,
                **{
                    f"f{_index + 1} [Hz]": _frequency
                    for _index, _frequency in enumerate(_frequencies[:4])
                },
            }
        )
    boundary_table = pd.DataFrame(_rows)
    mo.vstack(
        [
            mo.md("### All five beam families share the same public interface"),
            mo.ui.table(boundary_table.round(3), pagination=False),
            mo.md(
                "Boundary conditions change which displacements and rotations are "
                "constrained, so they strongly change the modal spectrum."
            ),
        ]
    )


@app.cell
def _(mo):
    load_kind = mo.ui.dropdown(
        options=[
            "Harmonic",
            "White noise",
            "Impulse",
            "Chirp",
            "Measured time series",
            "Harmonic + noise",
            "Moving point",
            "Two wheels",
            "Runner",
        ],
        value="Two wheels",
        label="Load model",
    )
    load_magnitude = mo.ui.slider(
        100,
        5000,
        step=100,
        value=3000,
        label="Force scale [N]",
    )
    load_frequency = mo.ui.slider(
        0.5,
        20.0,
        step=0.5,
        value=3.0,
        label="Frequency [Hz]",
    )
    load_speed = mo.ui.slider(
        0.5,
        5.0,
        step=0.25,
        value=2.5,
        label="Speed [m/s]",
    )
    mo.vstack(
        [
            mo.md("## 4. Loads live in space and time"),
            mo.md(
                "A load first creates a physical `LoadHistory`. The structural "
                "system then projects that history into its generalized coordinates."
            ),
            load_kind,
            mo.hstack(
                [load_magnitude, load_frequency, load_speed],
                widths="equal",
            ),
        ]
    )
    return load_frequency, load_kind, load_magnitude, load_speed


@app.cell
def _(
    TimeGrid,
    active_beam,
    load_frequency,
    load_kind,
    load_magnitude,
    load_speed,
    loads,
    np,
):
    explorer_grid = TimeGrid(duration=2.5, sampling_rate=200.0)
    _position = 0.5 * active_beam.length
    _magnitude = float(load_magnitude.value)
    _frequency = float(load_frequency.value)
    _speed = float(load_speed.value)

    _source_time = np.linspace(0.0, explorer_grid.duration, 51)
    _source_values = _magnitude * np.sin(2.0 * np.pi * _frequency * _source_time)
    _load_options = {
        "Harmonic": loads.Harmonic(
            position=_position,
            amplitude=_magnitude,
            frequency=_frequency,
        ),
        "White noise": loads.WhiteNoise(position=_position, rms=_magnitude),
        "Impulse": loads.Impulse(
            position=_position,
            magnitude=_magnitude / 100.0,
            time=0.5,
        ),
        "Chirp": loads.Chirp(
            position=_position,
            amplitude=_magnitude,
            start_frequency=0.5,
            end_frequency=max(1.0, _frequency),
            sweep_duration=2.0,
        ),
        "Measured time series": loads.TimeSeries(
            position=_position,
            values=_source_values,
            sample_times=_source_time,
        ),
        "Harmonic + noise": loads.Harmonic(
            position=_position,
            amplitude=_magnitude,
            frequency=_frequency,
        )
        + loads.WhiteNoise(position=_position, rms=0.15 * _magnitude),
        "Moving point": loads.MovingLoad(value=-_magnitude, speed=_speed),
        "Two wheels": loads.TwoWheelLoad(
            front_load=-_magnitude,
            rear_load=-0.85 * _magnitude,
            speed=_speed,
            wheel_spacing=1.0,
            start_position=1.0,
        ),
        "Runner": loads.RunnerLoad(
            mass=70.0,
            speed=_speed,
            step_frequency=2.0,
            contact_duration=0.20,
        ),
    }
    active_load = _load_options[load_kind.value]
    load_history = active_load.generate(
        active_beam,
        explorer_grid.values,
        np.random.default_rng(42),
    )
    generalized_load = active_beam.project_load(
        load_history.coordinates,
        load_history.values,
    )
    return active_load, explorer_grid, generalized_load, load_history


@app.cell
def _(active_load, explorer_grid, generalized_load, load_history, mo, plt):
    _figure, _axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    _axes[0].plot(explorer_grid.values, load_history.values.sum(axis=0))
    _axes[0].set(
        title="Total physical force",
        xlabel="Time [s]",
        ylabel="Force [N]",
    )
    for _mode_index in range(min(4, generalized_load.shape[0])):
        _axes[1].plot(
            explorer_grid.values,
            generalized_load[_mode_index],
            label=f"mode {_mode_index + 1}",
        )
    _axes[1].set(
        title="Projected generalized force",
        xlabel="Time [s]",
        ylabel="Generalized force",
    )
    _axes[1].legend(fontsize=8)
    _figure.tight_layout()

    mo.vstack(
        [
            mo.md(
                f"`{type(active_load).__name__}` produced physical values with "
                f"shape `{load_history.values.shape}` and generalized values with "
                f"shape `{generalized_load.shape}`."
            ),
            _figure,
        ]
    )


@app.cell
def _(active_beam, explorer_grid, loads, np):
    def distributed_burst(inputs: loads.ForceInput) -> np.ndarray:
        spatial_shape = np.sin(np.pi * inputs.coordinates / active_beam.length)
        carrier = np.sin(2.0 * np.pi * 7.0 * inputs.time)
        envelope = np.exp(-(((inputs.time - 1.2) / 0.35) ** 2))
        profile = 500.0 * envelope * carrier
        return spatial_shape[:, None] * profile[None, :]

    function_load = loads.FunctionLoad(distributed_burst)
    function_history = function_load.generate(
        active_beam,
        explorer_grid.values,
        np.random.default_rng(7),
    )
    return (function_history,)


@app.cell
def _(explorer_grid, function_history, mo, plt):
    _figure, _axis = plt.subplots(figsize=(9.0, 3.8))
    _field = _axis.pcolormesh(
        explorer_grid.values,
        function_history.coordinates,
        function_history.values,
        shading="auto",
        cmap="coolwarm",
    )
    _figure.colorbar(_field, ax=_axis, label="Force [N]")
    _axis.set(
        title="A custom distributed burst",
        xlabel="Time [s]",
        ylabel="Beam position [m]",
    )
    _figure.tight_layout()
    mo.vstack(
        [
            mo.md(
                "### Custom forces use one structured input\n\n"
                "`FunctionLoad` calls a function with a `ForceInput` dataclass. "
                "It contains validated `time`, `coordinates`, and a seeded NumPy "
                "generator. The function must return `(coordinate, time)` values."
            ),
            _figure,
        ]
    )


@app.cell
def _(mo):
    sensor_snr = mo.ui.slider(
        10,
        60,
        step=1,
        value=30,
        label="Accelerometer SNR [dB]",
    )
    simulation_seed = mo.ui.number(
        start=0,
        stop=1_000_000,
        step=1,
        value=42,
        label="Random seed",
    )
    mo.vstack(
        [
            mo.md("## 5. Sensors, effects, and one complete simulation"),
            mo.md(
                "Sensors select a physical quantity and position. Effects are "
                "applied afterward, in declaration order, to form measured data."
            ),
            mo.hstack([sensor_snr, simulation_seed], widths="equal"),
        ]
    )
    return sensor_snr, simulation_seed


@app.cell
def _(
    active_beam,
    active_load,
    explorer_grid,
    sensor_snr,
    sensors,
    simulation_seed,
):
    sensor_layout = [
        sensors.Accelerometer(
            position=0.25 * active_beam.length,
            effects=[
                sensors.Sensitivity(factor=1.02),
                sensors.Bias(value=0.01),
                sensors.GaussianNoise(snr_db=float(sensor_snr.value)),
            ],
        ),
        sensors.VelocitySensor(
            position=0.50 * active_beam.length,
            effects=[sensors.GaussianNoise(standard_deviation=1.0e-5)],
        ),
        sensors.DisplacementSensor(
            position=0.75 * active_beam.length,
            effects=[
                sensors.Quantization(bits=14, full_scale=0.10),
                sensors.Dropout(probability=0.005),
            ],
        ),
    ]
    simulation_result = active_beam.simulate(
        load=active_load,
        sensors=sensor_layout,
        duration=explorer_grid.duration,
        sampling_rate=explorer_grid.sampling_rate,
        seed=int(simulation_seed.value),
    )
    return sensor_layout, simulation_result


@app.cell
def _(mo, pd, simulation_result):
    result_shapes = pd.DataFrame(
        [
            ("time", simulation_result.time.shape, "seconds"),
            ("signal", simulation_result.signal.shape, "measured sensor data"),
            (
                "clean_signal",
                simulation_result.clean_signal.shape,
                "sensor data before effects",
            ),
            (
                "displacement",
                simulation_result.displacement.shape,
                "generalized state",
            ),
            ("velocity", simulation_result.velocity.shape, "generalized state"),
            (
                "acceleration",
                simulation_result.acceleration.shape,
                "generalized state",
            ),
            ("force", simulation_result.force.shape, "generalized force"),
            (
                "load_values",
                simulation_result.load_values.shape,
                "physical force field",
            ),
            (
                "mode_shapes",
                simulation_result.mode_shapes.shape,
                "physical modal shapes",
            ),
        ],
        columns=["field", "shape", "meaning"],
    )
    mo.vstack(
        [
            mo.md("### `SimulationResult` keeps measurements and ground truth"),
            mo.ui.table(result_shapes, pagination=False),
        ]
    )


@app.cell
def _(mo, plt, simulation_result):
    _labels = [
        ("Acceleration", "m/s^2"),
        ("Velocity", "m/s"),
        ("Displacement", "m"),
    ]
    _figure, _axes = plt.subplots(3, 1, figsize=(10.0, 7.0), sharex=True)
    for _index, (_axis, (_quantity, _unit)) in enumerate(
        zip(_axes, _labels, strict=True)
    ):
        _axis.plot(
            simulation_result.time,
            simulation_result.clean_signal[_index],
            label="clean",
            linewidth=1.2,
        )
        _axis.plot(
            simulation_result.time,
            simulation_result.signal[_index],
            label="measured",
            linewidth=0.8,
            alpha=0.8,
        )
        _axis.set(title=_quantity, ylabel=_unit)
    _axes[0].legend(ncols=2)
    _axes[-1].set_xlabel("Time [s]")
    _figure.tight_layout()

    mo.vstack(
        [
            mo.callout(
                mo.md(
                    "`clean_signal` is the exact sensor projection of the state. "
                    "`signal` is what remains after sensitivity, bias, noise, "
                    "quantization, clipping, or dropout effects. The underlying "
                    "state arrays are never modified by those effects."
                ),
                kind="info",
            ),
            _figure,
        ]
    )


@app.cell
def _(mo, np, plt, sensors):
    _reference_time = np.linspace(0.0, 1.0, 300, endpoint=False)
    _reference = np.sin(2.0 * np.pi * 3.0 * _reference_time)
    _effect_library = {
        "Gaussian noise": sensors.GaussianNoise(standard_deviation=0.08),
        "Bias": sensors.Bias(value=0.25),
        "Sensitivity": sensors.Sensitivity(factor=1.25),
        "Clipping": sensors.Clipping(minimum=-0.55, maximum=0.55),
        "Quantization": sensors.Quantization(bits=4, full_scale=1.0),
        "Dropout": sensors.Dropout(probability=0.10),
    }
    _figure, _axes = plt.subplots(3, 2, figsize=(10.0, 7.0), sharex=True)
    for _index, (_axis, (_name, _effect)) in enumerate(
        zip(_axes.flat, _effect_library.items(), strict=True)
    ):
        _measured = _effect.apply(
            _reference,
            np.random.default_rng(100 + _index),
        )
        _axis.plot(_reference_time, _reference, color="0.65", label="clean")
        _axis.plot(_reference_time, _measured, linewidth=0.9, label="effect")
        _axis.set_title(_name)
    _axes[0, 0].legend(ncols=2, fontsize=8)
    for _axis in _axes[-1]:
        _axis.set_xlabel("Time [s]")
    _figure.tight_layout()
    mo.vstack([mo.md("### Every measurement effect in isolation"), _figure])


@app.cell
def _(
    active_beam,
    active_load,
    explorer_grid,
    mo,
    np,
    sensor_layout,
    simulation_result,
    simulation_seed,
):
    _same_seed = active_beam.simulate(
        load=active_load,
        sensors=sensor_layout,
        duration=explorer_grid.duration,
        sampling_rate=explorer_grid.sampling_rate,
        seed=int(simulation_seed.value),
    )
    _different_seed = active_beam.simulate(
        load=active_load,
        sensors=sensor_layout,
        duration=explorer_grid.duration,
        sampling_rate=explorer_grid.sampling_rate,
        seed=int(simulation_seed.value) + 1,
    )
    _same = np.array_equal(simulation_result.signal, _same_seed.signal)
    _different = not np.array_equal(
        simulation_result.signal,
        _different_seed.signal,
    )
    mo.callout(
        mo.md(
            f"**Reproducibility check:** same seed gives identical values: "
            f"`{_same}`. Changing the seed changes stochastic values: "
            f"`{_different}`. A seed controls random loads and sensor effects; "
            "it does not weaken the physical model."
        ),
        kind="success",
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. Configuration and the factory boundary

    Built-in systems, loads, sensors, effects, distributions, and recipes can
    describe themselves with JSON-compatible dictionaries. The factory is the
    one place that maps those descriptions back to concrete Python objects.

    This separation is useful for experiment files, services, command-line
    tools, and reproducible datasets. Domain classes do not need to import and
    construct every other concrete class.
    """)


@app.cell
def _(DatasetRecipe, Uniform, active_beam, active_load, json, sensor_layout):
    configured_recipe = DatasetRecipe(
        system=active_beam,
        load=active_load,
        sensors=sensor_layout,
        vary={"damage.severity": Uniform(0.0, 0.30)},
        duration=1.0,
        sampling_rate=100.0,
    )
    recipe_config = configured_recipe.to_config()
    recipe_json = json.dumps(recipe_config, indent=2)
    return recipe_config, recipe_json


@app.cell
def _(factory, mo, np, recipe_config, recipe_json):
    restored_recipe = factory.create_recipe(recipe_config)
    _original_frequencies = restored_recipe.system.modal_analysis().frequencies_hz
    _round_trip = restored_recipe.to_config() == recipe_config
    mo.vstack(
        [
            mo.callout(
                mo.md(
                    f"Factory round-trip preserved the complete configuration: "
                    f"`{_round_trip}`. Reconstructed frequencies are "
                    f"`{np.round(_original_frequencies, 3)}` Hz."
                ),
                kind="success",
            ),
            mo.accordion(
                {
                    "Open the complete JSON configuration": mo.md(
                        f"```json\n{recipe_json}\n```"
                    )
                }
            ),
        ]
    )


@app.cell
def _(mo):
    dataset_size = mo.ui.slider(
        4,
        12,
        step=1,
        value=6,
        label="Number of samples",
    )
    dataset_seed = mo.ui.number(
        start=0,
        stop=1_000_000,
        step=1,
        value=2026,
        label="Dataset seed",
    )
    mo.vstack(
        [
            mo.md("## 7. From one experiment to a reproducible dataset"),
            mo.md(
                "A `DatasetRecipe` varies named physical parameters and generates "
                "independent indexed samples. Each sample retains its targets, "
                "measurements, matrices, modes, forces, states, and provenance."
            ),
            mo.hstack([dataset_size, dataset_seed], widths="equal"),
        ]
    )
    return dataset_seed, dataset_size


@app.cell
def _(
    Choice,
    DatasetRecipe,
    LogUniform,
    Normal,
    Uniform,
    dataset_seed,
    dataset_size,
    loads,
    sensors,
    systems,
):
    dataset_system = systems.ShearBuilding(
        masses=[1000.0, 900.0, 800.0],
        stiffnesses=[1.0e6, 8.0e5, 6.0e5],
        damping_ratio=0.02,
        labels=["floor_1", "floor_2", "floor_3"],
    )
    dataset_load = loads.WhiteNoise(dof=0, rms=1000.0)
    dataset_sensors = [
        sensors.Accelerometer(
            position=float(_floor),
            effects=[sensors.GaussianNoise(snr_db=30.0)],
        )
        for _floor in range(3)
    ]
    dataset_recipe = DatasetRecipe(
        system=dataset_system,
        load=dataset_load,
        sensors=dataset_sensors,
        vary={
            "masses": Uniform(800.0, 1200.0),
            "stiffnesses": LogUniform(5.0e5, 1.5e6),
            "damping_ratio": Normal(0.02, 0.002),
            "load.rms": Uniform(500.0, 1500.0),
            "load.mean": Choice([-50.0, 0.0, 50.0]),
        },
        duration=1.25,
        sampling_rate=100.0,
    )
    generated_dataset = dataset_recipe.generate(
        n_samples=int(dataset_size.value),
        seed=int(dataset_seed.value),
        workers=1,
    )
    return dataset_recipe, generated_dataset


@app.cell
def _(generated_dataset, mo, pd):
    first_sample = generated_dataset[0]
    sample_inventory = pd.DataFrame(
        [
            ("signal", first_sample.signal.shape),
            ("clean_signal", first_sample.clean_signal.shape),
            ("mass_matrix", first_sample.system["mass_matrix"].shape),
            ("mode_shapes", first_sample.modal["mode_shapes"].shape),
            ("generalized_force", first_sample.load["force"].shape),
            ("physical_load", first_sample.load["values"].shape),
        ],
        columns=["sample field", "shape"],
    )
    mo.vstack(
        [
            mo.md("### Inspect one complete training example"),
            mo.hstack(
                [
                    mo.ui.table(sample_inventory, pagination=False),
                    mo.md(
                        f"**Targets**\n\n```text\n{first_sample.target}\n```\n\n"
                        f"**Sample seed**: `{first_sample.metadata['seed']}`"
                    ),
                ],
                widths="equal",
            ),
            mo.accordion(
                {
                    "Dataset summary": mo.md(
                        f"```text\n{generated_dataset.summary()}\n```"
                    )
                }
            ),
        ]
    )


@app.cell
def _(generated_dataset, mo, np, plt):
    _properties = generated_dataset.properties()
    _mean_mass = np.asarray(
        [
            np.mean(generated_dataset[_index].target["masses"])
            for _index in range(len(generated_dataset))
        ]
    )
    _first_frequency = np.asarray(
        [
            generated_dataset[_index].modal["frequencies_hz"][0]
            for _index in range(len(generated_dataset))
        ]
    )

    _figure, _axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for _sample_index in range(min(4, len(generated_dataset))):
        _axes[0].plot(
            generated_dataset.time,
            generated_dataset[_sample_index].signal[-1],
            linewidth=0.8,
            label=f"sample {_sample_index}",
        )
    _axes[0].set(
        title="Top-floor measurements",
        xlabel="Time [s]",
        ylabel="Acceleration [m/s^2]",
    )
    _axes[0].legend(fontsize=8)
    _scatter = _axes[1].scatter(
        _mean_mass,
        _first_frequency,
        c=np.arange(len(generated_dataset)),
        cmap="viridis",
        s=55,
    )
    _figure.colorbar(_scatter, ax=_axes[1], label="Sample index")
    _axes[1].set(
        title="Targets remain linked to physics",
        xlabel="Mean sampled mass [kg]",
        ylabel="First frequency [Hz]",
    )
    _figure.tight_layout()
    mo.vstack(
        [
            _figure,
            mo.md("### Scalar properties as a pandas view"),
            mo.ui.table(_properties, page_size=6),
        ]
    )


@app.cell
def _(generated_dataset, mo):
    labeled_dataset = generated_dataset.to_xarray()
    mo.callout(
        mo.md(
            f"The xarray adapter adds named dimensions and coordinates. Current "
            f"sizes: `{dict(labeled_dataset.sizes)}`. The optional PyTorch adapter "
            "is intentionally not installed in this Molab notebook because it is a "
            "large dependency; use `dataset.to_torch(...)` in an ML environment."
        ),
        kind="info",
    )


@app.cell
def _(
    Path,
    StructuralDataset,
    TemporaryDirectory,
    dataset_recipe,
    dataset_seed,
    mo,
    np,
):
    with TemporaryDirectory() as _directory:
        _output = Path(_directory) / "small-building.zarr"
        _stored = dataset_recipe.generate(
            n_samples=3,
            output=_output,
            seed=int(dataset_seed.value),
            workers=1,
        )
        _reopened = StructuralDataset.open(_output)
        _round_trip = np.array_equal(_stored[0].signal, _reopened[0].signal)
        _array_count = len(_reopened.metadata["array_keys"])

    mo.callout(
        mo.md(
            f"**Incremental Zarr storage:** the recipe wrote three samples directly "
            f"to chunked arrays and reopened them without loading the whole store. "
            f"First sample round-trip: `{_round_trip}`; stored arrays: "
            f"`{_array_count}`. The temporary Molab store is now cleaned up."
        ),
        kind="success",
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 8. The packaged beam-damage benchmark

    `BeamDamage` is a versioned convenience entry point for structural health
    monitoring. It defines a cantilever, white-noise excitation, accelerometers,
    elastic and damage variation, separate train/test seeds, and Zarr storage.

    The production defaults are deliberately not executed in this interactive
    tour: 10,000 training samples and 2,000 test samples are real workloads.
    A small experiment looks like this:

    ```python
    from dynaresp.datasets import BeamDamage

    train = BeamDamage(
        root="./data",
        split="train",
        version="1.0",
        generate=True,
        n_samples=100,
        workers=4,
    )

    sample = train[0]
    print(sample.signal.shape)
    print(sample.target["damage_position"])
    print(sample.target["damage_severity"])
    ```

    Train and test splits use different fixed root seeds. Sample seeds are
    derived from the root seed and sample index, so changing worker count does
    not change generated values.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ## 9. Choosing the right entry point

    | Goal | Start with |
    |---|---|
    | Inspect matrices or modes | `system.matrices()` and `system.modal_analysis()` |
    | Run one physical experiment | `system.simulate(...)` |
    | Create several varied samples | `DatasetRecipe(...)` |
    | Generate directly from a system | `system.generate_dataset(...)` |
    | Save large generated data | `recipe.generate(output="data.zarr")` |
    | Reopen stored data lazily | `StructuralDataset.open(...)` |
    | Reconstruct JSON configuration | `factory.create_recipe(...)` |
    | Start a damage-learning benchmark | `BeamDamage(...)` |

    ### Important modeling limits

    - Beam dynamics use uniform Euler-Bernoulli elements and modal reduction.
    - Damage is one localized elemental stiffness reduction.
    - Moving loads are prescribed forces, not coupled vehicle-structure models.
    - Runner loads are idealized half-sine contacts.
    - Sensor effects are synthetic measurement transformations.

    These limits are features when you need transparent, reproducible synthetic
    experiments. They should also be stated clearly when interpreting results.
    """)


@app.cell
def _(mo):
    mo.callout(
        mo.md(
            "### You have traversed the complete DynaResp workflow\n\n"
            "You assembled discrete and beam systems, inspected modes, introduced "
            "damage, generated fixed and moving loads, defined a custom force with "
            "`ForceInput`, measured three physical quantities, applied all six "
            "sensor effects, verified deterministic seeds, round-tripped JSON "
            "through the factory, generated varied samples, and exercised pandas, "
            "xarray, and Zarr adapters."
        ),
        kind="success",
    )


if __name__ == "__main__":
    app.run()
