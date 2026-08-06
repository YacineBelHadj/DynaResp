"""Interactive DynaResp walkthrough built as a marimo notebook."""

import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(f"""
    # DynaResp: from one response to a reproducible study

    This notebook demonstrates the complete package workflow:

    1. interactively explore several force histories,
    2. assemble and excite a multi-degree-of-freedom model,
    3. simulate and animate a two-axle car crossing a beam,
    4. select response histories with sensors,
    5. sample built-in and custom distributions in a Study, and
    6. save and reload every recorded input and result.

    Run it with:

    ~~~bash
    uv sync --group notebooks
    uv run --group notebooks marimo edit examples/dynaresp_walkthrough.py
    ~~~
    """)
    return


@app.cell
def _():
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.animation import FuncAnimation

    from dynaresp import (
        Beam,
        Dataset,
        MassesInSeries,
        Normal,
        Sensor,
        Study,
        Uniform,
        chirp_force,
        combine_forces,
        gaussian_pulse_force,
        harmonic_force,
        moving_force,
        pulse_force,
        step_force,
    )

    return (
        Beam,
        Dataset,
        FuncAnimation,
        MassesInSeries,
        Normal,
        Path,
        Sensor,
        Study,
        TemporaryDirectory,
        Uniform,
        chirp_force,
        combine_forces,
        gaussian_pulse_force,
        harmonic_force,
        moving_force,
        np,
        plt,
        pulse_force,
        step_force,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Explore force histories

    Change the controls below to compare harmonic, step, rectangular pulse,
    Gaussian pulse, and chirp excitations. Every helper returns the same
    `(dof, time)` matrix shape, so the selected history can be passed directly
    to `model.excite(...)`.
    """)
    return


@app.cell
def _(mo):
    force_type_control = mo.ui.dropdown(
        options=["Harmonic", "Step", "Rectangular pulse", "Gaussian pulse", "Chirp"],
        value="Harmonic",
        label="Force type",
    )
    force_amplitude_control = mo.ui.slider(
        5.0,
        100.0,
        5.0,
        value=25.0,
        debounce=False,
        show_value=True,
        label="Amplitude [kN]",
    )
    force_frequency_control = mo.ui.slider(
        0.5,
        10.0,
        0.5,
        value=2.0,
        debounce=False,
        show_value=True,
        label="Frequency [Hz]",
    )
    force_start_control = mo.ui.slider(
        0.0,
        3.0,
        0.1,
        value=1.0,
        debounce=False,
        show_value=True,
        label="Start / center [s]",
    )
    force_duration_control = mo.ui.slider(
        0.1,
        2.0,
        0.1,
        value=0.8,
        debounce=False,
        show_value=True,
        label="Duration / width [s]",
    )
    force_time_control = mo.ui.slider(
        0.0,
        4.0,
        0.02,
        value=1.0,
        debounce=False,
        show_value=True,
        label="Inspect time [s]",
        full_width=True,
    )

    mo.vstack(
        [
            force_type_control,
            mo.hstack(
                [
                    force_amplitude_control,
                    force_frequency_control,
                    force_start_control,
                    force_duration_control,
                ],
                widths="equal",
            ),
            force_time_control,
        ]
    )
    return (
        force_amplitude_control,
        force_duration_control,
        force_frequency_control,
        force_start_control,
        force_time_control,
        force_type_control,
    )


@app.cell(hide_code=True)
def _(
    chirp_force,
    force_amplitude_control,
    force_duration_control,
    force_frequency_control,
    force_start_control,
    force_time_control,
    force_type_control,
    gaussian_pulse_force,
    harmonic_force,
    mo,
    np,
    plt,
    pulse_force,
    step_force,
):
    force_explorer_time = np.linspace(0.0, 4.0, 1001)
    force_explorer_space = np.array([0.0])
    force_explorer_common = {
        "space_dimension": force_explorer_space,
        "dof": 0,
        "amplitude": 1_000.0 * force_amplitude_control.value,
    }

    if force_type_control.value == "Harmonic":
        force_explorer_values = harmonic_force(
            force_explorer_time,
            **force_explorer_common,
            frequency=force_frequency_control.value,
        )
    elif force_type_control.value == "Step":
        force_explorer_values = step_force(
            force_explorer_time,
            **force_explorer_common,
            start_time=force_start_control.value,
        )
    elif force_type_control.value == "Rectangular pulse":
        force_explorer_values = pulse_force(
            force_explorer_time,
            **force_explorer_common,
            start_time=force_start_control.value,
            duration=force_duration_control.value,
        )
    elif force_type_control.value == "Gaussian pulse":
        force_explorer_values = gaussian_pulse_force(
            force_explorer_time,
            **force_explorer_common,
            center_time=force_start_control.value,
            standard_deviation=force_duration_control.value / 4.0,
        )
    else:
        force_explorer_values = chirp_force(
            force_explorer_time,
            **force_explorer_common,
            start_frequency=force_frequency_control.value,
            end_frequency=3.0 * force_frequency_control.value,
            duration=force_duration_control.value,
            start_time=force_start_control.value,
        )

    force_explorer_index = int(
        np.argmin(np.abs(force_explorer_time - force_time_control.value))
    )
    force_explorer_current_time = force_explorer_time[force_explorer_index]
    force_explorer_current_value = force_explorer_values[0, force_explorer_index]

    force_explorer_figure, force_explorer_axis = plt.subplots(figsize=(9, 3.8))
    force_explorer_axis.plot(
        force_explorer_time,
        force_explorer_values[0] / 1_000.0,
        color="tab:orange",
        linewidth=2.0,
    )
    force_explorer_axis.fill_between(
        force_explorer_time,
        force_explorer_values[0] / 1_000.0,
        alpha=0.15,
        color="tab:orange",
    )
    force_explorer_axis.axvline(
        force_explorer_current_time,
        color="tab:blue",
        linestyle="--",
        linewidth=1.2,
    )
    force_explorer_axis.scatter(
        [force_explorer_current_time],
        [force_explorer_current_value / 1_000.0],
        color="tab:blue",
        s=55,
        zorder=3,
    )
    force_explorer_axis.set(
        title=f"Interactive {force_type_control.value.lower()} force",
        xlabel="Time [s]",
        ylabel="Force [kN]",
        xlim=(force_explorer_time[0], force_explorer_time[-1]),
    )
    force_explorer_axis.axhline(0.0, color="black", linewidth=0.7)
    force_explorer_axis.grid(alpha=0.25)
    force_explorer_figure.tight_layout()

    mo.vstack(
        [
            force_explorer_figure,
            mo.md(
                f"At **t = {force_explorer_current_time:.2f} s**, the selected "
                f"force is **{force_explorer_current_value / 1_000.0:.2f} kN**."
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## 2. Simulate a two-level MDOF structure

    MassesInSeries assembles the mass, damping, and stiffness matrices.
    Force and response histories always use the shape (dof, time).
    """)
    return


@app.cell
def _(MassesInSeries, harmonic_force, np):
    mdof_model = MassesInSeries(
        mass=[2_000.0, 1_500.0],
        stiffness=[2.0e6, 1.0e6],
        damping=[800.0, 400.0],
        labels=("lower", "upper"),
    )
    mdof_time = np.arange(0.0, 2.0, 1.0 / 500.0)
    mdof_force = harmonic_force(
        mdof_time,
        space_dimension=mdof_model.space_dimension,
        dof=1,
        amplitude=10_000.0,
        frequency=3.0,
    )
    mdof_response = mdof_model.excite(
        mdof_force,
        mdof_time,
        interpolate_force=True,
    )

    {  # noqa: B018 - the final expression is displayed by marimo
        "natural frequencies [Hz]": mdof_model.natural_frequencies,
        "force shape": mdof_response.force.shape,
        "acceleration shape": mdof_response.acceleration.shape,
    }
    return mdof_model, mdof_response, mdof_time


@app.cell
def _(mdof_model, mdof_response, mdof_time, plt):
    mdof_figure, mdof_axis = plt.subplots(figsize=(9, 3.5))
    for mdof_dof, mdof_label in enumerate(mdof_model.labels):
        mdof_axis.plot(
            mdof_time,
            mdof_response.acceleration[mdof_dof],
            label=mdof_label,
        )
    mdof_axis.set(
        title="MDOF acceleration response",
        xlabel="Time [s]",
        ylabel="Acceleration [m/s^2]",
    )
    mdof_axis.grid(alpha=0.25)
    mdof_axis.legend()
    mdof_figure.tight_layout()
    mdof_figure
    return


@app.cell
def _(Sensor, mdof_response, mo):
    upper_acceleration_sensor = Sensor("acc", location=1)
    upper_acceleration = upper_acceleration_sensor.measure(mdof_response)

    mo.md(
        f"""
        A sensor selects one quantity at one valid location. The upper-level
        acceleration contains **{upper_acceleration.size} samples**, with a peak
        absolute value of **{abs(upper_acceleration).max():.3f} m/s^2**.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Simulate a car crossing an analytical beam

    This example represents a car using two equal axle loads. Each axle is
    projected into the beam's modal coordinates with `moving_force`, and the
    modal forces are added before integration. Change the vehicle controls to
    rerun the response and animation.
    """)
    return


@app.cell
def _(mo):
    car_weight_control = mo.ui.slider(
        10.0,
        100.0,
        5.0,
        value=30.0,
        debounce=True,
        show_value=True,
        label="Vehicle weight [kN]",
    )
    car_speed_control = mo.ui.slider(
        5.0,
        30.0,
        1.0,
        value=15.0,
        debounce=True,
        show_value=True,
        label="Speed [m/s]",
    )
    car_axle_spacing_control = mo.ui.slider(
        2.0,
        4.0,
        0.1,
        value=2.8,
        debounce=True,
        show_value=True,
        label="Axle spacing [m]",
    )
    mo.hstack(
        [car_weight_control, car_speed_control, car_axle_spacing_control],
        widths="equal",
    )
    return car_axle_spacing_control, car_speed_control, car_weight_control


@app.cell
def _(
    Beam,
    car_axle_spacing_control,
    car_speed_control,
    car_weight_control,
    combine_forces,
    moving_force,
    np,
):
    beam_model = Beam(
        length=20.0,
        young_modulus=30.0e9,
        density=2_500.0,
        area=1.2,
        second_moment=0.18,
        damping=0.02,
        n_modes=4,
    )
    car_speed = car_speed_control.value
    car_axle_spacing = car_axle_spacing_control.value
    car_axle_load = 500.0 * car_weight_control.value
    car_passage_duration = (beam_model.length + car_axle_spacing) / car_speed
    beam_time = np.arange(0.0, car_passage_duration + 1.0, 1.0 / 250.0)
    beam_front_axle_force = moving_force(
        beam_time,
        space_dimension=beam_model.space_dimension,
        mode_shapes=beam_model.mode_shapes,
        length=beam_model.length,
        amplitude=car_axle_load,
        speed=car_speed,
    )
    beam_rear_axle_force = moving_force(
        beam_time,
        space_dimension=beam_model.space_dimension,
        mode_shapes=beam_model.mode_shapes,
        length=beam_model.length,
        amplitude=car_axle_load,
        speed=car_speed,
        start_position=-car_axle_spacing,
    )
    beam_force = combine_forces(beam_front_axle_force, beam_rear_axle_force)
    beam_response = beam_model.excite(beam_force, beam_time)
    beam_positions = np.linspace(0.0, beam_model.length, 101)
    beam_displacement = beam_response.at_positions(
        beam_positions,
        quantity="displacement",
    )

    {  # noqa: B018 - the final expression is displayed by marimo
        "modal frequencies [Hz]": beam_model.natural_frequencies,
        "modal response shape": beam_response.displacement.shape,
        "physical response shape": beam_displacement.shape,
    }
    return beam_displacement, beam_model, beam_positions, beam_time


@app.cell
def _(
    FuncAnimation,
    beam_displacement,
    beam_model,
    beam_positions,
    beam_time,
    car_axle_spacing_control,
    car_speed_control,
    mo,
    np,
    plt,
):
    car_animation_figure, (car_animation_axis, car_response_axis) = plt.subplots(
        2,
        1,
        figsize=(9, 6),
        gridspec_kw={"height_ratios": [2.0, 1.0]},
    )
    car_animation_axis.plot(
        [0.0, beam_model.length],
        [0.0, 0.0],
        color="0.4",
        linestyle="--",
        linewidth=1.0,
        label="undeformed beam",
    )
    (car_beam_line,) = car_animation_axis.plot(
        [],
        [],
        color="tab:blue",
        linewidth=2.5,
        label="exaggerated deflection",
    )
    (car_body_line,) = car_animation_axis.plot(
        [],
        [],
        color="tab:red",
        linewidth=8.0,
        solid_capstyle="round",
    )
    (car_front_wheel,) = car_animation_axis.plot([], [], "ko", markersize=8)
    (car_rear_wheel,) = car_animation_axis.plot([], [], "ko", markersize=8)
    (car_front_arrow,) = car_animation_axis.plot([], [], color="tab:red", linewidth=2.0)
    (car_rear_arrow,) = car_animation_axis.plot([], [], color="tab:red", linewidth=2.0)
    car_time_label = car_animation_axis.text(
        0.02,
        0.92,
        "",
        transform=car_animation_axis.transAxes,
    )
    car_animation_axis.set(
        xlim=(-car_axle_spacing_control.value - 1.0, beam_model.length + 1.0),
        ylim=(-0.75, 1.1),
        xlabel="Position [m]",
        ylabel="Exaggerated shape",
        title="Two-axle car crossing the simply supported beam",
    )
    car_animation_axis.set_yticks([])
    car_animation_axis.grid(axis="x", alpha=0.2)
    car_animation_axis.legend(loc="lower center", ncol=2, fontsize="small")

    car_midspan_index = int(np.argmin(np.abs(beam_positions - beam_model.length / 2.0)))
    car_midspan_history = 1_000.0 * beam_displacement[car_midspan_index]
    car_response_axis.plot(beam_time, car_midspan_history, color="tab:blue")
    (car_response_marker,) = car_response_axis.plot([], [], "o", color="tab:red")
    car_response_axis.set(
        xlim=(beam_time[0], beam_time[-1]),
        xlabel="Time [s]",
        ylabel="Midspan [mm]",
    )
    car_response_axis.grid(alpha=0.25)

    car_display_scale = 0.5 / max(np.max(np.abs(beam_displacement)), 1.0e-15)
    car_frame_indices = np.unique(np.linspace(0, beam_time.size - 1, 60).astype(int))

    def update_car_animation(frame_index):
        frame_time = beam_time[frame_index]
        front_position = car_speed_control.value * frame_time
        rear_position = front_position - car_axle_spacing_control.value
        car_beam_line.set_data(
            beam_positions,
            car_display_scale * beam_displacement[:, frame_index],
        )
        car_body_line.set_data(
            [rear_position - 0.5, front_position + 0.5],
            [0.65, 0.65],
        )
        car_front_wheel.set_data([front_position], [0.35])
        car_rear_wheel.set_data([rear_position], [0.35])
        car_front_arrow.set_data(
            [front_position, front_position]
            if 0.0 <= front_position <= beam_model.length
            else [],
            [0.30, 0.03] if 0.0 <= front_position <= beam_model.length else [],
        )
        car_rear_arrow.set_data(
            [rear_position, rear_position]
            if 0.0 <= rear_position <= beam_model.length
            else [],
            [0.30, 0.03] if 0.0 <= rear_position <= beam_model.length else [],
        )
        car_response_marker.set_data(
            [frame_time],
            [car_midspan_history[frame_index]],
        )
        car_time_label.set_text(f"t = {frame_time:.2f} s")
        return (
            car_beam_line,
            car_body_line,
            car_front_wheel,
            car_rear_wheel,
            car_front_arrow,
            car_rear_arrow,
            car_response_marker,
            car_time_label,
        )

    car_animation = FuncAnimation(
        car_animation_figure,
        update_car_animation,
        frames=car_frame_indices,
        interval=80,
        repeat=True,
    )
    car_animation_figure.tight_layout()
    car_animation_html = mo.Html(car_animation.to_jshtml())
    plt.close(car_animation_figure)
    mo.vstack(
        [
            mo.md(
                "The arrows show the two axle loads. Beam deformation is "
                "magnified for visibility; the lower plot uses millimetres."
            ),
            car_animation_html,
        ]
    )
    return


@app.cell
def _(beam_displacement, beam_positions, beam_time, np, plt):
    beam_snapshot_index = int(np.argmax(np.max(np.abs(beam_displacement), axis=0)))
    beam_figure, beam_axis = plt.subplots(figsize=(9, 3.5))
    beam_axis.plot(
        beam_positions,
        1_000.0 * beam_displacement[:, beam_snapshot_index],
    )
    beam_axis.set(
        title=f"Beam displacement at t={beam_time[beam_snapshot_index]:.3f} s",
        xlabel="Position [m]",
        ylabel="Displacement [mm]",
    )
    beam_axis.grid(alpha=0.25)
    beam_figure.tight_layout()
    beam_figure
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Generate a reproducible study

    A study samples one scalar per entry in variability. Use Normal and
    Uniform, implement an object with sample(rng), or pass any function
    with the signature sampler(rng) -> float.

    The seed controls the shared NumPy generator, and every sampled value is
    retained in dataset.eov.
    """)
    return


@app.cell
def _(Beam, Normal, Sensor, Study, Uniform, moving_force, np):
    def sample_vehicle_speed(rng):
        """Triangular speed distribution implemented as an ordinary function."""
        return rng.triangular(12.0, 15.0, 20.0)

    def build_study_beam(eov):
        return Beam(
            length=20.0,
            young_modulus=eov["young_modulus"],
            density=2_500.0,
            area=1.2,
            second_moment=0.18,
            damping=0.02,
            n_modes=4,
        )

    def build_study_load(eov, model, time_dimension):
        return moving_force(
            time_dimension,
            space_dimension=model.space_dimension,
            mode_shapes=model.mode_shapes,
            length=model.length,
            amplitude=eov["axle_load"],
            speed=eov["speed"],
        )

    study_positions = np.linspace(0.0, 20.0, 21)
    traffic_study = Study(
        model=build_study_beam,
        load=build_study_load,
        sensors=[
            Sensor("acc", location=5.0),
            Sensor("acc", location=10.0),
        ],
        variability={
            "young_modulus": Normal(30.0e9, 1.0e9),
            "axle_load": Uniform(70_000.0, 90_000.0),
            "speed": sample_vehicle_speed,
        },
        duration=0.5,
        sample_rate=200.0,
        outputs=("natural_frequencies", "mode_shapes"),
        mode_shape_positions=study_positions,
        metadata={"experiment": "moving traffic demonstration"},
    )
    traffic_dataset = traffic_study.generate(6, seed=42)

    {  # noqa: B018 - the final expression is displayed by marimo
        "measurements": traffic_dataset.measurements.shape,
        "force": traffic_dataset.force.shape,
        "displacement": traffic_dataset.displacement.shape,
        "mass matrices": traffic_dataset.mass.shape,
        "frequencies": traffic_dataset.natural_frequencies.shape,
        "mode shapes": traffic_dataset.mode_shapes.shape,
    }
    return (traffic_dataset,)


@app.cell
def _(mo, traffic_dataset):
    sampled_table = {
        name: [f"{value:.4g}" for value in values]
        for name, values in traffic_dataset.eov.items()
    }
    mo.vstack(
        [
            mo.md("### Sampled environmental and operational variables"),
            mo.ui.table(sampled_table),
        ]
    )
    return


@app.cell
def _(plt, traffic_dataset):
    study_figure, study_axis = plt.subplots(figsize=(9, 3.5))
    for study_sample, study_history in enumerate(traffic_dataset.measurements[:, 1, :]):
        study_axis.plot(
            traffic_dataset.time_dimension,
            study_history,
            alpha=0.75,
            label=f"sample {study_sample + 1}",
        )
    study_axis.set(
        title="Midspan acceleration across study samples",
        xlabel="Time [s]",
        ylabel="Acceleration [m/s²]",
    )
    study_axis.grid(alpha=0.25)
    study_axis.legend(ncol=3, fontsize="small")
    study_figure.tight_layout()
    study_figure
    return


@app.cell
def _(Dataset, Path, TemporaryDirectory, mo, np, traffic_dataset):
    with TemporaryDirectory() as temporary_directory:
        dataset_path = Path(temporary_directory) / "traffic-study.npz"
        traffic_dataset.save(dataset_path)
        restored_dataset = Dataset.load(dataset_path)
        saved_size_kib = dataset_path.stat().st_size / 1024.0

    round_trip_ok = (
        np.array_equal(restored_dataset.measurements, traffic_dataset.measurements)
        and np.array_equal(restored_dataset.force, traffic_dataset.force)
        and restored_dataset.metadata == traffic_dataset.metadata
    )
    mo.md(
        f"""
        ## 5. Save and reload the complete dataset

        ~~~python
        dataset.save("traffic-study.npz")
        restored = Dataset.load("traffic-study.npz")
        ~~~

        This example's compressed file is **{saved_size_kib:.1f} KiB** and its
        numeric histories and metadata round-trip correctly: **{round_trip_ok}**.

        The NPZ is versioned and pickle-free. It contains data and descriptive
        metadata, not executable model, load, or sampler functions; keep this
        notebook or equivalent study code under version control.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. Reproduce published benchmarks

    These checks translate two published examples directly into DynaResp:

    - [MIT OpenCourseWare's two-mass/two-spring system](https://ocw.mit.edu/courses/2-003sc-engineering-dynamics-fall-2011/resources/9cpa6wg6mro/)
      uses two 1 kg masses and two 10 N/m springs. Its first-mode initial
      displacement is proportional to `(0.618, 1)` and its reported period is
      about 3.2 s.
    - [Dixit's Georgia Tech thesis](https://repository.gatech.edu/entities/publication/7b233795-3014-42f6-9563-eaed6a2671de)
      reports the first seven analytical Euler-Bernoulli frequencies for an
      undamaged, simply supported rectangular beam in Table 3.
    """)
    return


@app.cell
def _(MassesInSeries, mo, np):
    benchmark_mdof = MassesInSeries(
        mass=[1.0, 1.0],
        stiffness=[10.0, 10.0],
        damping=[0.0, 0.0],
    )
    benchmark_mdof_expected_omega = np.sqrt(
        10.0
        * np.array(
            [
                (3.0 - np.sqrt(5.0)) / 2.0,
                (3.0 + np.sqrt(5.0)) / 2.0,
            ]
        )
    )
    benchmark_mdof_first_mode = np.array([(np.sqrt(5.0) - 1.0) / 2.0, 1.0])
    benchmark_mdof_time = np.linspace(
        0.0,
        4.0 * np.pi / benchmark_mdof_expected_omega[0],
        1001,
    )
    benchmark_mdof_response = benchmark_mdof.excite(
        np.zeros((2, benchmark_mdof_time.size)),
        benchmark_mdof_time,
        initial_displacement=benchmark_mdof_first_mode,
    )
    benchmark_mdof_reference = benchmark_mdof_first_mode[:, np.newaxis] * np.cos(
        benchmark_mdof_expected_omega[0] * benchmark_mdof_time
    )
    benchmark_mdof_error = np.max(
        np.abs(benchmark_mdof_response.displacement - benchmark_mdof_reference)
    )

    mo.md(
        f"""
        ### MIT two-DOF result

        DynaResp gives angular frequencies
        **{benchmark_mdof.natural_angular_frequencies[0]:.9f}** and
        **{benchmark_mdof.natural_angular_frequencies[1]:.9f} rad/s**. The
        first period is **{1.0 / benchmark_mdof.natural_frequencies[0]:.4f} s**,
        consistent with MIT's rounded 3.2 s, and the simulated free-vibration
        displacement differs from the closed-form modal solution by at most
        **{benchmark_mdof_error:.2e}**.
        """
    )
    return


@app.cell
def _(Beam, mo, np):
    benchmark_beam_width = 0.1
    benchmark_beam_height = 0.2
    benchmark_beam = Beam(
        length=3.0,
        young_modulus=62.1e9,
        density=2700.0,
        area=benchmark_beam_width * benchmark_beam_height,
        second_moment=benchmark_beam_width * benchmark_beam_height**3 / 12.0,
        n_modes=7,
    )
    benchmark_beam_published = np.array(
        [48.33, 193.30, 434.93, 773.22, 1208.4, 1739.7, 2368.0]
    )
    benchmark_beam_error_percent = (
        100.0
        * (benchmark_beam.natural_frequencies - benchmark_beam_published)
        / benchmark_beam_published
    )

    mo.vstack(
        [
            mo.md(
                "### Georgia Tech beam result\n\n"
                "The maximum difference from the rounded published table is "
                f"**{np.max(np.abs(benchmark_beam_error_percent)):.3f}%**."
            ),
            mo.ui.table(
                {
                    "mode": list(range(1, 8)),
                    "published [Hz]": benchmark_beam_published.round(2).tolist(),
                    "DynaResp [Hz]": benchmark_beam.natural_frequencies.round(
                        5
                    ).tolist(),
                    "difference [%]": benchmark_beam_error_percent.round(5).tolist(),
                }
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    The beam comparison is deliberately limited to the thesis's **undamaged
    analytical Euler-Bernoulli** column. DynaResp's current uniform analytical
    beam does not implement local damage, Timoshenko shear deformation, or the
    thesis's two-dimensional finite-element model, so those columns would not
    be like-for-like comparisons.

    ## Practical notes

    - Full force, displacement, velocity, acceleration, and model matrices
      are recorded by default.
    - For a large sensor-only campaign, pass
      record_full_response=False to Study.
    - Use interpolate_force=True for smooth sampled forces. The default
      zero-order hold preserves discontinuous step and pulse timing.
    - Dense studies require the number of DOFs and recorded positions to
      remain consistent across samples.
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
