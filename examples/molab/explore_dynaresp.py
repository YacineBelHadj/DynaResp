# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#     "dynaresp[optuna]==0.6.0",
#     "marimo==0.26.1",
#     "matplotlib>=3.9",
#     "numpy>=1.26,<3",
#     "torch==2.15.0+cpu",
# ]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Explore DynaResp and Zarr loading")


@app.cell
def _():
    from pathlib import Path
    from time import perf_counter

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from torch.utils.data import DataLoader

    import dynaresp as dr

    return DataLoader, Path, dr, mo, np, perf_counter, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Explore DynaResp**

    Build an MDOF system or beam, supply a force matrix, and inspect its
    acceleration signals, natural frequencies, and mode shapes. Generate a small
    dataset, reuse the Zarr cache, and measure how PyTorch loads batches from disk.

    Start with 64 records. Change the dataset size or batch size to explore
    loading time and tensor size. In Molab, select **Server** to run the cells.
    """)


@app.cell(hide_code=True)
def _(mo):
    settings = mo.ui.dictionary(
        {
            "system": mo.ui.dropdown(["MDOF", "Beam"], value="MDOF", label="Structure"),
            "samples": mo.ui.number(
                start=1, stop=100000, value=64, step=1, label="Time series"
            ),
        }
    ).form(submit_button_label="Generate or reuse")
    mo.output.append(settings)
    return (settings,)


@app.cell
def _(np, settings):
    configuration = settings.value or {"system": "MDOF", "samples": 64}
    system_kind = configuration["system"]
    n_samples = int(configuration["samples"])

    # Define the axes yourself.
    time = np.arange(256, dtype=float) / 128.0
    positions = np.array([0.0, 1.0, 2.0])
    sensor_positions = positions.copy()
    if system_kind == "Beam":
        positions = np.linspace(0.0, 5.0, 41)  # metres; resolve all four modes
        sensor_positions = np.array([1.25, 2.5, 3.75])
    force_index = int(np.argmin(np.abs(positions - sensor_positions[-1])))
    return force_index, n_samples, positions, sensor_positions, system_kind, time


@app.cell
def _(dr, force_index, np, positions, system_kind, time):
    case_calls = []

    def make_case(trial):
        temperature = trial.suggest_float("temperature_C", 0.0, 40.0)
        amplitude = trial.suggest_float("force_amplitude_N", 10.0, 30.0)
        frequency = trial.suggest_float("force_frequency_Hz", 2.0, 20.0)
        stiffness_scale = 1.0 - 0.002 * (temperature - 20.0)
        if system_kind == "MDOF":
            model = dr.ShearBuilding(
                masses=[1000.0, 900.0, 800.0],
                stiffnesses=np.array([1e6, 8e5, 6e5]) * stiffness_scale,
                damping_ratio=0.02,
            )
        else:
            model = dr.Beam(
                length=5.0,
                material="steel",
                section=("rectangular", 0.08, 0.015),
                young_modulus=210e9 * stiffness_scale,
                n_elements=10,
                n_modes=4,
                damping_ratio=0.02,
            )
        force = np.zeros((len(positions), len(time)))
        force[force_index] = amplitude * np.sin(2 * np.pi * frequency * time)
        case_calls.append(trial.number)
        return model, force

    return case_calls, make_case


@app.cell(hide_code=True)
def _(force_index, mo, positions, sensor_positions, system_kind, time):
    _units = "DOF indices" if system_kind == "MDOF" else "metres"
    mo.md(
        f"Time has **{len(time)} timestamps**. The spatial axis has "
        f"**{len(positions)} positions**, from **{positions[0]:g}** to "
        f"**{positions[-1]:g} {_units}**. Sensors are at "
        f"**{sensor_positions.tolist()}** and the force acts at "
        f"**{positions[force_index]:g}**. The force matrix has shape "
        f"**({len(positions)}, {len(time)})**, with positions in rows and time in columns. "
        "The temperature law and parameter ranges above are editable example assumptions."
    )


@app.cell
def _(
    Path,
    dr,
    make_case,
    n_samples,
    np,
    perf_counter,
    positions,
    sensor_positions,
    system_kind,
    time,
):
    # Use a new key and path when changing the model, axes, force law, or records.
    example_version = "explore-v2-modal"
    output = (
        Path(".notebook-output/dynaresp")
        / f"{system_kind}-{n_samples}-{example_version}.zarr"
    )
    options = {
        "make_case": make_case,
        "n_samples": n_samples,
        "time": time,
        "positions": positions,
        "sensors": [
            dr.sensors.Accelerometer(position=float(p)) for p in sensor_positions
        ],
        "record": [
            dr.Record.signal,
            dr.Record.case_parameter,
            dr.Record.load.values,
            dr.Record.modal_parameter.mode_shapes,
            dr.Record.modal_parameter.frequencies_hz,
            dr.Record.time,
            dr.Record.positions,
        ],
        "output": output,
        "cache_key": example_version,
        "seed": 42,
        "storage_dtype": np.float32,
    }
    _started = perf_counter()
    dataset = dr.generate_dataset(**options)
    generation_seconds = perf_counter() - _started
    return dataset, generation_seconds, options, output


@app.cell
def _(case_calls, dr, generation_seconds, mo, options, perf_counter):
    _before = len(case_calls)
    _started = perf_counter()
    reused = dr.generate_dataset(**options)
    cache_seconds = perf_counter() - _started
    extra_cases = len(case_calls) - _before
    assert extra_cases == 0
    mo.md(
        f"First call took **{generation_seconds:.3f} s**. "
        f"Repeating it took **{cache_seconds:.3f} s** and built **{extra_cases} extra cases**. "
        f"The Zarr store contains **{len(reused)} time series**."
    )


@app.cell(hide_code=True)
def _(dataset, mo):
    sample_index = mo.ui.slider(
        0,
        len(dataset) - 1,
        value=0,
        step=1,
        show_value=True,
        debounce=True,
        label="Record to inspect",
    )
    mo.output.append(sample_index)
    return (sample_index,)


@app.cell
def _(dataset, mo, sample_index):
    sample = dataset[int(sample_index.value)]
    mo.vstack(
        [
            mo.md(
                f"Signal shape **{sample.signal.shape}**, force shape "
                f"**{sample.load['values'].shape}**, dtype **{sample.signal.dtype}**."
            ),
            mo.json({key: float(value) for key, value in sample.target.items()}),
        ]
    )
    return (sample,)


@app.cell(hide_code=True)
def _(force_index, mo, plt, sample, sensor_positions):
    _fig, _axes = plt.subplots(
        2, 1, figsize=(8, 4), sharex=True, constrained_layout=True
    )
    _axes[0].plot(sample.time, sample.load["values"][force_index], color="#5b69a5")
    _axes[0].set_ylabel("Force [N]")
    for _i, _p in enumerate(sensor_positions):
        _axes[1].plot(sample.time, sample.signal[_i], label=f"Position {_p:g}")
    _axes[1].set(xlabel="Time [s]", ylabel="Acceleration [m/s²]")
    _axes[1].legend(fontsize=8, ncol=3)
    mo.output.append(_fig)


@app.cell
def _(mo, sample):
    mode_shapes = sample.modal["mode_shapes"]
    frequencies_hz = sample.modal["frequencies_hz"]
    mo.vstack(
        [
            mo.md(
                f"**Modal results for this record** — mode shapes have shape "
                f"**{mode_shapes.shape}**: `(mode, position)`. "
                "These are the stored values evaluated at your spatial axis. "
                "Their amplitudes describe relative motion, not response displacement."
            ),
            mo.ui.table(
                [
                    {"Mode": i + 1, "Natural frequency [Hz]": round(float(f), 4)}
                    for i, f in enumerate(frequencies_hz)
                ],
                selection=None,
                pagination=False,
            ),
        ]
    )
    return frequencies_hz, mode_shapes


@app.cell(hide_code=True)
def _(frequencies_hz, mo, mode_shapes, plt, positions, system_kind):
    _rows = (len(frequencies_hz) + 1) // 2
    _fig, _axes = plt.subplots(
        _rows, 2, figsize=(8, 2.4 * _rows), squeeze=False, constrained_layout=True
    )
    for _i, _ax in enumerate(_axes.flat):
        if _i >= len(frequencies_hz):
            _ax.set_visible(False)
            continue
        _ax.plot(
            positions,
            mode_shapes[_i],
            marker="o" if system_kind == "MDOF" else None,
        )
        _ax.axhline(0, color="gray", linewidth=0.6)
        _ax.set(
            title=f"Mode {_i + 1} — {frequencies_hz[_i]:.3f} Hz",
            xlabel="DOF index" if system_kind == "MDOF" else "Position [m]",
            ylabel="Mode-shape amplitude",
        )
        if system_kind == "MDOF":
            _ax.set_xticks(positions)
    mo.output.append(_fig)


@app.cell
def _(dr, output):
    # A separate script can open the same path directly.
    stored = dr.StructuralDataset.open(output)
    tensor_dataset = stored.to_torch(targets="temperature_C")
    return stored, tensor_dataset


@app.cell(hide_code=True)
def _(mo):
    batch_size = mo.ui.dropdown(
        {"1": 1, "16": 16, "32": 32, "64": 64, "128": 128},
        value="32",
        label="Batch size",
    )
    mo.output.append(batch_size)
    return (batch_size,)


@app.cell
def _(DataLoader, batch_size, perf_counter, tensor_dataset):
    loader = DataLoader(tensor_dataset, batch_size=int(batch_size.value), shuffle=False)
    _started = perf_counter()
    signals, temperatures = next(iter(loader))
    first_batch_seconds = perf_counter() - _started
    batch_bytes = (
        signals.numel() * signals.element_size()
        + temperatures.numel() * temperatures.element_size()
    )

    # Read each batch, keeping only running counts.
    _started = perf_counter()
    records_read, batches_read, last_batch_size = 0, 0, 0
    for _signals, _temperatures in loader:
        last_batch_size = len(_signals)
        records_read += last_batch_size
        batches_read += 1
    scan_seconds = perf_counter() - _started
    assert records_read == len(tensor_dataset)
    return (
        batch_bytes,
        batches_read,
        first_batch_seconds,
        last_batch_size,
        records_read,
        scan_seconds,
        signals,
        temperatures,
    )


@app.cell(hide_code=True)
def _(
    batch_bytes,
    batches_read,
    first_batch_seconds,
    last_batch_size,
    mo,
    output,
    records_read,
    scan_seconds,
    signals,
    stored,
    temperatures,
):
    _disk_bytes = sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
    mo.md(
        f"""
        **Loading results**

        | Measurement | Result |
        |---|---|
        | Stored signal shape | {tuple(stored.signal.shape)} |
        | Storage array type | {type(stored.signal).__module__}.{type(stored.signal).__name__} |
        | Signal batch shape | {tuple(signals.shape)} |
        | Temperature batch shape | {tuple(temperatures.shape)} |
        | These two batch tensors | {batch_bytes / 1024:.1f} KiB |
        | Entire signal array, uncompressed | {stored.signal.nbytes / 1024:.1f} KiB |
        | Complete Zarr store on disk | {_disk_bytes / 1024:.1f} KiB |
        | First batch read | {first_batch_seconds:.4f} s |
        | Full scan | {records_read} records in {batches_read} batches |
        | Final batch size | {last_batch_size} |
        | Full scan time | {scan_seconds:.3f} s |

        PyTorch reads the requested signals and temperatures from Zarr.
        The loop counts batches without collecting them. Tensor sizes measure
        payload bytes. Process RAM also includes Python, PyTorch, and decoded
        Zarr chunks. Timings reflect this run and the filesystem cache.

        The store is at `{output}`. Reuse it with
        `dr.StructuralDataset.open(path)`. Keep a copy of the Zarr directory
        for later sessions because Molab server files can be temporary.
        """
    )


if __name__ == "__main__":
    app.run()
