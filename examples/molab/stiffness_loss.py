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
app = marimo.App(
    width="medium",
    app_title="DynaResp — stiffness loss under EOV",
)


@app.cell
def _():
    import hashlib
    import shutil
    from pathlib import Path
    from time import perf_counter

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Subset

    import dynaresp as dr

    return (
        DataLoader,
        Path,
        Subset,
        dr,
        hashlib,
        mo,
        nn,
        np,
        perf_counter,
        plt,
        shutil,
        torch,
    )


@app.cell
def _(mo):
    mo.md("""
    **Estimate stiffness loss while temperature and excitation vary**

    This experiment uses DynaResp 0.6.0 to generate acceleration measurements
    from an MDOF structure or a simply supported beam. A small PyTorch model
    learns to estimate a local stiffness reduction from acceleration and
    measured temperature.

    Each Optuna trial samples the environmental and operating conditions.
    The code below defines how they change the structure and the force matrix.
    Results are written to Zarr, reused from the cache, and read in batches.

    In Molab, select **Server** to execute the notebook. The initial example
    uses 128 simulations and CPU compute. The temperature coefficients,
    parameter ranges, and noise level are illustrative assumptions.
    """)


@app.cell
def _(mo):
    controls = mo.ui.dictionary(
        {
            "system": mo.ui.dropdown(["MDOF", "Beam"], value="MDOF", label="Structure"),
            "samples": mo.ui.dropdown(
                {"128": 128, "256": 256, "512": 512}, value="128", label="Time series"
            ),
            "seed": mo.ui.number(start=0, stop=1000000, value=42, label="Seed"),
        }
    ).form(submit_button_label="Generate or reuse dataset")
    mo.output.append(controls)
    return (controls,)


@app.cell
def _(controls, np):
    configuration = controls.value or {"system": "MDOF", "samples": 128, "seed": 42}
    system_kind = configuration["system"]
    sample_count = int(configuration["samples"])
    root_seed = int(configuration["seed"])

    # Caller-defined time and space axes.
    time = np.arange(512, dtype=float) / 128.0
    if system_kind == "MDOF":
        positions = np.array([0.0, 1.0, 2.0])
        sensor_positions = positions
        force_row = 2
    else:
        positions = np.linspace(0.0, 5.0, 21)
        sensor_positions = np.array([1.25, 2.5, 3.75])
        force_row = 15  # 3.75 m along the beam
    return (
        force_row,
        positions,
        root_seed,
        sample_count,
        sensor_positions,
        system_kind,
        time,
    )


@app.cell
def _(mo, positions, sensor_positions, system_kind, time):
    _space_unit = "DOF index" if system_kind == "MDOF" else "metres"
    mo.md(
        f"""
        **Explicit axes and observations**

        {time.size} timestamps from {time[0]:.3f} to {time[-1]:.3f} seconds,
        sampled at 128 Hz. The space axis contains {positions.size} positions
        in {_space_unit}. Accelerometers observe {sensor_positions.tolist()}.

        Every force matrix has shape **({positions.size}, {time.size})**.
        Each row corresponds to a position and each column to a timestamp.
        """
    )


@app.cell
def _(dr, force_row, np, positions, root_seed, system_kind, time):
    build_counter = [0]

    def make_case(trial):
        temperature = trial.suggest_float("temperature_C", 0.0, 40.0)
        stiffness_loss = trial.suggest_float("stiffness_loss", 0.0, 0.4)
        amplitude = trial.suggest_float("force_amplitude_N", 10.0, 30.0)
        frequency = trial.suggest_float("force_frequency_Hz", 2.0, 20.0)
        damping = trial.suggest_float("damping_ratio", 0.008, 0.025)
        delta_temperature = temperature - 20.0

        if system_kind == "MDOF":
            stiffness = np.array([1.0e6, 8.0e5, 6.0e5])
            stiffness *= 1.0 - 0.002 * delta_temperature
            stiffness[1] *= 1.0 - stiffness_loss
            system = dr.ShearBuilding(
                masses=[1000.0, 900.0, 800.0],
                stiffnesses=stiffness,
                damping_ratio=damping,
            )
        else:
            system = dr.Beam(
                length=5.0,
                material="steel",
                section=("rectangular", 0.08, 0.015),
                young_modulus=210.0e9 * (1.0 - 0.0004 * delta_temperature),
                damping_ratio=damping,
                n_elements=10,
                n_modes=4,
                stiffness_reductions={5: stiffness_loss},
            )

        # A separate reproducible random stream defines each force history.
        rng = np.random.default_rng(
            np.random.SeedSequence([root_seed, trial.number, 28])
        )
        force = np.zeros((positions.size, time.size))
        force[force_row] = amplitude * (
            np.sin(2.0 * np.pi * frequency * time)
            + 0.5 * rng.standard_normal(time.size)
        )
        build_counter[0] += 1
        return system, force

    return build_counter, make_case


@app.cell
def _(mo, system_kind):
    _damage_location = (
        "the second inter-storey spring"
        if system_kind == "MDOF"
        else "beam element 5, between 2.5 and 3.0 metres"
    )
    mo.md(
        f"""
        The target is a **0–40% stiffness reduction in {_damage_location}**.
        Temperature changes stiffness across the structure. Force amplitude,
        forcing frequency, and damping also vary between simulations.

        The force varies throughout each record. Structural parameters remain
        constant during that record. Every accelerometer includes 35 dB
        signal-to-noise measurement noise.
        """
    )


@app.cell
def _(
    Path,
    dr,
    hashlib,
    make_case,
    np,
    perf_counter,
    positions,
    root_seed,
    sample_count,
    sensor_positions,
    system_kind,
    time,
):
    # Increment this key after editing make_case or its external inputs.
    experiment_key = "stiffness-loss-v1"
    _axis_hash = hashlib.sha256(time.tobytes() + positions.tobytes()).hexdigest()[:10]
    store_path = Path(".notebook-output/dynaresp-molab") / (
        f"{system_kind.lower()}-{sample_count}-{root_seed}-{_axis_hash}-{experiment_key}.zarr"
    )
    generation_options = {
        "make_case": make_case,
        "n_samples": sample_count,
        "time": time,
        "positions": positions,
        "sensors": [
            dr.sensors.Accelerometer(
                position=float(p), noise=dr.sensors.GaussianNoise(snr_db=35)
            )
            for p in sensor_positions
        ],
        "record": [
            dr.Record.signal,
            dr.Record.clean_signal,
            dr.Record.case_parameter,
            dr.Record.load.values,
            dr.Record.modal_parameter.frequencies_hz,
            dr.Record.time,
            dr.Record.positions,
        ],
        "storage_dtype": np.float32,
        "output": store_path,
        "cache_key": experiment_key,
        "seed": root_seed,
    }
    _started = perf_counter()
    generated = dr.generate_dataset(**generation_options)
    generation_seconds = perf_counter() - _started
    return generated, generation_options, generation_seconds, store_path


@app.cell
def _(
    build_counter,
    dr,
    generated,
    generation_options,
    generation_seconds,
    mo,
    perf_counter,
):
    _before = build_counter[0]
    _started = perf_counter()
    cached_dataset = dr.generate_dataset(**generation_options)
    cache_seconds = perf_counter() - _started
    extra_simulations = build_counter[0] - _before
    assert extra_simulations == 0
    assert len(cached_dataset) == len(generated)
    mo.md(
        f"""
        **Cache verified**

        First call in this run took **{generation_seconds:.2f} seconds**.
        Repeating the same call took **{cache_seconds:.3f} seconds** and built
        **{extra_simulations} additional simulations**.

        The dataset contains **{len(cached_dataset)} records** in Zarr.
        Edit the experiment key when you change the physics or force law.
        """
    )
    return (cached_dataset,)


@app.cell
def _(cached_dataset, mo):
    selected_record = mo.ui.slider(
        0,
        len(cached_dataset) - 1,
        value=0,
        step=1,
        label="Inspect a stored time series",
        show_value=True,
        debounce=True,
    )
    mo.output.append(selected_record)
    return (selected_record,)


@app.cell
def _(
    cached_dataset,
    force_row,
    mo,
    plt,
    selected_record,
    sensor_positions,
    time,
):
    record = cached_dataset[int(selected_record.value)]
    _figure, _axes = plt.subplots(
        2, 1, figsize=(9, 5), sharex=True, constrained_layout=True
    )
    _axes[0].plot(
        time, record.load["values"][force_row], color="#5b69a5", linewidth=0.8
    )
    _axes[0].set_ylabel("Force [N]")
    for _i, _position in enumerate(sensor_positions):
        _axes[1].plot(
            time, record.signal[_i], linewidth=0.8, label=f"Sensor {_position:g}"
        )
    _axes[1].set(xlabel="Time [s]", ylabel="Acceleration [m/s²]")
    _axes[1].legend(ncol=3, fontsize=9)
    mo.vstack(
        [
            mo.md(
                f"Record **{int(selected_record.value)}** · "
                f"temperature **{record.target['temperature_C']:.1f} °C** · "
                f"stiffness loss **{100 * record.target['stiffness_loss']:.1f}%**"
            ),
            _figure,
        ]
    )


@app.cell
def _(mo):
    mo.md("""
    **Read batches from disk**

    The training code opens the Zarr path independently of generation.
    It reads acceleration, temperature, and stiffness-loss labels in batches
    of 32. Randomly selected records are held out for evaluation.

    Each batch is transformed to a normalized acceleration spectrum.
    Temperature is an additional observed input. The model learns from the
    training split for 20 epochs and is compared with a constant prediction
    equal to the mean training stiffness loss.
    """)


@app.cell
def _(DataLoader, Subset, dr, np, root_seed, store_path, torch):
    disk_dataset = dr.StructuralDataset.open(store_path)
    torch_dataset = disk_dataset.to_torch(
        targets="stiffness_loss", extras=["temperature_C"]
    )
    _indices = (
        np.random.default_rng(root_seed + 1).permutation(len(disk_dataset)).tolist()
    )
    _cut = int(0.8 * len(_indices))
    train_loader = DataLoader(
        Subset(torch_dataset, _indices[:_cut]),
        batch_size=32,
        shuffle=True,
        generator=torch.Generator().manual_seed(root_seed),
        num_workers=0,
    )
    test_loader = DataLoader(
        Subset(torch_dataset, _indices[_cut:]),
        batch_size=32,
        shuffle=False,
        num_workers=0,
    )
    return test_loader, train_loader


@app.cell
def _(mo, train_loader):
    _batch = next(iter(train_loader))
    mo.md(
        f"""
        This batch has acceleration shape **{tuple(_batch["signal"].shape)}**
        and target shape **{tuple(_batch["target"].shape)}**.

        The three acceleration dimensions are batch, sensor, and timestamp.
        Training RAM contains the active batch, decoded Zarr chunks, and model
        tensors. Sensor histories for the remaining records stay in the store.
        """
    )


@app.cell
def _(nn, root_seed, sensor_positions, test_loader, time, torch, train_loader):
    torch.manual_seed(root_seed)
    torch.set_num_threads(2)

    def features(batch):
        signal = batch["signal"]
        spectrum = torch.fft.rfft(signal, dim=-1).abs()
        spectrum = spectrum / spectrum.mean(dim=-1, keepdim=True).clamp_min(1e-8)
        temperature = (batch["temperature_C"].reshape(-1, 1) - 20.0) / 20.0
        return torch.cat([torch.log1p(spectrum).flatten(1), temperature], dim=1)

    predictor = nn.Sequential(
        nn.Linear(len(sensor_positions) * (len(time) // 2 + 1) + 1, 64),
        nn.ReLU(),
        nn.Linear(64, 1),
        nn.Sigmoid(),
    )
    _optimizer = torch.optim.Adam(predictor.parameters(), lr=0.002)
    training_losses = []
    _target_sum = 0.0
    _training_count = 0
    for _epoch in range(20):
        _loss_sum, _count = 0.0, 0
        predictor.train()
        for _batch in train_loader:
            _prediction = 0.4 * predictor(features(_batch)).squeeze(1)
            _loss = nn.functional.mse_loss(_prediction, _batch["target"])
            _optimizer.zero_grad()
            _loss.backward()
            _optimizer.step()
            _loss_sum += float(_loss.detach()) * len(_prediction)
            _count += len(_prediction)
            if _epoch == 0:
                _target_sum += float(_batch["target"].sum())
                _training_count += len(_prediction)
        training_losses.append(_loss_sum / _count)

    predictor.eval()
    test_truth_batches, test_prediction_batches = [], []
    with torch.no_grad():
        for _batch in test_loader:
            test_prediction_batches.append(
                (0.4 * predictor(features(_batch)).squeeze(1)).numpy()
            )
            test_truth_batches.append(_batch["target"].numpy())
    mean_training_target = _target_sum / _training_count
    return (
        mean_training_target,
        test_prediction_batches,
        test_truth_batches,
        training_losses,
    )


@app.cell
def _(
    mean_training_target,
    mo,
    np,
    plt,
    test_prediction_batches,
    test_truth_batches,
    training_losses,
):
    truth = np.concatenate(test_truth_batches)
    predictions = np.concatenate(test_prediction_batches)
    mae = float(np.mean(np.abs(predictions - truth)))
    baseline_mae = float(np.mean(np.abs(mean_training_target - truth)))
    _fig, _axes = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    _axes[0].plot(
        np.arange(1, len(training_losses) + 1), training_losses, color="#5b69a5"
    )
    _axes[0].set(xlabel="Epoch", ylabel="Training mean squared error")
    _axes[1].scatter(100 * truth, 100 * predictions, s=22, alpha=0.75, color="#287b70")
    _axes[1].plot([0, 40], [0, 40], "--", color="#777777", linewidth=1)
    _axes[1].set(
        xlabel="True stiffness loss [%]",
        ylabel="Predicted stiffness loss [%]",
        xlim=(0, 40),
        ylim=(0, 40),
    )
    mo.vstack(
        [
            mo.md(
                f"**Held-out mean absolute error** · model **{100 * mae:.2f} percentage points** · "
                f"constant baseline **{100 * baseline_mae:.2f} percentage points**\n\n"
                f"Evaluated on {len(truth)} unseen simulated records. "
                "These results describe this synthetic experiment and its selected parameter ranges."
            ),
            _fig,
        ]
    )


@app.cell
def _(mo, shutil, store_path):
    def download_store():
        _archive = shutil.make_archive(
            str(store_path), "zip", root_dir=store_path.parent, base_dir=store_path.name
        )
        from pathlib import Path

        return Path(_archive).read_bytes()

    mo.vstack(
        [
            mo.md(
                "**Keep the generated data**\n\n"
                "DynaResp reuses the Zarr cache while these files exist. "
                "Molab server storage can be temporary. Download the store to retain it "
                "across server sessions, unzip it later, and open the resulting directory "
                "with `dr.StructuralDataset.open(path)`.\n\n"
                "[Molab storage documentation](https://docs.marimo.io/guides/molab/#storage)"
            ),
            mo.download(
                download_store,
                filename=store_path.name + ".zip",
                label="Download Zarr dataset",
            ),
        ]
    )


if __name__ == "__main__":
    app.run()
