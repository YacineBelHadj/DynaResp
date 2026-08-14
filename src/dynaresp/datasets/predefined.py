"""Versioned, MNIST-like synthetic benchmarks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dynaresp.loads import WhiteNoise
from dynaresp.sensors import Accelerometer, GaussianNoise
from dynaresp.systems import Beam

from .core import StructuralDataset
from .generation import Trial, generate_dataset


def BeamDamage(
    *,
    root: str | Path,
    split: str = "train",
    version: str = "1.0",
    generate: bool = False,
    n_samples: int | None = None,
    workers: int = 1,
) -> StructuralDataset:
    """Open or generate the versioned finite-element beam benchmark."""
    if version != "1.0":
        raise ValueError("BeamDamage currently provides version '1.0'")
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")
    output = Path(root) / f"beam-damage-{version}-{split}.zarr"
    if output.exists():
        return StructuralDataset.open(output)
    if not generate:
        raise FileNotFoundError(
            f"{output} does not exist; pass generate=True to create it"
        )

    sample_count = n_samples or (10_000 if split == "train" else 2_000)
    seed = 104_729 if split == "train" else 104_759

    def build_beam(trial: Trial) -> Beam:
        damaged_element = trial.suggest_int("damaged_element", 2, 17)
        reduction = trial.suggest_float("stiffness_reduction", 0.0, 0.30)
        return Beam(
            length=5.0,
            material="steel",
            section=("rectangular", 0.10, 0.02),
            young_modulus=trial.suggest_float("young_modulus", 190.0e9, 220.0e9),
            damping_ratio=0.01,
            n_elements=20,
            n_modes=6,
            stiffness_reductions={damaged_element: reduction},
        )

    def build_load(_trial: Trial) -> WhiteNoise:
        return WhiteNoise(position=4.5, rms=100.0)

    return generate_dataset(
        n_samples=sample_count,
        system_builder=build_beam,
        load_builder=build_load,
        sensors=[
            Accelerometer(
                position=position,
                noise=GaussianNoise(snr_db=30.0),
            )
            for position in (1.0, 2.0, 3.0, 4.0)
        ],
        time=np.arange(1000, dtype=np.float64) / 200.0,
        positions=np.linspace(0.0, 5.0, 101),
        output=output,
        seed=seed,
        workers=workers,
    )
