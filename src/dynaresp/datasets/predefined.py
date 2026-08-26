"""Versioned, MNIST-like synthetic benchmarks."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from dynaresp.loads import WhiteNoise
from dynaresp.sensors import Accelerometer, GaussianNoise
from dynaresp.systems import Beam
from dynaresp.types import CaseValue

from .core import StructuralDataset
from .generation import Record, generate_dataset

_COMPLETE_RECORD = (
    Record.signal,
    Record.clean_signal,
    Record.response.displacement,
    Record.response.velocity,
    Record.response.acceleration,
    Record.system_parameter.mass_matrix,
    Record.system_parameter.damping_matrix,
    Record.system_parameter.stiffness_matrix,
    Record.modal_parameter.frequencies_hz,
    Record.modal_parameter.mode_shapes,
    Record.load.force,
    Record.load.values,
    Record.metadata.seed,
    Record.case_parameter,
    Record.time,
    Record.positions,
    Record.metadata.generation,
)


def BeamDamage(
    *,
    root: str | Path,
    split: str = "train",
    version: str = "1.0",
    generate: bool = False,
    n_samples: int | None = None,
    workers: int = 1,
    progress: bool = False,
) -> StructuralDataset:
    """Open or reproducibly generate the finite-element beam-damage benchmark.

    Version ``1.0`` varies damaged element, stiffness reduction, and Young's
    modulus under a fixed white-noise load configuration. Train and test splits
    use distinct fixed root seeds. An existing split is opened lazily;
    otherwise, ``generate=True`` is required before the transactional Zarr
    writer creates it. ``n_samples`` overrides the standard 10,000/2,000 split
    sizes.
    Set ``progress=True`` to display completed samples while generating.
    """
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

    sample_count = (
        (10_000 if split == "train" else 2_000) if n_samples is None else n_samples
    )
    seed = 104_729 if split == "train" else 104_759

    def build_case(rng: np.random.Generator) -> dict[str, int | float]:
        return {
            "damaged_element": int(rng.integers(2, 18)),
            "stiffness_reduction": float(rng.uniform(0.0, 0.30)),
            "young_modulus": float(rng.uniform(190.0e9, 220.0e9)),
        }

    def build_beam(case: Mapping[str, CaseValue]) -> Beam:
        damaged_element = int(case["damaged_element"])
        reduction = float(case["stiffness_reduction"])
        return Beam(
            length=5.0,
            material="steel",
            section=("rectangular", 0.10, 0.02),
            young_modulus=float(case["young_modulus"]),
            damping_ratio=0.01,
            n_elements=20,
            n_modes=6,
            stiffness_reductions={damaged_element: reduction},
        )

    def build_load(_case: Mapping[str, CaseValue]) -> WhiteNoise:
        return WhiteNoise(position=4.5, rms=100.0)

    return generate_dataset(
        n_samples=sample_count,
        case_builder=build_case,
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
        record=_COMPLETE_RECORD,
        output=output,
        seed=seed,
        workers=workers,
        progress=progress,
    )
