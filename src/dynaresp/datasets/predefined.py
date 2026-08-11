"""Versioned, MNIST-like synthetic benchmark recipes."""

from __future__ import annotations

from pathlib import Path

from dynaresp.distributions import Uniform
from dynaresp.loads import WhiteNoise
from dynaresp.sensors import Accelerometer, GaussianNoise
from dynaresp.systems import CantileverBeam

from .core import StructuralDataset
from .recipe import DatasetRecipe


def BeamDamage(
    *,
    root: str | Path,
    split: str = "train",
    version: str = "1.0",
    generate: bool = False,
    n_samples: int | None = None,
    workers: int = 1,
) -> StructuralDataset:
    """Open or generate the versioned cantilever damage benchmark."""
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
    beam = CantileverBeam(
        length=5.0,
        material="steel",
        section=("rectangular", 0.10, 0.02),
        damping_ratio=0.01,
        n_elements=20,
        n_modes=6,
    )
    recipe = DatasetRecipe(
        system=beam,
        load=WhiteNoise(position=4.5, rms=100.0),
        sensors=[
            Accelerometer(
                position=position,
                noise=GaussianNoise(snr_db=30.0),
            )
            for position in (1.0, 2.0, 3.0, 4.0)
        ],
        vary={
            "young_modulus": Uniform(190.0e9, 220.0e9),
            "damage.position": Uniform(0.5, 4.5),
            "damage.severity": Uniform(0.0, 0.30),
        },
        duration=5.0,
        sampling_rate=200.0,
    )
    return recipe.generate(
        n_samples=sample_count,
        output=output,
        seed=seed,
        workers=workers,
    )
