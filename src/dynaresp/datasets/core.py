"""Indexable structural datasets backed by NumPy arrays or lazy Zarr arrays."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np

from dynaresp.types import FloatArray

Array = Any


def _as_sample_value(value: Array) -> float | FloatArray:
    array = np.asarray(value)
    if array.ndim == 0:
        return float(array)
    return np.asarray(array, dtype=np.float64)


@dataclass(frozen=True)
class StructuralSample:
    """One measured signal and all physical ground truth that produced it."""

    signal: FloatArray
    clean_signal: FloatArray
    time: FloatArray
    positions: FloatArray
    target: dict[str, float | FloatArray]
    system: dict[str, object]
    modal: dict[str, FloatArray]
    load: dict[str, object]
    metadata: dict[str, object]


class StructuralDataset:
    """Lazy, indexable collection of structural simulations."""

    schema_version = 3

    def __init__(
        self,
        arrays: Mapping[str, Array],
        metadata: Mapping[str, object],
        *,
        store: object | None = None,
    ) -> None:
        self._arrays = dict(arrays)
        self.metadata = dict(metadata)
        self._store = store
        self._validate()

    def _validate(self) -> None:
        required = {
            "time",
            "positions",
            "signal",
            "clean_signal",
            "response/displacement",
            "response/velocity",
            "response/acceleration",
            "system/mass_matrix",
            "system/damping_matrix",
            "system/stiffness_matrix",
            "modal/frequencies_hz",
            "modal/mode_shapes",
            "load/force",
            "load/values",
            "metadata/seed",
        }
        missing = required - self._arrays.keys()
        if missing:
            raise ValueError(f"dataset is missing arrays: {sorted(missing)}")
        signal_shape = self._arrays["signal"].shape
        if len(signal_shape) != 3:
            raise ValueError("signal must have shape (samples, sensors, time)")
        if self._arrays["clean_signal"].shape != signal_shape:
            raise ValueError("clean_signal must match signal")
        if self._arrays["time"].shape != (signal_shape[2],):
            raise ValueError("time must match the signal time dimension")
        if len(self._arrays["positions"].shape) != 1:
            raise ValueError("positions must be a vector")
        for name, array in self._arrays.items():
            if name not in {"time", "positions"} and array.shape[0] != signal_shape[0]:
                raise ValueError(f"{name} must contain one entry per sample")

    def __len__(self) -> int:
        return int(self._arrays["signal"].shape[0])

    @property
    def signal(self) -> Array:
        """The full signal array; remains lazy for a Zarr-backed dataset."""
        return self._arrays["signal"]

    @property
    def clean_signal(self) -> Array:
        """The full noise-free measurement array."""
        return self._arrays["clean_signal"]

    @property
    def time(self) -> FloatArray:
        """Shared simulation time coordinate."""
        return np.asarray(self._arrays["time"], dtype=np.float64)

    @property
    def positions(self) -> FloatArray:
        """Shared physical-position or MDOF-index axis."""
        return np.asarray(self._arrays["positions"], dtype=np.float64)

    def __getitem__(self, index: int) -> StructuralSample:
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise TypeError("dataset indices must be integers")
        resolved = int(index)
        if resolved < 0:
            resolved += len(self)
        if resolved < 0 or resolved >= len(self):
            raise IndexError("dataset index out of range")

        parameter_keys = self.metadata.get("parameter_keys", {})
        if not isinstance(parameter_keys, Mapping):
            raise TypeError("dataset parameter_keys metadata must be a mapping")
        parameters = {
            str(name): _as_sample_value(self._arrays[str(path)][resolved])
            for name, path in parameter_keys.items()
        }
        target_keys = self.metadata.get("target_keys", {})
        if not isinstance(target_keys, Mapping):
            raise TypeError("dataset target_keys metadata must be a mapping")
        target = {
            str(name): _as_sample_value(self._arrays[str(path)][resolved])
            for name, path in target_keys.items()
        }

        system_config = self.metadata.get("system", {})
        system = {
            "mass_matrix": np.asarray(
                self._arrays["system/mass_matrix"][resolved], dtype=np.float64
            ),
            "damping_matrix": np.asarray(
                self._arrays["system/damping_matrix"][resolved], dtype=np.float64
            ),
            "stiffness_matrix": np.asarray(
                self._arrays["system/stiffness_matrix"][resolved], dtype=np.float64
            ),
            "properties": {"definition": system_config, **parameters},
        }
        modal = {
            "frequencies_hz": np.asarray(
                self._arrays["modal/frequencies_hz"][resolved], dtype=np.float64
            ),
            "mode_shapes": np.asarray(
                self._arrays["modal/mode_shapes"][resolved], dtype=np.float64
            ),
        }
        load = {
            "force": np.asarray(self._arrays["load/force"][resolved], dtype=np.float64),
            "values": np.asarray(
                self._arrays["load/values"][resolved], dtype=np.float64
            ),
            "definition": self.metadata.get("load", {}),
        }
        sample_metadata = {
            "index": resolved,
            "seed": int(self._arrays["metadata/seed"][resolved]),
            "dynaresp_version": self.metadata.get("dynaresp_version", "unknown"),
            "parameters": parameters,
            "generation": self.metadata.get("generation", {}),
        }
        return StructuralSample(
            signal=np.asarray(self._arrays["signal"][resolved], dtype=np.float64),
            clean_signal=np.asarray(
                self._arrays["clean_signal"][resolved], dtype=np.float64
            ),
            time=self.time,
            positions=self.positions,
            target=target,
            system=system,
            modal=modal,
            load=load,
            metadata=sample_metadata,
        )

    def sample_field(self, sample: StructuralSample, name: str) -> object:
        """Resolve a named signal, target, parameter, or physical field."""
        aliases: dict[str, object] = {
            "signal": sample.signal,
            "clean_signal": sample.clean_signal,
            "frequencies": sample.modal["frequencies_hz"],
            "frequencies_hz": sample.modal["frequencies_hz"],
            "mode_shapes": sample.modal["mode_shapes"],
            "mass_matrix": sample.system["mass_matrix"],
            "damping_matrix": sample.system["damping_matrix"],
            "stiffness_matrix": sample.system["stiffness_matrix"],
            "force": sample.load["force"],
        }
        if name in aliases:
            return aliases[name]
        if name in sample.target:
            return sample.target[name]
        if name in sample.metadata["parameters"]:  # type: ignore[operator]
            return sample.metadata["parameters"][name]  # type: ignore[index]
        raise KeyError(f"unknown dataset field {name!r}")

    _sample_field = sample_field

    def to_torch(
        self,
        *,
        inputs: str = "signal",
        targets: str,
        extras: Sequence[str] = (),
    ) -> object:
        """Return a lazy PyTorch-compatible view of this dataset."""
        try:
            import torch
        except ImportError as error:
            raise ImportError(
                "PyTorch is optional; install dynaresp with the 'torch' extra"
            ) from error

        source = self
        requested_extras = tuple(extras)

        class TorchStructuralDataset:
            def __len__(self) -> int:
                return len(source)

            def __getitem__(self, index: int) -> object:
                sample = source[index]

                def tensor(name: str) -> object:
                    values = np.asarray(source.sample_field(sample, name))
                    return torch.as_tensor(values, dtype=torch.float32)

                if not requested_extras:
                    return tensor(inputs), tensor(targets)
                result = {
                    "signal": tensor(inputs),
                    "target": tensor(targets),
                }
                result.update({name: tensor(name) for name in requested_extras})
                return result

        return TorchStructuralDataset()

    def to_xarray(self) -> object:
        """Materialize a labeled xarray Dataset."""
        try:
            import xarray as xr
        except ImportError as error:
            raise ImportError(
                "xarray is optional; install dynaresp with the 'analysis' extra"
            ) from error
        data_vars: dict[str, tuple[tuple[str, ...], FloatArray]] = {
            "signal": (
                ("sample", "sensor", "time"),
                np.asarray(self._arrays["signal"], dtype=np.float64),
            ),
            "clean_signal": (
                ("sample", "sensor", "time"),
                np.asarray(self._arrays["clean_signal"], dtype=np.float64),
            ),
            "frequencies_hz": (
                ("sample", "mode"),
                np.asarray(self._arrays["modal/frequencies_hz"], dtype=np.float64),
            ),
        }
        parameter_keys = self.metadata.get("parameter_keys", {})
        if isinstance(parameter_keys, Mapping):
            for name, path in parameter_keys.items():
                values = np.asarray(self._arrays[str(path)], dtype=np.float64)
                if values.ndim == 1:
                    data_vars[str(name)] = (("sample",), values)
        return xr.Dataset(
            data_vars=data_vars,
            coords={
                "time": self.time,
                "position": self.positions,
                "sample": np.arange(len(self)),
            },
            attrs={"dynaresp": self.metadata},
        )

    def properties(self) -> object:
        """Return scalar physical parameters and modal frequencies as a dataframe."""
        try:
            import pandas as pd
        except ImportError as error:
            raise ImportError(
                "pandas is optional; install dynaresp with the 'analysis' extra"
            ) from error
        columns: dict[str, FloatArray] = {}
        parameter_keys = self.metadata.get("parameter_keys", {})
        if isinstance(parameter_keys, Mapping):
            for name, path in parameter_keys.items():
                values = np.asarray(self._arrays[str(path)], dtype=np.float64)
                if values.ndim == 1:
                    columns[str(name).replace(".", "_")] = values
        frequencies = np.asarray(self._arrays["modal/frequencies_hz"], dtype=np.float64)
        for mode in range(frequencies.shape[1]):
            columns[f"f{mode + 1}_hz"] = frequencies[:, mode]
        return pd.DataFrame(columns)

    def summary(self) -> str:
        """Return a compact human-readable dataset summary."""
        signal_shape = self._arrays["signal"].shape
        variable_names = self.metadata.get("parameter_keys", {})
        variable_text = (
            ", ".join(variable_names) if isinstance(variable_names, Mapping) else ""
        )
        lines = [
            "dynaresp StructuralDataset",
            f"Samples: {len(self):,}",
            f"System: {self.metadata.get('system_type', 'unknown')}",
            f"Time samples: {self.time.size}",
            f"Position samples: {self.positions.size}",
            f"Sensors: {signal_shape[1]}",
            f"Signal shape: {signal_shape[1:]}",
            f"Recorded parameters: {variable_text or 'none'}",
            f"Storage: {'Zarr (lazy)' if self._store is not None else 'memory'}",
        ]
        return "\n".join(lines)

    @classmethod
    def from_records(
        cls,
        records: Iterable[Mapping[str, np.ndarray]],
        *,
        n_samples: int,
        time: FloatArray,
        positions: FloatArray,
        metadata: Mapping[str, object],
        output: str | Path | None = None,
    ) -> StructuralDataset:
        """Construct a dataset while optionally writing each sample directly."""
        iterator = iter(records)
        try:
            first = dict(next(iterator))
        except StopIteration as error:
            raise ValueError("records must contain at least one sample") from error
        if output is None:
            collected = {name: [value] for name, value in first.items()}
            for record in iterator:
                if record.keys() != first.keys():
                    raise ValueError("dataset records changed fields between samples")
                for name, value in record.items():
                    collected[name].append(value)
            arrays: dict[str, Array] = {
                "time": np.asarray(time, dtype=np.float64),
                "positions": np.asarray(positions, dtype=np.float64),
                **{name: np.stack(values) for name, values in collected.items()},
            }
            if arrays["signal"].shape[0] != n_samples:
                raise ValueError("record count does not match n_samples")
            return cls(arrays, metadata)

        zarr = _import_zarr()
        group = zarr.open_group(str(Path(output)), mode="w-")
        _zarr_create(group, "time", np.asarray(time, dtype=np.float64), None)
        _zarr_create(group, "positions", np.asarray(positions, dtype=np.float64), None)
        array_keys = list(first)
        for name, value in first.items():
            _zarr_create(group, name, value, n_samples)
            _zarr_get(group, name)[0] = value
        written = 1
        for index, record in enumerate(iterator, start=1):
            if index >= n_samples:
                raise ValueError("record count exceeds n_samples")
            if record.keys() != first.keys():
                raise ValueError("dataset records changed fields between samples")
            for name, value in record.items():
                target = _zarr_get(group, name)
                if target.shape[1:] != value.shape:
                    raise ValueError(f"{name} changed shape between samples")
                target[index] = value
            written += 1
        if written != n_samples:
            raise ValueError("record count does not match n_samples")
        stored_metadata = {
            **metadata,
            "array_keys": ["time", "positions", *array_keys],
        }
        group.attrs["metadata_json"] = json.dumps(stored_metadata, sort_keys=True)
        return cls.open(output)

    @classmethod
    def open(cls, path: str | Path) -> Self:
        """Open a Zarr dataset without loading its sample arrays into memory."""
        zarr = _import_zarr()
        group = zarr.open_group(str(Path(path)), mode="r")
        try:
            raw_metadata = group.attrs["metadata_json"]
        except KeyError as error:
            raise ValueError("not a dynaresp Zarr dataset") from error
        metadata = json.loads(str(raw_metadata))
        if not isinstance(metadata, dict):
            raise TypeError("dataset metadata must be a JSON object")
        keys = metadata.get("array_keys", [])
        if not isinstance(keys, list):
            raise TypeError("dataset array_keys metadata is invalid")
        arrays = {str(name): _zarr_get(group, str(name)) for name in keys}
        return cls(arrays, metadata, store=group)


def _import_zarr() -> Any:
    try:
        import zarr
    except ImportError as error:
        raise ImportError("Zarr storage requires the 'zarr' package") from error
    return zarr


def _zarr_get(group: Any, path: str) -> Any:
    current = group
    for part in path.split("/"):
        current = current[part]
    return current


def _zarr_create(
    root: Any,
    path: str,
    value: np.ndarray,
    n_samples: int | None,
) -> None:
    parts = path.split("/")
    group = root
    for part in parts[:-1]:
        group = group.require_group(part)
    array = np.asarray(value)
    if n_samples is None:
        target = group.create_array(parts[-1], shape=array.shape, dtype=array.dtype)
        target[...] = array
        return
    shape = (n_samples, *array.shape)
    sample_chunk = min(n_samples, 32)
    chunks = (sample_chunk, *array.shape) if array.shape else (sample_chunk,)
    group.create_array(parts[-1], shape=shape, chunks=chunks, dtype=array.dtype)
