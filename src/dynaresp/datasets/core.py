"""Indexable structural datasets backed by NumPy arrays or lazy Zarr arrays."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np

from dynaresp.axes import validate_positions, validate_time
from dynaresp.types import FloatArray

Array = Any


def _as_sample_value(value: Array) -> float | FloatArray:
    array = np.asarray(value)
    if array.ndim == 0:
        return float(array)
    return np.asarray(array, dtype=np.float64)


@dataclass(frozen=True)
class StructuralSample:
    """One measured signal and all physical ground truth that produced it.

    ``signal`` and ``clean_signal`` have shape ``(sensors, time)``. System
    matrices use ``(degrees_of_freedom, degrees_of_freedom)``; modal shapes use
    ``(modes, positions)``; and the generalized ``load["force"]`` uses
    ``(degrees_of_freedom, time)``. The diagnostic ``load["values"]`` uses
    ``(positions, time)``. ``target`` contains the logical targets declared by
    dataset metadata, so callers need not know their storage paths.

    The dataclass is frozen to keep its fields bound to one realization, but
    contained NumPy arrays and dictionaries are ordinary mutable objects.
    """

    signal: FloatArray
    clean_signal: FloatArray
    time: FloatArray
    positions: FloatArray
    target: dict[str, float | FloatArray]
    system: dict[str, object]
    modal: dict[str, FloatArray]
    load: dict[str, object]
    metadata: dict[str, object]


class TorchStructuralDataset:
    """Pickleable lazy PyTorch view returned by ``StructuralDataset.to_torch``.

    Samples are read from ``source`` only when indexed and converted to
    ``float32`` tensors. Without extras, indexing returns an ``(input, target)``
    tuple. With extras, it returns a dictionary containing ``signal``,
    ``target``, and each requested extra field. Keeping this adapter at module
    scope allows multiprocessing data loaders to pickle it.
    """

    def __init__(
        self,
        source: StructuralDataset,
        inputs: str,
        targets: str,
        extras: Sequence[str],
    ) -> None:
        self.source = source
        self.inputs = inputs
        self.targets = targets
        self.extras = tuple(extras)

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int) -> object:
        import torch

        sample = self.source[index]

        def tensor(name: str) -> object:
            values = np.asarray(self.source.sample_field(sample, name))
            return torch.as_tensor(values, dtype=torch.float32)

        if not self.extras:
            return tensor(self.inputs), tensor(self.targets)
        result = {
            "signal": tensor(self.inputs),
            "target": tensor(self.targets),
        }
        result.update({name: tensor(name) for name in self.extras})
        return result


class StructuralDataset:
    """Validated, indexable collection of structural simulations.

    Schema version 3 stores ``time`` and ``positions`` once. Every other array
    begins with the sample dimension; signals use ``(sample, sensor, time)``,
    responses use ``(sample, degrees_of_freedom, time)``, and modal shapes use
    ``(sample, mode, position)``.

    In-memory arrays are ordinary NumPy arrays. Arrays opened from Zarr remain
    lazy until a property, sample, or analysis adapter materializes them.
    Logical parameter and target names are resolved through ``parameter_keys``
    and ``target_keys`` metadata instead of inferred from path prefixes. This
    keeps schema-v3 stores compatible whether a target has a dedicated
    ``target/...`` array or refers to a parameter array.
    """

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
        """Validate the schema contract without materializing lazy sample arrays."""
        if self.metadata.get("schema_version") != self.schema_version:
            raise ValueError(
                f"unsupported dataset schema_version; expected {self.schema_version}"
            )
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
        signal_shape = tuple(self._arrays["signal"].shape)
        if len(signal_shape) != 3:
            raise ValueError("signal must have shape (samples, sensors, time)")
        n_samples, _, n_time = signal_shape
        if tuple(self._arrays["clean_signal"].shape) != signal_shape:
            raise ValueError("clean_signal must match signal")
        if tuple(self._arrays["time"].shape) != (n_time,):
            raise ValueError("time must match the signal time dimension")
        validate_time(self._arrays["time"])
        position_shape = tuple(self._arrays["positions"].shape)
        if len(position_shape) != 1:
            raise ValueError("positions must be a vector")
        validate_positions(self._arrays["positions"])
        n_positions = position_shape[0]
        for name, array in self._arrays.items():
            shape = tuple(array.shape)
            if name not in {"time", "positions"} and (
                not shape or shape[0] != n_samples
            ):
                raise ValueError(f"{name} must contain one entry per sample")

        response_shape = tuple(self._arrays["response/displacement"].shape)
        if len(response_shape) != 3 or response_shape[0] != n_samples:
            raise ValueError("response arrays must have shape (samples, dof, time)")
        _, n_dof, response_time = response_shape
        if response_time != n_time:
            raise ValueError("response arrays must match the signal time dimension")
        for name in ("response/velocity", "response/acceleration"):
            if tuple(self._arrays[name].shape) != response_shape:
                raise ValueError(f"{name} must match response/displacement")
        matrix_shape = (n_samples, n_dof, n_dof)
        for name in (
            "system/mass_matrix",
            "system/damping_matrix",
            "system/stiffness_matrix",
        ):
            if tuple(self._arrays[name].shape) != matrix_shape:
                raise ValueError(f"{name} must have shape (samples, dof, dof)")
        if tuple(self._arrays["load/force"].shape) != response_shape:
            raise ValueError("load/force must match the response arrays")
        if tuple(self._arrays["load/values"].shape) != (
            n_samples,
            n_positions,
            n_time,
        ):
            raise ValueError("load/values must have shape (samples, positions, time)")

        frequency_shape = tuple(self._arrays["modal/frequencies_hz"].shape)
        if len(frequency_shape) != 2 or frequency_shape[0] != n_samples:
            raise ValueError("modal/frequencies_hz must have shape (samples, modes)")
        if tuple(self._arrays["modal/mode_shapes"].shape) != (
            n_samples,
            frequency_shape[1],
            n_positions,
        ):
            raise ValueError(
                "modal/mode_shapes must have shape (samples, modes, positions)"
            )
        if tuple(self._arrays["metadata/seed"].shape) != (n_samples,):
            raise ValueError("metadata/seed must have shape (samples,)")

        recorded_count = self.metadata.get("n_samples")
        if recorded_count is not None and recorded_count != n_samples:
            raise ValueError("metadata n_samples does not match the arrays")
        self._metadata_paths("parameter_keys")
        self._metadata_paths("target_keys")

    def _metadata_paths(self, key: str) -> dict[str, str]:
        """Return a validated logical-name-to-array-path metadata mapping."""
        paths = self.metadata.get(key, {})
        if not isinstance(paths, Mapping):
            raise TypeError(f"dataset {key} metadata must be a mapping")
        normalized: dict[str, str] = {}
        for name, path in paths.items():
            if not isinstance(name, str) or not isinstance(path, str):
                raise TypeError(f"dataset {key} metadata must map strings to strings")
            if path not in self._arrays:
                raise ValueError(f"dataset {key} references missing array {path!r}")
            normalized[name] = path
        return normalized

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
        """Materialize one realization while shared coordinates stay reusable."""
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
        system_definition = (
            system_config.get("definition", system_config)
            if isinstance(system_config, Mapping)
            else system_config
        )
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
            "properties": {"definition": system_definition},
        }
        modal = {
            "frequencies_hz": np.asarray(
                self._arrays["modal/frequencies_hz"][resolved], dtype=np.float64
            ),
            "mode_shapes": np.asarray(
                self._arrays["modal/mode_shapes"][resolved], dtype=np.float64
            ),
        }
        load_config = self.metadata.get("load", {})
        load_definition = (
            load_config.get("definition", load_config)
            if isinstance(load_config, Mapping)
            else load_config
        )
        load = {
            "force": np.asarray(self._arrays["load/force"][resolved], dtype=np.float64),
            "values": np.asarray(
                self._arrays["load/values"][resolved], dtype=np.float64
            ),
            "definition": load_definition,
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
        """Resolve an adapter field by public alias, target, or parameter name."""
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

    def to_torch(
        self,
        *,
        inputs: str = "signal",
        targets: str,
        extras: Sequence[str] = (),
    ) -> object:
        """Return a lazy, pickleable PyTorch-compatible view.

        ``inputs``, ``targets``, and ``extras`` use the same names accepted by
        :meth:`sample_field`. Values are converted to ``torch.float32`` only
        when an item is requested, so a Zarr-backed source remains lazy.
        """
        try:
            __import__("torch")
        except ImportError as error:
            raise ImportError(
                "PyTorch is optional; install dynaresp with the 'torch' extra"
            ) from error
        return TorchStructuralDataset(self, inputs, targets, extras)

    def to_xarray(self) -> object:
        """Materialize signals, frequencies, and scalar parameters as xarray."""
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
        """Materialize scalar parameters and modal frequencies as a dataframe."""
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
        """Construct a dataset from identically shaped per-sample records.

        With no ``output``, records are stacked into memory. With ``output``,
        each record is written directly to a temporary Zarr directory beside
        the destination. The completed store is reopened and validated before
        one same-filesystem rename publishes it. Failures remove the temporary
        store, and an existing destination is never overwritten.
        """
        iterator = iter(records)
        try:
            first = dict(next(iterator))
        except StopIteration as error:
            raise ValueError("records must contain at least one sample") from error
        if output is None:
            collected = {name: [value] for name, value in first.items()}
            for record in iterator:
                if set(record) != set(first):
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

        destination = Path(output)
        if os.path.lexists(destination):
            raise FileExistsError(f"dataset destination already exists: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(
            tempfile.mkdtemp(
                prefix=f".{destination.name}.",
                suffix=".tmp",
                dir=destination.parent,
            )
        )
        committed = False
        try:
            zarr = _import_zarr()
            group = zarr.open_group(str(temporary), mode="w")
            _zarr_create(group, "time", np.asarray(time, dtype=np.float64), None)
            _zarr_create(
                group,
                "positions",
                np.asarray(positions, dtype=np.float64),
                None,
            )
            array_keys = list(first)
            for name, value in first.items():
                _zarr_create(group, name, value, n_samples)
                _zarr_get(group, name)[0] = value
            written = 1
            for index, record in enumerate(iterator, start=1):
                if index >= n_samples:
                    raise ValueError("record count exceeds n_samples")
                if set(record) != set(first):
                    raise ValueError("dataset records changed fields between samples")
                for name, value in record.items():
                    sample = np.asarray(value)
                    target = _zarr_get(group, name)
                    if target.shape[1:] != sample.shape:
                        raise ValueError(f"{name} changed shape between samples")
                    target[index] = sample
                written += 1
            if written != n_samples:
                raise ValueError("record count does not match n_samples")
            stored_metadata = {
                **metadata,
                "array_keys": ["time", "positions", *array_keys],
            }
            group.attrs["metadata_json"] = json.dumps(stored_metadata, sort_keys=True)
            cls.open(temporary)
            if os.path.lexists(destination):
                raise FileExistsError(
                    f"dataset destination already exists: {destination}"
                )
            temporary.rename(destination)
            committed = True
        finally:
            if not committed:
                shutil.rmtree(temporary, ignore_errors=True)
        return cls.open(destination)

    @classmethod
    def open(cls, path: str | Path) -> Self:
        """Open and validate a schema-v3 Zarr store without loading samples.

        Array locations, including target locations used by older schema-v3
        writers, come from the stored metadata rather than naming assumptions.
        """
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
        if metadata.get("schema_version") != cls.schema_version:
            raise ValueError(
                f"unsupported dataset schema_version; expected {cls.schema_version}"
            )
        if any(not isinstance(name, str) for name in keys) or len(set(keys)) != len(
            keys
        ):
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
    """Create a coordinate or sample array with valid chunks for empty axes."""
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
    chunks = (
        (sample_chunk, *(max(1, size) for size in array.shape))
        if array.shape
        else (sample_chunk,)
    )
    group.create_array(parts[-1], shape=shape, chunks=chunks, dtype=array.dtype)
