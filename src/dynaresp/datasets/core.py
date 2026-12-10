"""Indexable structural datasets backed by NumPy arrays or lazy Zarr arrays."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any, Self

import numpy as np

from dynaresp.axes import validate_positions, validate_time

Array = Any

_COORDINATE_PATHS = {"time", "positions"}
_PHYSICS_PATHS = {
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
_RECORD_PATHS = _COORDINATE_PATHS | _PHYSICS_PATHS | {"parameters", "metadata"}
_FIELD_ALIASES = {
    "frequencies": "modal/frequencies_hz",
    "frequencies_hz": "modal/frequencies_hz",
    "mode_shapes": "modal/mode_shapes",
    "displacement": "response/displacement",
    "velocity": "response/velocity",
    "acceleration": "response/acceleration",
    "mass_matrix": "system/mass_matrix",
    "damping_matrix": "system/damping_matrix",
    "stiffness_matrix": "system/stiffness_matrix",
    "force": "load/force",
    "load_values": "load/values",
}


def _as_sample_value(value: Array) -> object:
    array = np.asarray(value)
    if array.ndim == 0:
        return array[()]
    return array


@dataclass(frozen=True)
class StructuralSample:
    """One realization containing only the fields selected for storage.

    ``signal`` and ``clean_signal`` have shape ``(sensors, time)``. System
    matrices use ``(degrees_of_freedom, degrees_of_freedom)``; modal shapes use
    ``(modes, positions)``; and the generalized ``load["force"]`` uses
    ``(degrees_of_freedom, time)``. The diagnostic ``load["values"]`` uses
    ``(positions, time)``. ``target`` contains the logical targets declared by
    dataset metadata, so callers need not know their storage paths.

    The dataclass is frozen to keep its fields bound to one realization, but
    contained NumPy arrays and dictionaries are ordinary mutable objects.
    """

    signal: Array | None
    clean_signal: Array | None
    time: Array | None
    positions: Array | None
    target: dict[str, object]
    system: dict[str, object]
    modal: dict[str, object]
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
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: Sequence[int]) -> list[object]:
        """Read a DataLoader batch in sampler order, grouping reads by field."""
        import torch

        rows = [self.source._resolve_index(index) for index in indices]
        if not rows:
            return []
        contiguous = rows == list(range(rows[0], rows[0] + len(rows)))

        def column(name: str, *, logical_first: bool = False) -> Sequence[Any]:
            path = self.source._field_path(name, logical_first=logical_first)
            array = self.source._array(path)
            if path in _COORDINATE_PATHS:
                shared = torch.as_tensor(np.asarray(array), dtype=torch.float32)
                return [shared] * len(rows)
            if contiguous:
                values = array[rows[0] : rows[-1] + 1]
            elif self.source._store is not None:
                values = array.oindex[rows]
            else:
                values = array[rows]
            return list(torch.as_tensor(np.asarray(values), dtype=torch.float32))

        inputs = column(self.inputs)
        targets = column(self.targets, logical_first=True)
        if not self.extras:
            return list(zip(inputs, targets, strict=True))
        fields = {"signal": inputs, "target": targets}
        fields.update({name: column(name) for name in self.extras})
        return [
            {name: values[i] for name, values in fields.items()}
            for i in range(len(rows))
        ]


class StructuralDataset:
    """Validated, indexable collection of structural simulations.

    Schema version 4 stores only explicitly selected arrays. Shared ``time`` and
    ``positions`` coordinates have no sample dimension; every selected sample
    array begins with it. Signals use ``(sample, sensor, time)``, responses use
    ``(sample, degrees_of_freedom, time)``, and modal shapes use
    ``(sample, mode, position)``. ``metadata["n_samples"]`` remains authoritative
    even when no sample arrays were selected.

    In-memory arrays are ordinary NumPy arrays. Arrays opened from Zarr remain
    lazy until a property, sample, or analysis adapter materializes them.
    Logical parameter and target names are resolved through ``parameter_keys``
    and ``target_keys`` metadata instead of inferred from path prefixes. This
    keeps parameter and target views independent of their physical paths.
    """

    schema_version = 4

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
        self._n_samples = 0
        self._validate()

    def _validate(self) -> None:
        """Validate the schema contract without materializing lazy sample arrays."""
        if self.metadata.get("schema_version") != self.schema_version:
            raise ValueError(
                f"unsupported dataset schema_version; expected {self.schema_version}"
            )
        recorded_count = self.metadata.get("n_samples")
        if (
            isinstance(recorded_count, bool)
            or not isinstance(recorded_count, Integral)
            or recorded_count < 1
        ):
            raise ValueError("dataset metadata n_samples must be a positive integer")
        n_samples = int(recorded_count)
        self._n_samples = n_samples

        record = self._selected_paths()
        storage_dtype = self._storage_dtype()
        if "parameter_keys" not in self.metadata or "target_keys" not in self.metadata:
            raise ValueError(
                "dataset metadata must define parameter_keys and target_keys"
            )

        parameter_paths = self._metadata_paths("parameter_keys")
        target_paths = self._metadata_paths("target_keys")
        if parameter_paths != target_paths:
            raise ValueError("dataset parameter_keys and target_keys must match")
        if any(not path.startswith("parameters/") for path in parameter_paths.values()):
            raise ValueError("dataset parameter paths must use the parameters group")
        if "parameters" not in record and parameter_paths:
            raise ValueError("dataset did not select case parameters")
        if ("generation" in self.metadata) != ("metadata" in record):
            raise ValueError("dataset generation metadata does not match record")
        known_paths = (
            _COORDINATE_PATHS
            | _PHYSICS_PATHS
            | set(parameter_paths.values())
            | set(target_paths.values())
        )
        unknown = self._arrays.keys() - known_paths
        if unknown:
            raise ValueError(f"dataset contains unknown arrays: {sorted(unknown)}")

        array_keys = self.metadata.get("array_keys")
        if (
            not isinstance(array_keys, list)
            or any(not isinstance(name, str) for name in array_keys)
            or len(set(array_keys)) != len(array_keys)
        ):
            raise TypeError("dataset array_keys metadata is invalid")
        missing = set(array_keys) - self._arrays.keys()
        if missing:
            raise ValueError(f"dataset is missing arrays: {sorted(missing)}")
        unlisted = self._arrays.keys() - set(array_keys)
        if unlisted:
            raise ValueError(
                f"dataset contains arrays absent from array_keys: {sorted(unlisted)}"
            )

        selected_arrays = record - {"parameters", "metadata"}
        static_arrays = self._arrays.keys() & (_COORDINATE_PATHS | _PHYSICS_PATHS)
        missing_selected = selected_arrays - self._arrays.keys()
        if missing_selected:
            raise ValueError(f"dataset is missing arrays: {sorted(missing_selected)}")
        unselected = static_arrays - selected_arrays
        if unselected:
            raise ValueError(
                f"dataset contains unselected arrays: {sorted(unselected)}"
            )

        for name, array in self._arrays.items():
            dtype = np.dtype(array.dtype)
            if dtype.kind == "f" and dtype != storage_dtype:
                raise ValueError(f"{name} dtype does not match dataset storage_dtype")

        for name, array in self._arrays.items():
            shape = tuple(array.shape)
            if name not in _COORDINATE_PATHS and (not shape or shape[0] != n_samples):
                raise ValueError(f"{name} must contain one entry per sample")

        if "time" in self._arrays and len(self._arrays["time"].shape) != 1:
            raise ValueError("time must be a vector")
        if "positions" in self._arrays and len(self._arrays["positions"].shape) != 1:
            raise ValueError("positions must be a vector")

        for name in ("signal", "clean_signal"):
            if name in self._arrays and len(self._arrays[name].shape) != 3:
                raise ValueError(f"{name} must have shape (samples, sensors, time)")
        response_names = (
            "response/displacement",
            "response/velocity",
            "response/acceleration",
        )
        for name in response_names:
            if name in self._arrays and len(self._arrays[name].shape) != 3:
                raise ValueError(f"{name} must have shape (samples, dof, time)")
        matrix_names = (
            "system/mass_matrix",
            "system/damping_matrix",
            "system/stiffness_matrix",
        )
        for name in matrix_names:
            if name in self._arrays:
                shape = tuple(self._arrays[name].shape)
                if len(shape) != 3 or shape[1] != shape[2]:
                    raise ValueError(f"{name} must have shape (samples, dof, dof)")
        if (
            "modal/frequencies_hz" in self._arrays
            and len(self._arrays["modal/frequencies_hz"].shape) != 2
        ):
            raise ValueError("modal/frequencies_hz must have shape (samples, modes)")
        if (
            "modal/mode_shapes" in self._arrays
            and len(self._arrays["modal/mode_shapes"].shape) != 3
        ):
            raise ValueError(
                "modal/mode_shapes must have shape (samples, modes, positions)"
            )
        for name in ("load/force", "load/values"):
            if name in self._arrays and len(self._arrays[name].shape) != 3:
                raise ValueError(f"{name} must have three dimensions")
        if "metadata/seed" in self._arrays and tuple(
            self._arrays["metadata/seed"].shape
        ) != (n_samples,):
            raise ValueError("metadata/seed must have shape (samples,)")

        self._validate_related_shapes(response_names, matrix_names)
        if "time" in self._arrays:
            validate_time(self._arrays["time"])
        if "positions" in self._arrays:
            validate_positions(self._arrays["positions"])

    def _selected_paths(self) -> set[str]:
        record = self.metadata.get("record")
        if not isinstance(record, list) or not record:
            raise ValueError("dataset record metadata must be a non-empty list")
        if any(not isinstance(path, str) for path in record):
            raise TypeError("dataset record metadata must contain strings")
        if len(set(record)) != len(record):
            raise ValueError("dataset record metadata contains duplicates")
        unknown = set(record) - _RECORD_PATHS
        if unknown:
            raise ValueError(f"dataset record metadata is invalid: {sorted(unknown)}")
        return set(record)

    def _storage_dtype(self) -> np.dtype[Any]:
        value = self.metadata.get("storage_dtype")
        if not isinstance(value, str):
            raise TypeError("dataset storage_dtype metadata must be a string")
        try:
            dtype = np.dtype(value)
        except (TypeError, ValueError) as error:
            raise TypeError("dataset storage_dtype metadata is invalid") from error
        if dtype.kind != "f":
            raise TypeError("dataset storage_dtype metadata must be floating")
        return dtype

    def _validate_related_shapes(
        self,
        response_names: Sequence[str],
        matrix_names: Sequence[str],
    ) -> None:
        """Validate dimensions shared by whichever related arrays were selected."""
        if {"signal", "clean_signal"} <= self._arrays.keys() and tuple(
            self._arrays["clean_signal"].shape
        ) != tuple(self._arrays["signal"].shape):
            raise ValueError("clean_signal must match signal")

        time_names = (
            "signal",
            "clean_signal",
            *response_names,
            "load/force",
            "load/values",
        )
        recorded_time_names = [name for name in time_names if name in self._arrays]
        time_size = (
            self._arrays["time"].shape[0]
            if "time" in self._arrays
            else self._arrays[recorded_time_names[0]].shape[-1]
            if recorded_time_names
            else None
        )
        for name in recorded_time_names:
            if self._arrays[name].shape[-1] != time_size:
                if name == "signal":
                    raise ValueError("time must match the signal time dimension")
                raise ValueError(f"{name} must match the time coordinate")

        responses = [name for name in response_names if name in self._arrays]
        if responses:
            response_shape = tuple(self._arrays[responses[0]].shape)
            for name in responses[1:]:
                if tuple(self._arrays[name].shape) != response_shape:
                    raise ValueError(f"{name} must match {responses[0]}")
            if (
                "load/force" in self._arrays
                and tuple(self._arrays["load/force"].shape) != response_shape
            ):
                raise ValueError("load/force must match the response arrays")

        matrices = [name for name in matrix_names if name in self._arrays]
        if matrices:
            matrix_shape = tuple(self._arrays[matrices[0]].shape)
            for name in matrices[1:]:
                if tuple(self._arrays[name].shape) != matrix_shape:
                    raise ValueError(f"{name} must match {matrices[0]}")
            if responses and matrix_shape[1] != self._arrays[responses[0]].shape[1]:
                raise ValueError(
                    "system matrices must match the response dof dimension"
                )
            if (
                "load/force" in self._arrays
                and matrix_shape[1] != self._arrays["load/force"].shape[1]
            ):
                raise ValueError(
                    "system matrices must match the load/force dof dimension"
                )

        if {
            "modal/frequencies_hz",
            "modal/mode_shapes",
        } <= self._arrays.keys() and self._arrays["modal/frequencies_hz"].shape[
            1
        ] != self._arrays["modal/mode_shapes"].shape[1]:
            raise ValueError("modal/mode_shapes must match modal/frequencies_hz")
        position_sizes = {
            name: self._arrays[name].shape[axis]
            for name, axis in (("modal/mode_shapes", 2), ("load/values", 1))
            if name in self._arrays
        }
        n_positions = (
            self._arrays["positions"].shape[0]
            if "positions" in self._arrays
            else next(iter(position_sizes.values()), None)
        )
        for name, size in position_sizes.items():
            if size != n_positions:
                raise ValueError(f"{name} must match positions")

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
        return self._n_samples

    def _array(self, path: str) -> Array:
        try:
            return self._arrays[path]
        except KeyError as error:
            raise KeyError(f"dataset field {path!r} was not recorded") from error

    @property
    def signal(self) -> Array:
        """The full signal array; remains lazy for a Zarr-backed dataset."""
        return self._array("signal")

    @property
    def clean_signal(self) -> Array:
        """The full noise-free measurement array."""
        return self._array("clean_signal")

    @property
    def time(self) -> Array:
        """Shared simulation time coordinate."""
        return np.asarray(self._array("time"))

    @property
    def positions(self) -> Array:
        """Shared physical-position or MDOF-index axis."""
        return np.asarray(self._array("positions"))

    def _resolve_index(self, index: int) -> int:
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise TypeError("dataset indices must be integers")
        resolved = int(index)
        if resolved < 0:
            resolved += len(self)
        if resolved < 0 or resolved >= len(self):
            raise IndexError("dataset index out of range")
        return resolved

    def _sample_group(self, prefix: str, index: int) -> dict[str, object]:
        marker = f"{prefix}/"
        return {
            name.removeprefix(marker): np.asarray(array[index])
            for name, array in self._arrays.items()
            if name.startswith(marker)
        }

    def __getitem__(self, index: int) -> StructuralSample:
        """Materialize one realization while shared coordinates stay reusable."""
        resolved = self._resolve_index(index)
        parameter_keys = self._metadata_paths("parameter_keys")
        parameters = {
            str(name): _as_sample_value(self._arrays[str(path)][resolved])
            for name, path in parameter_keys.items()
        }
        target_keys = self._metadata_paths("target_keys")
        target = {
            str(name): _as_sample_value(self._arrays[str(path)][resolved])
            for name, path in target_keys.items()
        }

        system = self._sample_group("system", resolved)
        modal = self._sample_group("modal", resolved)
        load = self._sample_group("load", resolved)
        sample_metadata: dict[str, object] = {"index": resolved}
        if "metadata/seed" in self._arrays:
            sample_metadata["seed"] = int(self._arrays["metadata/seed"][resolved])
        if parameters:
            sample_metadata["parameters"] = parameters
        for name in ("dynaresp_version", "generation", "sensors", "variability"):
            if name in self.metadata:
                sample_metadata[name] = self.metadata[name]
        return StructuralSample(
            signal=(
                np.asarray(self._arrays["signal"][resolved])
                if "signal" in self._arrays
                else None
            ),
            clean_signal=(
                np.asarray(self._arrays["clean_signal"][resolved])
                if "clean_signal" in self._arrays
                else None
            ),
            time=self.time if "time" in self._arrays else None,
            positions=self.positions if "positions" in self._arrays else None,
            target=target,
            system=system,
            modal=modal,
            load=load,
            metadata=sample_metadata,
        )

    def sample_field(self, sample: StructuralSample, name: str) -> object:
        """Resolve an adapter field by public alias, target, or parameter name."""
        index = sample.metadata.get("index")
        if not isinstance(index, int):
            raise TypeError("sample metadata does not contain a valid index")
        return self._sample_field_at(index, name)

    def _logical_path(self, name: str) -> str | None:
        for key in ("target_keys", "parameter_keys"):
            paths = self._metadata_paths(key)
            if name in paths:
                return paths[name]
        return None

    def _field_path(self, name: str, *, logical_first: bool = False) -> str:
        logical_path = self._logical_path(name)
        if logical_first and logical_path is not None:
            return logical_path
        path = _FIELD_ALIASES.get(name, name)
        known_paths = _COORDINATE_PATHS | _PHYSICS_PATHS
        if path in known_paths:
            if path in self._arrays:
                return path
            if logical_path is not None:
                return logical_path
            raise KeyError(f"dataset field {path!r} was not recorded")
        if logical_path is not None:
            return logical_path
        if path in self._arrays:
            return path
        raise KeyError(f"unknown dataset field {name!r}")

    def _sample_field_at(
        self,
        index: int,
        name: str,
        *,
        logical_first: bool = False,
    ) -> object:
        """Materialize one requested adapter field without building a sample."""
        resolved = self._resolve_index(index)
        path = self._field_path(name, logical_first=logical_first)
        if path in _COORDINATE_PATHS:
            return np.asarray(self._arrays[path])
        return _as_sample_value(self._arrays[path][resolved])

    def to_torch(
        self,
        *,
        inputs: str = "signal",
        targets: str,
        extras: Sequence[str] = (),
    ) -> TorchStructuralDataset:
        """Return a lazy, pickleable PyTorch-compatible view.

        ``inputs``, ``targets``, and ``extras`` use the same names accepted by
        :meth:`sample_field`. Values are converted to ``torch.float32`` only
        when requested. A PyTorch DataLoader groups reads by batch and field
        on a Zarr-backed source, including shuffled and partial batches.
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
        data_vars: dict[str, tuple[tuple[str, ...], Array]] = {}
        for name in ("signal", "clean_signal"):
            if name in self._arrays:
                data_vars[name] = (
                    ("sample", "sensor", "time"),
                    np.asarray(self._arrays[name]),
                )
        if "modal/frequencies_hz" in self._arrays:
            data_vars["frequencies_hz"] = (
                ("sample", "mode"),
                np.asarray(self._arrays["modal/frequencies_hz"]),
            )
        for name, path in self._metadata_paths("parameter_keys").items():
            values = np.asarray(self._arrays[path])
            if values.ndim == 1:
                data_vars[name] = (("sample",), values)
        coords: dict[str, Array] = {"sample": np.arange(len(self))}
        if "time" in self._arrays:
            coords["time"] = self.time
        if "positions" in self._arrays:
            coords["position"] = self.positions
        return xr.Dataset(
            data_vars=data_vars,
            coords=coords,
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
        columns: dict[str, Array] = {}
        for name, path in self._metadata_paths("parameter_keys").items():
            values = np.asarray(self._arrays[path])
            if values.ndim == 1:
                columns[name.replace(".", "_")] = values
        if "modal/frequencies_hz" in self._arrays:
            frequencies = np.asarray(self._arrays["modal/frequencies_hz"])
            for mode in range(frequencies.shape[1]):
                columns[f"f{mode + 1}_hz"] = frequencies[:, mode]
        return pd.DataFrame(columns)

    def summary(self) -> str:
        """Return a compact human-readable dataset summary."""
        variable_names = self.metadata.get("parameter_keys", {})
        variable_text = (
            ", ".join(variable_names) if isinstance(variable_names, Mapping) else ""
        )
        lines = [
            "dynaresp StructuralDataset",
            f"Samples: {len(self):,}",
            f"System: {self.metadata.get('system_type', 'unknown')}",
        ]
        if "time" in self._arrays:
            lines.append(f"Time samples: {self._arrays['time'].shape[0]}")
        if "positions" in self._arrays:
            lines.append(f"Position samples: {self._arrays['positions'].shape[0]}")
        if "signal" in self._arrays:
            signal_shape = self._arrays["signal"].shape
            lines.extend(
                [
                    f"Sensors: {signal_shape[1]}",
                    f"Signal shape: {signal_shape[1:]}",
                ]
            )
        lines.extend(
            [
                f"Recorded parameters: {variable_text or 'none'}",
                f"Storage: {'Zarr (lazy)' if self._store is not None else 'memory'}",
            ]
        )
        return "\n".join(lines)

    @classmethod
    def from_records(
        cls,
        records: Iterable[Mapping[str, np.ndarray]],
        *,
        n_samples: int,
        time: Array | None = None,
        positions: Array | None = None,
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
        if (
            isinstance(n_samples, bool)
            or not isinstance(n_samples, Integral)
            or n_samples < 1
        ):
            raise ValueError("n_samples must be a positive integer")
        sample_count = int(n_samples)
        iterator = iter(records)
        try:
            first = dict(next(iterator))
        except StopIteration as error:
            raise ValueError("records must contain at least one sample") from error
        coordinate_arrays = {
            name: np.asarray(value)
            for name, value in (("time", time), ("positions", positions))
            if value is not None
        }
        overlap = first.keys() & coordinate_arrays.keys()
        if overlap:
            raise ValueError(
                f"sample records contain coordinate arrays: {sorted(overlap)}"
            )
        if output is None:
            collected = {name: [np.asarray(value)] for name, value in first.items()}
            written = 1
            for index, record in enumerate(iterator, start=1):
                if index >= sample_count:
                    raise ValueError("record count exceeds n_samples")
                if set(record) != set(first):
                    raise ValueError("dataset records changed fields between samples")
                for name, value in record.items():
                    sample = np.asarray(value)
                    if sample.shape != collected[name][0].shape:
                        raise ValueError(f"{name} changed shape between samples")
                    if sample.dtype != collected[name][0].dtype:
                        raise ValueError(f"{name} changed dtype between samples")
                    collected[name].append(sample)
                written += 1
            if written != sample_count:
                raise ValueError("record count does not match n_samples")
            arrays: dict[str, Array] = {
                **coordinate_arrays,
                **{name: np.stack(values) for name, values in collected.items()},
            }
            stored_metadata = {
                **metadata,
                "schema_version": cls.schema_version,
                "n_samples": sample_count,
                "array_keys": list(arrays),
            }
            return cls(arrays, stored_metadata)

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
            for name, value in coordinate_arrays.items():
                _zarr_create(group, name, value, None)
            array_keys = list(first)
            for name, value in first.items():
                _zarr_create(group, name, value, sample_count)
                _zarr_get(group, name)[0] = value
            written = 1
            for index, record in enumerate(iterator, start=1):
                if index >= sample_count:
                    raise ValueError("record count exceeds n_samples")
                if set(record) != set(first):
                    raise ValueError("dataset records changed fields between samples")
                for name, value in record.items():
                    sample = np.asarray(value)
                    target = _zarr_get(group, name)
                    if target.shape[1:] != sample.shape:
                        raise ValueError(f"{name} changed shape between samples")
                    if np.dtype(target.dtype) != sample.dtype:
                        raise ValueError(f"{name} changed dtype between samples")
                    target[index] = sample
                written += 1
            if written != sample_count:
                raise ValueError("record count does not match n_samples")
            stored_metadata = {
                **metadata,
                "schema_version": cls.schema_version,
                "n_samples": sample_count,
                "array_keys": [*coordinate_arrays, *array_keys],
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
        """Open and validate a schema-v4 Zarr store without loading samples.

        Selected array locations come from stored metadata rather than naming
        assumptions, so opening a compact store does not materialize its samples.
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
        arrays: dict[str, Array] = {}
        for name in keys:
            try:
                arrays[name] = _zarr_get(group, name)
            except KeyError as error:
                raise ValueError(
                    f"dataset array_keys references missing array {name!r}"
                ) from error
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
