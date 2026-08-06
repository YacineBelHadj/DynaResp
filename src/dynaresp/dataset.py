"""Generated study datasets and their portable NPZ representation."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def _float_array(values: ArrayLike, name: str) -> FloatArray:
    array = np.asarray(values, dtype=np.float64).copy()
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite values")
    return array


def _optional_float_array(values: ArrayLike | None, name: str) -> FloatArray | None:
    return None if values is None else _float_array(values, name)


class Dataset:
    """Sampled inputs, measurements, model state, and complete response histories."""

    schema_version = 2

    def __init__(
        self,
        *,
        time_dimension: ArrayLike,
        measurements: ArrayLike,
        eov: Mapping[str, ArrayLike],
        sensor_quantities: Sequence[str],
        sensor_locations: ArrayLike,
        natural_frequencies: ArrayLike | None = None,
        mode_shapes: ArrayLike | None = None,
        mode_shape_positions: ArrayLike | None = None,
        force: ArrayLike | None = None,
        displacement: ArrayLike | None = None,
        velocity: ArrayLike | None = None,
        acceleration: ArrayLike | None = None,
        mass: ArrayLike | None = None,
        damping: ArrayLike | None = None,
        stiffness: ArrayLike | None = None,
        model_types: Sequence[str] = (),
        metadata: Mapping[str, object] | None = None,
    ) -> None:
        self.time_dimension = _float_array(time_dimension, "time_dimension")
        self.measurements = _float_array(measurements, "measurements")
        self.eov = {
            name: _float_array(values, f"eov[{name!r}]") for name, values in eov.items()
        }
        self.sensor_quantities = tuple(sensor_quantities)
        self.sensor_locations = _float_array(sensor_locations, "sensor_locations")
        self.natural_frequencies = _optional_float_array(
            natural_frequencies,
            "natural_frequencies",
        )
        self.mode_shapes = _optional_float_array(mode_shapes, "mode_shapes")
        self.mode_shape_positions = _optional_float_array(
            mode_shape_positions,
            "mode_shape_positions",
        )
        self.force = _optional_float_array(force, "force")
        self.displacement = _optional_float_array(displacement, "displacement")
        self.velocity = _optional_float_array(velocity, "velocity")
        self.acceleration = _optional_float_array(acceleration, "acceleration")
        self.mass = _optional_float_array(mass, "mass")
        self.damping = _optional_float_array(damping, "damping")
        self.stiffness = _optional_float_array(stiffness, "stiffness")
        self.model_types = tuple(model_types)
        self.metadata = deepcopy(dict(metadata or {}))

        self._validate()

    def _validate(self) -> None:
        if self.time_dimension.ndim != 1 or self.time_dimension.size < 2:
            raise ValueError("time_dimension must be one-dimensional with two values")
        if np.any(np.diff(self.time_dimension) <= 0.0):
            raise ValueError("time_dimension must be strictly increasing")
        if self.measurements.ndim != 3:
            raise ValueError("measurements must have shape (samples, sensors, time)")

        samples, sensors, time_values = self.measurements.shape
        if time_values != self.time_dimension.size:
            raise ValueError("measurements must match time_dimension")
        if len(self.sensor_quantities) != sensors:
            raise ValueError("sensor_quantities must match the sensor dimension")
        if self.sensor_locations.shape != (sensors,):
            raise ValueError("sensor_locations must match the sensor dimension")
        if any(
            not isinstance(quantity, str) or not quantity
            for quantity in self.sensor_quantities
        ):
            raise ValueError("sensor_quantities must contain non-empty strings")

        for name, values in self.eov.items():
            if not isinstance(name, str) or not name:
                raise ValueError("eov names must be non-empty strings")
            if values.shape != (samples,):
                raise ValueError(f"eov[{name!r}] must contain one value per sample")

        if self.natural_frequencies is not None and (
            self.natural_frequencies.ndim != 2
            or self.natural_frequencies.shape[0] != samples
        ):
            raise ValueError("natural_frequencies must have shape (samples, modes)")

        if self.mode_shapes is not None:
            if self.mode_shapes.ndim != 3 or self.mode_shapes.shape[0] != samples:
                raise ValueError(
                    "mode_shapes must have shape (samples, modes, positions)"
                )
            if self.mode_shape_positions is None:
                raise ValueError("mode_shape_positions are required with mode_shapes")
            if self.mode_shape_positions.shape != (self.mode_shapes.shape[2],):
                raise ValueError("mode_shape_positions must match mode_shapes")
        elif self.mode_shape_positions is not None:
            raise ValueError("mode_shapes are required with mode_shape_positions")

        histories = (
            self.force,
            self.displacement,
            self.velocity,
            self.acceleration,
        )
        if any(history is not None for history in histories):
            if not all(history is not None for history in histories):
                raise ValueError(
                    "complete response recording requires all four histories"
                )
            history_shapes = {
                history.shape for history in histories if history is not None
            }
            if len(history_shapes) != 1:
                raise ValueError("response histories must have identical shapes")
            history_shape = next(iter(history_shapes))
            if (
                len(history_shape) != 3
                or history_shape[0] != samples
                or history_shape[2] != self.time_dimension.size
            ):
                raise ValueError(
                    "response histories must have shape (samples, dof, time)"
                )

        matrices = (self.mass, self.damping, self.stiffness)
        if any(matrix is not None for matrix in matrices):
            if not all(matrix is not None for matrix in matrices):
                raise ValueError(
                    "model recording requires mass, damping, and stiffness"
                )
            matrix_shapes = {matrix.shape for matrix in matrices if matrix is not None}
            if len(matrix_shapes) != 1:
                raise ValueError("model matrices must have identical shapes")
            matrix_shape = next(iter(matrix_shapes))
            if (
                len(matrix_shape) != 3
                or matrix_shape[0] != samples
                or matrix_shape[1] != matrix_shape[2]
            ):
                raise ValueError("model matrices must have shape (samples, dof, dof)")
            if self.force is not None and matrix_shape[1] != self.force.shape[1]:
                raise ValueError(
                    "model matrices and response histories must share DOFs"
                )

        if self.model_types and len(self.model_types) != samples:
            raise ValueError("model_types must contain one value per sample")
        if any(not model_type for model_type in self.model_types):
            raise ValueError("model_types must contain non-empty strings")

        try:
            json.dumps(self.metadata, sort_keys=True)
        except (TypeError, ValueError) as error:
            raise ValueError("metadata must be JSON serializable") from error

    def __len__(self) -> int:
        """Return the number of generated samples."""
        return int(self.measurements.shape[0])

    @staticmethod
    def _stored_optional(values: FloatArray | None) -> FloatArray:
        return (
            np.empty(0, dtype=np.float64)
            if values is None
            else np.asarray(values, dtype=np.float64)
        )

    def save(self, path: str | Path) -> None:
        """Save all recorded data as one compressed, pickle-free NPZ file."""
        eov_names = tuple(self.eov)
        eov_values = (
            np.column_stack([self.eov[name] for name in eov_names])
            if eov_names
            else np.empty((len(self), 0), dtype=np.float64)
        )

        np.savez_compressed(
            path,
            schema_version=np.asarray(self.schema_version),
            time_dimension=self.time_dimension,
            measurements=self.measurements,
            eov_names=np.asarray(eov_names, dtype=np.str_),
            eov_values=eov_values,
            sensor_quantities=np.asarray(self.sensor_quantities, dtype=np.str_),
            sensor_locations=self.sensor_locations,
            model_types=np.asarray(self.model_types, dtype=np.str_),
            metadata_json=np.asarray(json.dumps(self.metadata, sort_keys=True)),
            has_natural_frequencies=np.asarray(self.natural_frequencies is not None),
            natural_frequencies=self._stored_optional(self.natural_frequencies),
            has_mode_shapes=np.asarray(self.mode_shapes is not None),
            mode_shapes=self._stored_optional(self.mode_shapes),
            has_mode_shape_positions=np.asarray(self.mode_shape_positions is not None),
            mode_shape_positions=self._stored_optional(self.mode_shape_positions),
            has_force=np.asarray(self.force is not None),
            force=self._stored_optional(self.force),
            has_displacement=np.asarray(self.displacement is not None),
            displacement=self._stored_optional(self.displacement),
            has_velocity=np.asarray(self.velocity is not None),
            velocity=self._stored_optional(self.velocity),
            has_acceleration=np.asarray(self.acceleration is not None),
            acceleration=self._stored_optional(self.acceleration),
            has_mass=np.asarray(self.mass is not None),
            mass=self._stored_optional(self.mass),
            has_damping=np.asarray(self.damping is not None),
            damping=self._stored_optional(self.damping),
            has_stiffness=np.asarray(self.stiffness is not None),
            stiffness=self._stored_optional(self.stiffness),
        )

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Load schema version 1 or 2, rejecting unknown future formats."""
        with np.load(path, allow_pickle=False) as saved:
            version = int(saved["schema_version"].item())
            if version not in {1, cls.schema_version}:
                raise ValueError(f"unsupported dataset schema version: {version}")

            eov_names = tuple(str(name) for name in saved["eov_names"])
            eov_values = np.asarray(saved["eov_values"], dtype=np.float64)
            eov = {
                name: eov_values[:, column].copy()
                for column, name in enumerate(eov_names)
            }

            def load_optional(name: str) -> FloatArray | None:
                return (
                    np.asarray(saved[name], dtype=np.float64)
                    if bool(saved[f"has_{name}"].item())
                    else None
                )

            natural_frequencies = load_optional("natural_frequencies")
            mode_shapes = load_optional("mode_shapes")
            mode_shape_positions = load_optional("mode_shape_positions")

            if version == 1:
                return cls(
                    time_dimension=saved["time_dimension"],
                    measurements=saved["measurements"],
                    eov=eov,
                    sensor_quantities=tuple(
                        str(quantity) for quantity in saved["sensor_quantities"]
                    ),
                    sensor_locations=saved["sensor_locations"],
                    natural_frequencies=natural_frequencies,
                    mode_shapes=mode_shapes,
                    mode_shape_positions=mode_shape_positions,
                )

            raw_metadata = json.loads(str(saved["metadata_json"].item()))
            if not isinstance(raw_metadata, dict):
                raise TypeError("dataset metadata must be a JSON object")

            return cls(
                time_dimension=saved["time_dimension"],
                measurements=saved["measurements"],
                eov=eov,
                sensor_quantities=tuple(
                    str(quantity) for quantity in saved["sensor_quantities"]
                ),
                sensor_locations=saved["sensor_locations"],
                natural_frequencies=natural_frequencies,
                mode_shapes=mode_shapes,
                mode_shape_positions=mode_shape_positions,
                force=load_optional("force"),
                displacement=load_optional("displacement"),
                velocity=load_optional("velocity"),
                acceleration=load_optional("acceleration"),
                mass=load_optional("mass"),
                damping=load_optional("damping"),
                stiffness=load_optional("stiffness"),
                model_types=tuple(str(value) for value in saved["model_types"]),
                metadata=raw_metadata,
            )
