import io

import numpy as np
import pytest

from dynaresp import Dataset


def test_dataset_save_and_load_npz(tmp_path) -> None:
    dataset = Dataset(
        time_dimension=np.array([0.0, 0.1, 0.2]),
        measurements=np.arange(12, dtype=np.float64).reshape(2, 2, 3),
        eov={
            "temperature": np.array([15.0, 25.0]),
            "speed": np.array([10.0, 12.0]),
        },
        sensor_quantities=("acc", "dis"),
        sensor_locations=np.array([0.0, 1.0]),
        natural_frequencies=np.array([[1.0, 2.0], [1.1, 2.1]]),
        mode_shapes=np.arange(16, dtype=np.float64).reshape(2, 2, 4),
        mode_shape_positions=np.linspace(0.0, 3.0, 4),
        force=np.arange(12, dtype=np.float64).reshape(2, 2, 3),
        displacement=np.arange(12, dtype=np.float64).reshape(2, 2, 3),
        velocity=np.arange(12, dtype=np.float64).reshape(2, 2, 3),
        acceleration=np.arange(12, dtype=np.float64).reshape(2, 2, 3),
        mass=np.arange(8, dtype=np.float64).reshape(2, 2, 2),
        damping=np.arange(8, dtype=np.float64).reshape(2, 2, 2),
        stiffness=np.arange(8, dtype=np.float64).reshape(2, 2, 2),
        model_types=("MDOF", "MDOF"),
        metadata={"seed": 42, "purpose": "round trip"},
    )
    path = tmp_path / "study.npz"

    dataset.save(path)
    loaded = Dataset.load(path)

    np.testing.assert_array_equal(loaded.time_dimension, dataset.time_dimension)
    np.testing.assert_array_equal(loaded.measurements, dataset.measurements)
    np.testing.assert_array_equal(loaded.eov["temperature"], [15.0, 25.0])
    np.testing.assert_array_equal(loaded.eov["speed"], [10.0, 12.0])
    assert loaded.sensor_quantities == ("acc", "dis")
    np.testing.assert_array_equal(loaded.sensor_locations, [0.0, 1.0])
    np.testing.assert_array_equal(
        loaded.natural_frequencies,
        dataset.natural_frequencies,
    )
    np.testing.assert_array_equal(loaded.mode_shapes, dataset.mode_shapes)
    np.testing.assert_array_equal(
        loaded.mode_shape_positions,
        dataset.mode_shape_positions,
    )
    np.testing.assert_array_equal(loaded.force, dataset.force)
    np.testing.assert_array_equal(loaded.displacement, dataset.displacement)
    np.testing.assert_array_equal(loaded.velocity, dataset.velocity)
    np.testing.assert_array_equal(loaded.acceleration, dataset.acceleration)
    np.testing.assert_array_equal(loaded.mass, dataset.mass)
    np.testing.assert_array_equal(loaded.damping, dataset.damping)
    np.testing.assert_array_equal(loaded.stiffness, dataset.stiffness)
    assert loaded.model_types == ("MDOF", "MDOF")
    assert loaded.metadata == {"purpose": "round trip", "seed": 42}


def test_dataset_rejects_unknown_schema_versions() -> None:
    dataset = Dataset(
        time_dimension=np.array([0.0, 0.1]),
        measurements=np.zeros((1, 0, 2)),
        eov={},
        sensor_quantities=(),
        sensor_locations=np.array([]),
    )
    current = io.BytesIO()
    dataset.save(current)
    current.seek(0)
    with np.load(current, allow_pickle=False) as saved:
        payload = {name: saved[name].copy() for name in saved.files}
    payload["schema_version"] = np.asarray(999)
    future = io.BytesIO()
    np.savez_compressed(future, **payload)
    future.seek(0)

    with pytest.raises(ValueError, match="unsupported"):
        Dataset.load(future)


def test_dataset_loads_the_original_schema() -> None:
    legacy = io.BytesIO()
    np.savez_compressed(
        legacy,
        schema_version=np.asarray(1),
        time_dimension=np.array([0.0, 0.1]),
        measurements=np.zeros((1, 0, 2)),
        eov_names=np.asarray(["temperature"], dtype=np.str_),
        eov_values=np.asarray([[20.0]]),
        sensor_quantities=np.asarray([], dtype=np.str_),
        sensor_locations=np.asarray([], dtype=np.float64),
        has_natural_frequencies=np.asarray(False),
        natural_frequencies=np.asarray([], dtype=np.float64),
        has_mode_shapes=np.asarray(False),
        mode_shapes=np.asarray([], dtype=np.float64),
        has_mode_shape_positions=np.asarray(False),
        mode_shape_positions=np.asarray([], dtype=np.float64),
    )
    legacy.seek(0)

    loaded = Dataset.load(legacy)

    np.testing.assert_array_equal(loaded.eov["temperature"], [20.0])
    assert loaded.force is None
    assert loaded.metadata == {}


def _valid_dataset_arguments() -> dict[str, object]:
    return {
        "time_dimension": np.array([0.0, 0.1]),
        "measurements": np.zeros((1, 1, 2)),
        "eov": {"temperature": np.array([20.0])},
        "sensor_quantities": ("acc",),
        "sensor_locations": np.array([0.0]),
    }


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"time_dimension": [0.0]}, "two values"),
        ({"time_dimension": [0.1, 0.0]}, "strictly increasing"),
        ({"measurements": np.zeros((1, 2))}, "measurements must have shape"),
        ({"measurements": np.zeros((1, 1, 3))}, "match time_dimension"),
        ({"sensor_quantities": ()}, "sensor_quantities"),
        ({"sensor_locations": []}, "sensor_locations"),
        ({"sensor_quantities": ("",)}, "non-empty strings"),
        ({"eov": {"": [1.0]}}, "eov names"),
        ({"eov": {"temperature": [1.0, 2.0]}}, "one value per sample"),
        ({"natural_frequencies": [1.0]}, "natural_frequencies"),
        (
            {"mode_shapes": np.zeros((1, 1)), "mode_shape_positions": [0.0]},
            "mode_shapes must have shape",
        ),
        ({"mode_shapes": np.zeros((1, 1, 1))}, "positions are required"),
        (
            {
                "mode_shapes": np.zeros((1, 1, 1)),
                "mode_shape_positions": [0.0, 1.0],
            },
            "positions must match",
        ),
        ({"mode_shape_positions": [0.0]}, "mode_shapes are required"),
        ({"force": np.zeros((1, 1, 2))}, "all four histories"),
        (
            {
                "force": np.zeros((1, 1, 2)),
                "displacement": np.zeros((1, 1, 2)),
                "velocity": np.zeros((1, 1, 3)),
                "acceleration": np.zeros((1, 1, 2)),
            },
            "identical shapes",
        ),
        (
            {
                "force": np.zeros((1, 2)),
                "displacement": np.zeros((1, 2)),
                "velocity": np.zeros((1, 2)),
                "acceleration": np.zeros((1, 2)),
            },
            "samples, dof, time",
        ),
        ({"mass": np.zeros((1, 1, 1))}, "mass, damping, and stiffness"),
        (
            {
                "mass": np.zeros((1, 1, 1)),
                "damping": np.zeros((1, 2, 2)),
                "stiffness": np.zeros((1, 1, 1)),
            },
            "identical shapes",
        ),
        (
            {
                "mass": np.zeros((1, 1, 2)),
                "damping": np.zeros((1, 1, 2)),
                "stiffness": np.zeros((1, 1, 2)),
            },
            "samples, dof, dof",
        ),
        (
            {
                "force": np.zeros((1, 1, 2)),
                "displacement": np.zeros((1, 1, 2)),
                "velocity": np.zeros((1, 1, 2)),
                "acceleration": np.zeros((1, 1, 2)),
                "mass": np.zeros((1, 2, 2)),
                "damping": np.zeros((1, 2, 2)),
                "stiffness": np.zeros((1, 2, 2)),
            },
            "share DOFs",
        ),
        ({"model_types": ("MDOF", "MDOF")}, "one value per sample"),
        ({"model_types": ("",)}, "non-empty strings"),
        ({"metadata": {"invalid": object()}}, "JSON serializable"),
        ({"measurements": np.full((1, 1, 2), np.nan)}, "finite values"),
    ],
)
def test_dataset_validates_record_shapes(
    overrides: dict[str, object],
    message: str,
) -> None:
    arguments = _valid_dataset_arguments()
    arguments.update(overrides)

    with pytest.raises(ValueError, match=message):
        Dataset(**arguments)
