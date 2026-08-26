from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import ArrayLike

from dynaresp.axes import validate_positions, validate_time
from dynaresp.types import FloatArray


def test_axes_are_validated_copies() -> None:
    time = np.asarray([0.0, 0.1, 0.2])
    positions = np.asarray([0.0, 1.0])

    validated_time = validate_time(time)
    validated_positions = validate_positions(positions)
    time[:] = -1.0
    positions[:] = -1.0

    np.testing.assert_array_equal(validated_time, [0.0, 0.1, 0.2])
    np.testing.assert_array_equal(validated_positions, [0.0, 1.0])


def test_float32_time_axis_tolerates_storage_quantization() -> None:
    source = np.arange(5_000, dtype=np.float64) / 200.0
    stored = source.astype(np.float32)

    np.testing.assert_allclose(validate_time(stored), source, atol=2.0e-6)

    stored[2_500] += np.float32(0.001)
    with pytest.raises(ValueError, match="equally spaced"):
        validate_time(stored)


@pytest.mark.parametrize(
    "validator, values",
    [
        (validate_time, [0.0, 0.1, 0.3]),
        (validate_positions, [0.0, 0.0]),
    ],
)
def test_axes_reject_invalid_spacing(
    validator: Callable[[ArrayLike], FloatArray],
    values: list[float],
) -> None:
    with pytest.raises(ValueError):
        validator(values)
