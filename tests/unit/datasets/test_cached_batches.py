import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

import dynaresp as dr
from dynaresp.datasets import generation


def settings(path):
    return {
        "output": path,
        "cache_key": "experiment-v1",
        "time": np.arange(6) / 100,
        "positions": [0],
        "cases": [{"mass": i + 1} for i in range(5)],
        "sensors": [dr.sensors.Accelerometer(position=0)],
        "system_builder": lambda case: dr.ShearBuilding([case["mass"]], [10]),
        "load_builder": lambda case: dr.loads.MatrixLoad([[1, 2, 0, 0, 0, 0]]),
        "record": [dr.Record.signal, dr.Record.case_parameter, dr.Record.time],
    }


def test_cache_persists_without_rebuilding_and_rejects_mismatches(
    tmp_path, monkeypatch
):
    args = settings(tmp_path / "cache.zarr")
    first = dr.generate_dataset(**args)

    def unexpected(*args, **kwargs):
        pytest.fail("A cache hit started simulation")

    monkeypatch.setattr(generation, "run_simulation", unexpected)
    reopened = dr.generate_dataset(**args, workers=2)
    assert type(reopened.signal).__module__.startswith("zarr")
    np.testing.assert_array_equal(reopened[1].signal, first[1].signal)
    for changed in (
        {"seed": 12},
        {"cases": [{"mass": 5}] * 5},
        {"positions": [1]},
        {"time": np.arange(6) / 200},
        {"record": [dr.Record.signal]},
        {"storage_dtype": np.float32},
        {"cache_key": "experiment-v2"},
        {"sensors": [dr.sensors.VelocitySensor(position=0)]},
    ):
        with pytest.raises(ValueError, match="cache mismatch"):
            dr.generate_dataset(**(args | changed))


def test_concurrent_cache_misses_generate_one_dataset(tmp_path):
    args = settings(tmp_path / "cache.zarr")
    seen = []

    def system(case):
        seen.append(case["mass"])
        return dr.ShearBuilding([case["mass"]], [10])

    args["system_builder"] = system
    with ThreadPoolExecutor(2) as pool:
        datasets = list(pool.map(lambda _: dr.generate_dataset(**args), range(2)))
    assert seen == [1, 2, 3, 4, 5]
    np.testing.assert_array_equal(datasets[0][0].signal, datasets[1][0].signal)


def test_failed_build_can_retry_and_older_stores_remain_readable(tmp_path):
    args = settings(tmp_path / "cache.zarr")
    fail = True

    def system(case):
        if fail and case["mass"] == 2:
            raise ValueError("failed in builder")
        return dr.ShearBuilding([case["mass"]], [10])

    args["system_builder"] = system
    with pytest.raises(RuntimeError, match="sample 1"):
        dr.generate_dataset(**args)
    assert not args["output"].exists()
    fail = False
    assert len(dr.generate_dataset(**args)) == 5
    old = args | {"output": tmp_path / "old.zarr"}
    dr.generate_dataset(**(old | {"cache_key": None}))
    with pytest.raises(ValueError, match="cache mismatch"):
        dr.generate_dataset(**old)
    assert len(dr.StructuralDataset.open(old["output"])) == 5


def test_batch_reads_only_requested_fields_and_rows(tmp_path, monkeypatch):
    dataset = dr.generate_dataset(**settings(tmp_path / "cache.zarr"))
    expected = dataset[3].signal
    # Track array selections after the store has been opened and validated.
    reads = []

    class Tracked:
        def __init__(self, path, array):
            self.path, self.array = path, array

        @property
        def oindex(self):
            return Tracked(self.path, self.array.oindex)

        def __getitem__(self, key):
            reads.append((self.path, key))
            return self.array[key]

        def __array__(self, *args, **kwargs):
            raise AssertionError("Materialized a complete sample array")

    for path in ("signal", "parameters/mass"):
        dataset._arrays[path] = Tracked(path, dataset._arrays[path])
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(as_tensor=np.asarray, float32=np.float32)
    )
    view = dataset.to_torch(targets="mass")
    assert view.__getitems__([]) == []
    items = view.__getitems__([-2, 0, 3])
    np.testing.assert_allclose(items[0][0], expected)
    assert [int(y) for x, y in items] == [4, 1, 4]
    assert reads == [("signal", [3, 0, 3]), ("parameters/mass", [3, 0, 3])]
    reads.clear()
    assert len(view.__getitems__([1, 2])) == 2
    assert reads == [("signal", slice(1, 3)), ("parameters/mass", slice(1, 3))]


@pytest.mark.parametrize("workers", [0, 2])
def test_pytorch_dataloader_reads_shuffled_and_partial_zarr_batches(tmp_path, workers):
    torch = pytest.importorskip("torch")
    dataset = dr.generate_dataset(**settings(tmp_path / "cache.zarr"))
    source = dr.StructuralDataset.open(tmp_path / "cache.zarr")
    loader = torch.utils.data.DataLoader(
        source.to_torch(targets="mass", extras=["time"]),
        batch_sampler=[[4, 1, 1], [2, 3], [0]],
        num_workers=workers,
        multiprocessing_context="spawn" if workers else None,
    )
    for batch, rows in zip(loader, [[4, 1, 1], [2, 3], [0]], strict=True):
        np.testing.assert_array_equal(batch["target"].numpy(), np.array(rows) + 1)
        np.testing.assert_allclose(
            batch["signal"].numpy(),
            np.stack([dataset[i].signal for i in rows]),
            rtol=1e-6,
        )
        assert batch["time"].shape == (len(rows), 6)
