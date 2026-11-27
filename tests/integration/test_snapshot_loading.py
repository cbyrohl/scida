import h5py
import numpy as np
import pytest
import zarr

from scida import ArepoSimulation, ArepoSnapshot, load
from scida.config import get_config
from tests.helpers import DummyGadgetSnapshotFile


@pytest.mark.integration
@pytest.mark.parametrize("extension", ["hdf5", "zarr"])
def test_load_honors_chunksize(tmp_path, extension):
    path = tmp_path / f"dataset.{extension}"
    values = np.arange(20)
    if extension == "hdf5":
        with h5py.File(path, "w") as source:
            source["values"] = values
    else:
        zarr.open_group(str(path), mode="w")["values"] = values

    dataset = load(path, units=False, chunksize=5)

    assert dataset.data["values"].chunks == ((5, 5, 5, 5),)
    np.testing.assert_array_equal(dataset.data["values"].compute(), values)


@pytest.fixture
def single_file_arepo_snapshot():
    snapshot = DummyGadgetSnapshotFile()
    snapshot.header["Git_commit"] = b"dummy"
    snapshot.header["NumFilesPerSnapshot"] = 1
    return snapshot


@pytest.mark.integration
def test_load_one_shard_arepo_snapshot(
    tmp_path, single_file_arepo_snapshot, monkeypatch
):
    monkeypatch.setitem(get_config(), "nthreads", 1)
    path = tmp_path / "snapdir_042"
    path.mkdir()
    single_file_arepo_snapshot.write(path / "snap_042.0.hdf5")

    dataset = load(path, units=False)

    assert isinstance(dataset, ArepoSnapshot)
    assert dataset.data["PartType0"]["Coordinates"].shape == (1, 3)


@pytest.mark.integration
def test_load_series_of_standalone_arepo_snapshots(
    tmp_path, single_file_arepo_snapshot
):
    for i in [42, 43]:
        single_file_arepo_snapshot.write(tmp_path / f"snap_{i:03d}.hdf5")

    series = load(tmp_path, units=False)

    assert isinstance(series, ArepoSimulation)
    assert len(series) == 2
    assert isinstance(series.get_dataset(0), ArepoSnapshot)
