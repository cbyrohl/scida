import dask
import h5py
import numpy as np
import pytest
import zarr

from scida import ArepoSimulation, ArepoSnapshot, load
from scida.config import get_config
from scida.discovertypes import CandidateStatus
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


@pytest.mark.integration
@pytest.mark.parametrize("extension", ["hdf5", "zarr"])
def test_different_chunksizes_of_same_file_compute_together(tmp_path, extension):
    """Arrays of one file loaded with different chunk sizes must not share tasks."""
    path = tmp_path / f"dataset.{extension}"
    values = np.arange(20)
    if extension == "hdf5":
        with h5py.File(path, "w") as source:
            source["values"] = values
    else:
        zarr.open_group(str(path), mode="w")["values"] = values

    a = load(path, units=False, chunksize=5).data["values"]
    b = load(path, units=False, chunksize=10).data["values"]

    assert a.chunks == ((5, 5, 5, 5),) and b.chunks == ((10, 10),)
    assert a.name != b.name
    head_a, head_b = dask.compute(a[:5], b[:10])
    np.testing.assert_array_equal(head_a, values[:5])
    np.testing.assert_array_equal(head_b, values[:10])
    np.testing.assert_array_equal((a + b).compute(), 2 * values)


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
@pytest.mark.parametrize(
    ("pattern", "numbers"),
    [
        ("snap_{}.hdf5", [9, 10]),
        ("snap_{:03d}_trimmed.hdf5", [42, 43]),
        ("snap_{}.0.hdf5", [9, 10]),
        ("snapdir_{}.hdf5", [9, 10]),
    ],
)
def test_load_series_of_standalone_arepo_snapshots(
    tmp_path, single_file_arepo_snapshot, pattern, numbers
):
    for i in numbers:
        single_file_arepo_snapshot.particles["PartType0"]["Masses"][:] = i
        single_file_arepo_snapshot.write(tmp_path / pattern.format(i))
    prefix = pattern.split("_", 1)[0]
    (tmp_path / f"{prefix}_008").touch()
    (tmp_path / f"{prefix}_045.hdf5").mkdir()
    (tmp_path / "snapdir_note.txt").touch()

    series = load(tmp_path, units=False)

    assert isinstance(series, ArepoSimulation)
    assert len(series) == 2
    assert isinstance(series.get_dataset(0), ArepoSnapshot)
    assert [
        series.get_dataset(i).data["PartType0"]["Masses"].compute().item()
        for i in range(len(series))
    ] == numbers


@pytest.mark.integration
def test_load_multipart_arepo_snapshot(
    tmp_path, single_file_arepo_snapshot, monkeypatch
):
    monkeypatch.setitem(get_config(), "nthreads", 1)
    snapshot = single_file_arepo_snapshot
    snapshot.header["NumFilesPerSnapshot"] = 2
    snapshot.header["NumPart_Total"] = 2 * np.asarray(
        snapshot.header["NumPart_ThisFile"]
    )
    for index in [0, 1]:
        snapshot.particles["PartType0"]["Masses"][:] = index + 1
        snapshot.write(tmp_path / f"snap_042.{index}.hdf5")

    dataset = load(tmp_path, units=False)

    assert isinstance(dataset, ArepoSnapshot)
    np.testing.assert_array_equal(dataset.data["PartType0"]["Masses"].compute(), [1, 2])


@pytest.mark.integration
def test_incomplete_numbered_snapshot_does_not_form_series(
    tmp_path, single_file_arepo_snapshot
):
    snapshot = single_file_arepo_snapshot
    snapshot.write(tmp_path / "snap_042.0.hdf5")
    snapshot.write(tmp_path / "snap_044.0.hdf5")
    snapshot.header["NumFilesPerSnapshot"] = 2
    snapshot.write(tmp_path / "snap_043.0.hdf5")

    assert ArepoSimulation.validate_path(tmp_path) == CandidateStatus.NO
    with pytest.raises(ValueError, match="Could not find any files with prefix"):
        ArepoSimulation(tmp_path)


@pytest.mark.integration
def test_explicit_arepo_series_loads_standalone_exports(
    tmp_path, single_file_arepo_snapshot
):
    snapshot = single_file_arepo_snapshot
    snapshot.header["NumFilesPerSnapshot"] = 2
    for index in [42, 43]:
        snapshot.write(tmp_path / f"snap_{index}_trimmed.hdf5")

    series = ArepoSimulation(tmp_path, units=False)

    assert len(series) == 2
    assert isinstance(series.get_dataset(0), ArepoSnapshot)


@pytest.mark.integration
def test_gizmo_series_pairs_each_optional_catalog_independently(tmp_path):
    (tmp_path / "gizmo_parameters.txt").touch()
    output = tmp_path / "output"
    output.mkdir()
    snapshot = DummyGadgetSnapshotFile()
    snapshot.header["GIZMO_version"] = 1
    for number in (0, 1):
        snapshot.write(output / f"snap_{number:03d}.hdf5")
    catalog_dir = tmp_path / "halo/rockstar_dm/catalog_hdf5"
    catalog_dir.mkdir(parents=True)
    for name, value in [("halo_001", 11), ("star_000", 20)]:
        with h5py.File(catalog_dir / f"{name}.hdf5", "w") as source:
            source["Mass"] = [value]

    series = load(tmp_path, units=False)
    for dataset, present, absent, expected in (
        (series[0], "rockstar_star", "rockstar_halo", 20),
        (series[1], "rockstar_halo", "rockstar_star", 11),
    ):
        mass = dataset.data[present]["Mass"].compute()
        np.testing.assert_array_equal(getattr(mass, "magnitude", mass), [expected])
        assert absent not in dataset.data
