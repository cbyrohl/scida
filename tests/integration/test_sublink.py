import h5py
import numpy as np
import pytest

from scida import load
from tests.helpers import DummyTNGFile

pytestmark = pytest.mark.integration


@pytest.fixture
def sublink_series(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    for number in [98, 99]:
        snapshot = DummyTNGFile()
        snapshot.header["NumFilesPerSnapshot"] = 1
        snapshot.write(output / f"snap_{number:03d}.hdf5")

    offsets = tmp_path / "postprocessing" / "offsets"
    offsets.mkdir(parents=True)
    with h5py.File(offsets / "offsets_099.hdf5", "w") as f:
        # The first catalog subhalo begins exactly at the second shard.
        f["FileOffsets/SubLink"] = [0, 300]
        f["Subhalo/SubLink/RowNum"] = [300, -1]
        f["Subhalo/SubLink/SubhaloID"] = [1000, -1]
        f["Subhalo/SubLink/LastProgenitorID"] = [1002, -1]

    trees = tmp_path / "postprocessing" / "trees" / "SubLink"
    trees.mkdir(parents=True)
    with h5py.File(trees / "tree_extended.1.hdf5", "w") as f:
        f["SubhaloID"] = [1000, 1001, 1002, 9000]
        f["MainLeafProgenitorID"] = [1001, 1001, 1002, 9000]
        f["Position"] = np.arange(12).reshape(4, 3)

    return load(tmp_path)


def test_sublink_tree(sublink_series):
    series = sublink_series
    full = series.get_sublink_tree(99, 0)
    assert set(full) == {"SubhaloID", "MainLeafProgenitorID", "Position"}
    np.testing.assert_array_equal(full["SubhaloID"], [1000, 1001, 1002])
    branch = series.get_sublink_tree(99, 0, "Position", main_branch=True)
    assert set(branch) == {"Position"}
    np.testing.assert_array_equal(branch["Position"], np.arange(6).reshape(2, 3))
    with pytest.raises(KeyError, match="No SubLink entry"):
        series.get_sublink_tree(99, 1)
    with pytest.raises(ValueError, match="nonnegative"):
        series.get_sublink_tree(99, -1)
    with pytest.raises(KeyError, match="UnknownField"):
        series.get_sublink_tree(99, 0, ["UnknownField"])


def test_missing_sublink_shard(sublink_series, tmp_path):
    shard = tmp_path / "postprocessing/trees/SubLink/tree_extended.1.hdf5"
    shard.unlink()
    with pytest.raises(FileNotFoundError, match="tree_extended"):
        sublink_series.get_sublink_tree(99, 0)


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("RowNum", 301, "offsets disagree"),
        ("RowNum", 304, "offsets disagree"),
        ("LastProgenitorID", 999, "Invalid SubLink progenitor range"),
        ("LastProgenitorID", 1003, "Invalid SubLink progenitor range"),
        ("LastProgenitorID", 1004, "Invalid SubLink progenitor range"),
    ],
)
def test_invalid_sublink_offsets(sublink_series, tmp_path, field, value, error):
    with h5py.File(tmp_path / "postprocessing/offsets/offsets_099.hdf5", "r+") as f:
        f[f"Subhalo/SubLink/{field}"][0] = value
    with pytest.raises(ValueError, match=error):
        sublink_series.get_sublink_tree(99, 0)


def test_invalid_main_branch(sublink_series, tmp_path):
    shard = tmp_path / "postprocessing/trees/SubLink/tree_extended.1.hdf5"
    with h5py.File(shard, "r+") as f:
        f["SubhaloID"][3] = 1003
        f["MainLeafProgenitorID"][0] = 1003
    with pytest.raises(ValueError, match="Invalid SubLink progenitor range"):
        sublink_series.get_sublink_tree(99, 0, main_branch=True)
