from pathlib import Path

import dask
import dask.array as da
import numpy as np
import pytest
import zarr

from scida import load
from scida.interface import BaseDataset


@pytest.mark.unit
class TestSaveSafetyCheck:
    """Test that save() refuses to overwrite non-zarr directories."""

    def _make_dataset(self):
        """Create a minimal BaseDataset with empty data for testing save()."""
        from scida.fields import FieldContainer

        ds = BaseDataset.__new__(BaseDataset)
        ds.data = FieldContainer()
        ds.header = {}
        ds.config = {}
        ds.parameters = {}
        return ds

    def test_refuses_nonempty_nonzarr_dir(self, tmp_path):
        notzarr = tmp_path / "mydir"
        notzarr.mkdir()
        (notzarr / "important.txt").write_text("data")

        ds = self._make_dataset()
        with pytest.raises(ValueError, match="is not a zarr group"):
            ds.save(str(notzarr))

    def test_allows_empty_dir(self, tmp_path):
        emptydir = tmp_path / "emptydir"
        emptydir.mkdir()

        ds = self._make_dataset()
        ds.save(str(emptydir))
        # Should succeed and create a zarr group marker
        assert (emptydir / ".zgroup").exists()

    def test_allows_existing_zarr_group(self, tmp_path):
        zarrdir = tmp_path / "zarrdir"
        zarrdir.mkdir()
        (zarrdir / ".zgroup").write_text("{}")

        ds = self._make_dataset()
        ds.save(str(zarrdir))
        assert (zarrdir / ".zgroup").exists()

    def test_allows_existing_zarr_array(self, tmp_path):
        zarrdir = tmp_path / "zarrarray"
        zarrdir.mkdir()
        (zarrdir / ".zarray").write_text("{}")

        ds = self._make_dataset()
        ds.save(str(zarrdir))

    def test_overwrite_false_skips_check(self, tmp_path):
        notzarr = tmp_path / "mydir"
        notzarr.mkdir()
        (notzarr / "important.txt").write_text("data")

        ds = self._make_dataset()
        # overwrite=False should not trigger the safety check
        # (it may fail for other zarr-related reasons, but not our safety check)
        try:
            ds.save(str(notzarr), overwrite=False)
        except ValueError as e:
            if "is not a zarr group" in str(e):
                pytest.fail("Safety check incorrectly triggered when overwrite=False")

    def test_nonexistent_path_proceeds(self, tmp_path):
        newdir = tmp_path / "newzarr"

        ds = self._make_dataset()
        ds.save(str(newdir))
        assert (newdir / ".zgroup").exists()

    def test_preserves_nonempty_nonzarr_dir(self, tmp_path):
        """Verify the directory contents are NOT deleted when save is rejected."""
        notzarr = tmp_path / "mydir"
        notzarr.mkdir()
        (notzarr / "important.txt").write_text("data")

        ds = self._make_dataset()
        with pytest.raises(ValueError, match="is not a zarr group"):
            ds.save(str(notzarr))

        # The original file must still exist
        assert (notzarr / "important.txt").exists()
        assert (notzarr / "important.txt").read_text() == "data"


@pytest.mark.integration
@pytest.mark.parametrize("nested_source", [False, True])
@pytest.mark.parametrize("use_symlink", [False, True])
def test_refuses_to_save_over_source_zarr_store(tmp_path, use_symlink, nested_source):
    store = tmp_path / "source.zarr"
    root = zarr.open_group(str(store), mode="w")
    source = root.create_group("nested") if nested_source else root
    source["a/b"] = [1, 2, 3]
    source["a/c"] = [4, 5, 6]
    dataset = load(store / source.path, units=False)

    destination = store
    if use_symlink:
        destination = tmp_path / "link.zarr"
        destination.symlink_to(store, target_is_directory=True)

    with pytest.raises(ValueError, match="source Zarr store"):
        dataset.save(destination)

    np.testing.assert_array_equal(source["a/b"][:], [1, 2, 3])
    np.testing.assert_array_equal(source["a/c"][:], [4, 5, 6])


@pytest.mark.integration
@pytest.mark.parametrize("use_symlink", [False, True])
def test_refuses_to_overwrite_child_of_source_zarr_store(tmp_path, use_symlink):
    store = tmp_path / "source.zarr"
    source = zarr.open_group(str(store), mode="w")
    source["a/b"] = [1, 2, 3]
    source["a/c"] = [4, 5, 6]
    dataset = load(store, units=False)

    destination = store / "a"
    if use_symlink:
        destination = tmp_path / "link.zarr"
        destination.symlink_to(store / "a", target_is_directory=True)

    with pytest.raises(ValueError, match="inside the source Zarr store"):
        dataset.save(destination)

    np.testing.assert_array_equal(dataset.data["a"]["b"].compute(), [1, 2, 3])
    np.testing.assert_array_equal(dataset.data["a"]["c"].compute(), [4, 5, 6])


@pytest.mark.integration
@pytest.mark.parametrize(
    ("source_name", "destination_name", "overwrite"),
    [("nested", "", False), ("data-extra", "data", True), ("", "output", True)],
    ids=["ancestor-without-overwrite", "sibling-with-shared-prefix", "new-child"],
)
def test_save_preserves_source_when_destination_can_be_written(
    tmp_path, source_name, destination_name, overwrite
):
    store = tmp_path / "source.zarr"
    root = zarr.open_group(str(store), mode="w")
    source = root.create_group(source_name) if source_name else root
    source["a/c"] = [4, 5, 6]
    dataset = load(store / source_name, units=False)
    destination = store / destination_name

    dataset.save(destination, overwrite=overwrite)

    saved = zarr.open_group(str(destination), mode="r")
    np.testing.assert_array_equal(saved["a/c"][:], [4, 5, 6])
    np.testing.assert_array_equal(source["a/c"][:], [4, 5, 6])


@pytest.fixture
def saved_dataset(tmp_path):
    source = tmp_path / "source.zarr"
    root = zarr.open_group(str(source), mode="w")
    root["gas/mass"] = [2, 3]
    root["gas/speed"] = [7, 8]
    dataset = load(source, units=False)
    destination = tmp_path / "output.zarr"
    dataset.save(
        destination,
        fields={"original": {"speed": dataset.data["gas"]["speed"]}},
        extra_attrs={"version": "previous"},
    )
    return dataset, destination


def assert_previous_store(destination):
    previous = zarr.open_group(str(destination), mode="r")
    assert "gas" not in previous
    assert previous.attrs["version"] == "previous"
    np.testing.assert_array_equal(previous["original/speed"][:], [7, 8])


@pytest.mark.integration
@pytest.mark.parametrize(
    ("fields", "error"),
    [("invalid", ValueError), ({"gas": ["mass", "missing"]}, KeyError)],
    ids=["invalid-selector", "missing-field"],
)
def test_failed_selection_keeps_previous_store(saved_dataset, fields, error):
    dataset, destination = saved_dataset
    with pytest.raises(error):
        dataset.save(destination, fields=fields, extra_attrs={"version": "new"})
    assert_previous_store(destination)


@pytest.mark.integration
def test_failed_computation_keeps_previous_store(saved_dataset):
    dataset, destination = saved_dataset
    original_paths = set(destination.parent.iterdir())

    @dask.delayed
    def fail():
        raise RuntimeError("failed to compute replacement field")

    field = da.from_delayed(fail(), shape=(2,), dtype=np.int64)
    with dask.config.set(scheduler="synchronous"):
        with pytest.raises(RuntimeError, match="failed to compute replacement field"):
            dataset.save(destination, fields={"gas": {"mass": field}})
    assert_previous_store(destination)
    assert set(destination.parent.iterdir()) == original_paths


@pytest.mark.integration
def test_successful_overwrite_replaces_previous_store(saved_dataset):
    dataset, destination = saved_dataset
    dataset.save(
        destination,
        fields={
            "gas": ["mass"],
            "derived": {"double_mass": 2 * dataset.data["gas"]["mass"]},
        },
        extra_attrs={"version": "new"},
    )
    saved = zarr.open_group(str(destination), mode="r")
    assert "original" not in saved
    assert set(saved["gas"].array_keys()) == {"mass"}
    assert saved.attrs["version"] == "new"
    np.testing.assert_array_equal(saved["gas/mass"][:], [2, 3])
    np.testing.assert_array_equal(saved["derived/double_mass"][:], [4, 6])


@pytest.mark.integration
@pytest.mark.parametrize("fail_restore", [False, True], ids=["restore", "keep-backup"])
def test_failed_publication_preserves_previous_store(
    saved_dataset, monkeypatch, fail_restore
):
    dataset, destination = saved_dataset
    original_paths = set(destination.parent.iterdir())
    rename = Path.rename
    attempts = []

    def fail_publish(path, target):
        if target == destination:
            attempts.append(path)
            if fail_restore or len(attempts) == 1:
                raise OSError("simulated rename failure")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_publish)
    with pytest.raises(OSError) as error:
        dataset.save(destination, fields={"gas": ["mass"]})

    assert len(attempts) == 2
    if fail_restore:
        backup = attempts[1]
        assert str(backup) in str(error.value)
        assert_previous_store(backup)
    else:
        assert_previous_store(destination)
        assert set(destination.parent.iterdir()) == original_paths


@pytest.mark.integration
def test_overwrite_preserves_regular_file_and_symlink(saved_dataset, tmp_path):
    dataset, destination = saved_dataset
    plain_file = tmp_path / "file"
    plain_file.write_text("original")
    with pytest.raises(ValueError):
        dataset.save(plain_file)
    assert plain_file.read_text() == "original"

    link = tmp_path / "alias.zarr"
    link.symlink_to(destination, target_is_directory=True)
    with pytest.raises(OSError):
        dataset.save(link)
    assert link.is_symlink()
    assert_previous_store(destination)


@pytest.mark.integration
def test_overwrite_detects_destination_replaced_during_computation(saved_dataset):
    dataset, destination = saved_dataset
    original = destination.with_name("original.zarr")

    @dask.delayed
    def replace_destination():
        destination.rename(original)
        other = zarr.open_group(str(destination), mode="w")
        other["another_writer"] = [42]
        return np.array([1, 2])

    field = da.from_delayed(replace_destination(), shape=(2,), dtype=np.int64)
    with dask.config.set(scheduler="synchronous"):
        with pytest.raises(FileExistsError, match="Destination changed"):
            dataset.save(destination, fields={"gas": {"mass": field}})

    saved = zarr.open_group(str(destination), mode="r")
    np.testing.assert_array_equal(saved["another_writer"][:], [42])
    assert_previous_store(original)
