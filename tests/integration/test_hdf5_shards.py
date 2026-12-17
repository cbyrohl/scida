import os
import pathlib
import re

import dask
import h5py
import numpy as np
import pytest

import scida
from scida.config import get_config
from scida.helpers_hdf5 import (
    SOURCE_SHARDS_PATH,
    VIRTUAL_SOURCES_PATH,
    create_mergedhdf5file,
)
from scida.io import load, load_metadata
from scida.io._base import InvalidCacheError
from scida.misc import CACHE_FORMAT_VERSION, return_hdf5cachepath


@pytest.fixture
def snapshot_shards(tmp_path, monkeypatch):
    monkeypatch.setitem(get_config(), "nthreads", 1)
    directory = tmp_path / "snapshot"
    directory.mkdir()
    first = directory / "snap_000.0.hdf5"
    second = directory / "snap_000.1.hdf5"
    for path, values in ((first, [1, 2, 3]), (second, [11, 12, 13])):
        with h5py.File(path, "w") as shard:
            shard["Masses"] = values
    return directory, first, second


@pytest.fixture
def shard_families(tmp_path, monkeypatch):
    monkeypatch.setitem(get_config(), "nthreads", 1)
    directory = tmp_path / "run.v2"
    directory.mkdir()
    for name, mass in [
        ("snap.v1.10.hdf5", 10),
        ("snap.v1.extra.0.hdf5", 99),
        ("snap.v1.2.hdf5", 2),
    ]:
        with h5py.File(directory / name, "w") as shard:
            shard["Masses"] = [mass]
    return directory


@pytest.mark.integration
def test_public_load_rejects_ambiguous_shard_families(shard_families):
    with pytest.raises(ValueError, match="More than one file prefix"):
        scida.load(shard_families, units=False)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({"fileprefix": "snap.v1"}, [2, 10]),
        ({"fileprefix": None}, [2, 10]),
        ({"choose_prefix": True}, [2, 10]),
        ({"fileprefix": "snap.v1.extra"}, [99]),
    ],
)
def test_load_selects_one_shard_family(shard_families, options, expected):
    fields, _, file, _ = load(shard_families, **options)
    with file:
        np.testing.assert_array_equal(fields["Masses"].compute(), expected)


@pytest.mark.integration
def test_cached_selection_does_not_override_other_modes(tmp_path, monkeypatch):
    monkeypatch.setitem(get_config(), "nthreads", 1)
    for name, mass in [("a.0.h5", 1), ("b.1.hdf5", 21), ("b.0.hdf5", 20)]:
        with h5py.File(tmp_path / name, "w") as shard:
            shard.attrs["family"] = name[0]
            shard["Masses"] = [mass]

    for options, family, masses in [
        ({"choose_prefix": True}, "b", [20, 21]),
        ({"fileprefix": None}, "a", [1]),
        ({"choose_prefix": True}, "b", [20, 21]),
    ]:
        fields, _, cache, _ = load(tmp_path, **options)
        with cache:
            np.testing.assert_array_equal(fields["Masses"].compute(), masses)
        assert load_metadata(tmp_path, **options)["/"]["family"] == family
    with pytest.raises(ValueError, match="More than one file prefix"):
        load(tmp_path)


@pytest.mark.integration
def test_same_stem_different_extensions_require_a_choice(tmp_path):
    for ext, mass in [("hdf5", 1), ("h5", 2)]:
        with h5py.File(tmp_path / f"snap.0.{ext}", "w") as shard:
            shard["Masses"] = [mass]
    with pytest.raises(ValueError, match="More than one file prefix"):
        load(tmp_path, fileprefix="snap")
    fields, _, cache, _ = load(tmp_path, choose_prefix=True)
    with cache:
        np.testing.assert_array_equal(fields["Masses"].compute(), [2])


@pytest.mark.integration
@pytest.mark.parametrize("options", [{}, {"fileprefix": "snap_000"}])
def test_shard_sidecars_do_not_form_another_family(snapshot_shards, options):
    directory, first, second = snapshot_shards
    (directory / (first.name + ".ewah")).write_bytes(b"index")
    (directory / "snap_000.txt").write_text("notes")
    (directory / "snap_000.0.txt").write_text("notes")
    fields, _, cache, _ = load(directory, **options)
    with cache:
        np.testing.assert_array_equal(fields["Masses"].compute(), [1, 2, 3, 11, 12, 13])


@pytest.mark.integration
def test_dotted_family_uses_its_adjacent_cache(shard_families):
    directory = shard_families
    adjacent = directory / "snap.v1.hdf5"
    sources = [directory / f"snap.v1.{index}.hdf5" for index in (2, 10)]
    create_mergedhdf5file(adjacent, sources, max_workers=1)
    fields, _, cache, _ = load(directory, choose_prefix=True)
    with cache:
        assert pathlib.Path(cache.filename) == adjacent
        np.testing.assert_array_equal(fields["Masses"].compute(), [2, 10])


@pytest.mark.integration
@pytest.mark.parametrize("adjacent", [False, True], ids=["managed", "adjacent"])
def test_rejects_cache_from_mixed_shard_families(shard_families, adjacent):
    directory = shard_families
    cache = (
        directory / "snap.v1.hdf5"
        if adjacent
        else return_hdf5cachepath(directory, fileprefix="")
    )
    sources = [directory / name for name in ("snap.v1.2.hdf5", "snap.v1.extra.0.hdf5")]
    create_mergedhdf5file(cache, sources, max_workers=1)
    with h5py.File(cache, "a") as file:
        file.attrs["_cachingcomplete"] = True
    if adjacent:
        with pytest.raises(InvalidCacheError, match="different shard family"):
            load(directory, fileprefix="snap.v1")
    else:
        with pytest.raises(ValueError, match="More than one file prefix"):
            load(directory)


@pytest.mark.integration
def test_managed_cache_recovers_from_previously_mixed_inputs(shard_families):
    directory = shard_families
    first = directory / "snap.v1.2.hdf5"
    other = directory / "snap.v1.extra.0.hdf5"
    for path in (first, directory / "snap.v1.10.hdf5"):
        with h5py.File(path, "a") as shard:
            shard.attrs["family"] = 1
    with h5py.File(other, "a") as shard:
        shard.attrs["family"] = 2
    cachepath = return_hdf5cachepath(directory, fileprefix="")
    create_mergedhdf5file(cachepath, [other, first], virtual=False, max_workers=1)
    with h5py.File(cachepath, "a") as cache:
        cache.attrs["_cachingcomplete"] = True
        cache.attrs["_cache_format_version"] = CACHE_FORMAT_VERSION
    other.unlink()

    assert load_metadata(directory)["/"]["family"] == 1
    fields, _, cache, _ = load(directory)
    with cache:
        np.testing.assert_array_equal(fields["Masses"].compute(), [2, 10])


@pytest.mark.integration
def test_ioload_virtual_cache_checks_missing_shards(snapshot_shards, monkeypatch):
    directory, first, missing_shard = snapshot_shards
    fields, _, cache_file, _ = load(directory, virtualcache=True)
    with cache_file:
        cache_path = pathlib.Path(cache_file.filename)
        assert cache_file["Masses"].is_virtual
        assert set(cache_file[VIRTUAL_SOURCES_PATH][:]) == {
            os.fsencode(first),
            os.fsencode(missing_shard),
        }
        np.testing.assert_array_equal(fields["Masses"].compute(), [1, 2, 3, 11, 12, 13])

    scans = []
    for method in ("listdir", "scandir"):
        scan = getattr(os, method)

        def count_scan(path=".", *, scan=scan):
            if not isinstance(path, int) and pathlib.Path(path) == directory:
                scans.append(path)
            return scan(path)

        monkeypatch.setattr(os, method, count_scan)

    fields, _, cache_file, _ = load(directory, virtualcache=True)
    with cache_file:
        np.testing.assert_array_equal(fields["Masses"].compute(), [1, 2, 3, 11, 12, 13])
    assert len(scans) == 1

    missing_shard.unlink()
    with pytest.raises(FileNotFoundError, match=re.escape(missing_shard.name)):
        load(directory, virtualcache=True)
    assert cache_path.is_file()


@pytest.mark.integration
@pytest.mark.parametrize("load_directory", [False, True], ids=["direct", "adjacent"])
def test_ioload_legacy_virtual_cache_checks_all_shards(snapshot_shards, load_directory):
    directory, first, second = snapshot_shards
    cache_path = directory / "snap_000.hdf5"
    with h5py.File(cache_path, "w", libver="latest") as cache:
        cache.create_group("_chunks")
        for shard, field in ((first, "Masses"), (second, "ParticleIDs")):
            layout = h5py.VirtualLayout(shape=(3,), dtype=np.int64)
            layout[:] = h5py.VirtualSource(shard.name, "Masses", shape=(3,))
            cache.create_virtual_dataset(field, layout)

    input_path = directory if load_directory else cache_path
    fields, _, cache_file, _ = load(input_path)
    with cache_file:
        np.testing.assert_array_equal(fields["ParticleIDs"].compute(), [11, 12, 13])

    second.unlink()
    with pytest.raises(FileNotFoundError, match=re.escape(second.name)):
        load(input_path)
    if load_directory:
        first.unlink()
        with pytest.raises(FileNotFoundError, match=re.escape(first.name)):
            load(input_path)


@pytest.mark.integration
def test_ioload_materialized_cache_does_not_need_original_shards(snapshot_shards):
    directory, first, second = snapshot_shards
    for path in (first, second):
        with h5py.File(path, "a") as shard:
            shard.create_group("Header").attrs["NumFilesPerSnapshot"] = 2
    _, _, cache_file, _ = load(directory, virtualcache=False)
    with cache_file:
        assert not cache_file["Masses"].is_virtual
    first.unlink()
    second.unlink()

    fields, _, cache_file, _ = load(directory, virtualcache=False)
    with cache_file:
        np.testing.assert_array_equal(fields["Masses"].compute(), [1, 2, 3, 11, 12, 13])


@pytest.mark.integration
def test_ioload_virtual_cache_can_use_copied_data_after_shard_removed(snapshot_shards):
    directory, first, second = snapshot_shards
    for path in (first, second):
        with h5py.File(path, "a") as shard:
            shard.create_group("Header").attrs["NumFilesPerSnapshot"] = 2
    with h5py.File(second, "a") as shard:
        del shard["Masses"]
        shard["ParticleIDs"] = [21, 22, 23]
    _, _, cache_file, _ = load(
        directory, virtualcache=True, nonvirtual_datasets=["ParticleIDs"]
    )
    with cache_file:
        assert cache_file["Masses"].is_virtual
        assert not cache_file["ParticleIDs"].is_virtual
    second.unlink()

    fields, _, cache_file, _ = load(directory)
    with cache_file:
        np.testing.assert_array_equal(fields["Masses"].compute(), [1, 2, 3])
        np.testing.assert_array_equal(fields["ParticleIDs"].compute(), [21, 22, 23])


@pytest.mark.integration
def test_ioload_refreshes_cache_for_new_shards_of_same_snapshot(snapshot_shards):
    directory, first, second = snapshot_shards
    # A shard with no virtual fields is still part of the original snapshot.
    with h5py.File(second, "a") as shard:
        del shard["Masses"]
        shard["ParticleIDs"] = [21, 22, 23]
    _, _, cache_file, _ = load(
        directory, virtualcache=True, nonvirtual_datasets=["ParticleIDs"]
    )
    with cache_file:
        cache_path = pathlib.Path(cache_file.filename)
        assert set(cache_file[SOURCE_SHARDS_PATH][:]) == {
            os.fsencode(path) for path in (first, second)
        }
        original_inode = cache_path.stat().st_ino

    for name in ("snap_999.0.hdf5", "snap_000.4.hdf5.bak"):
        with h5py.File(directory / name, "w") as shard:
            shard["Masses"] = [99]
    _, _, cache_file, _ = load(directory)
    with cache_file:
        assert pathlib.Path(cache_file.filename).stat().st_ino == original_inode

    third = directory / "snap_000.2.hdf5"
    with h5py.File(third, "w") as shard:
        shard["Masses"] = [31, 32, 33]
        shard["ParticleIDs"] = [41, 42, 43]
    fields, _, cache_file, _ = load(directory)
    with cache_file:
        assert cache_file["Masses"].is_virtual
        assert not cache_file["ParticleIDs"].is_virtual
        np.testing.assert_array_equal(fields["Masses"].compute(), [1, 2, 3, 31, 32, 33])
        np.testing.assert_array_equal(
            fields["ParticleIDs"].compute(), [21, 22, 23, 41, 42, 43]
        )


@pytest.mark.integration
def test_ioload_failed_refresh_keeps_previous_virtual_cache(
    snapshot_shards, monkeypatch
):
    directory, _, _ = snapshot_shards
    _, _, cache_file, _ = load(directory, virtualcache=True)
    with cache_file:
        cache_path = pathlib.Path(cache_file.filename)
    with h5py.File(directory / "snap_000.2.hdf5", "w") as shard:
        shard["Masses"] = [31, 32, 33]

    def fail_merge(path, *args, **kwargs):
        with h5py.File(path, "w") as incomplete:
            incomplete["Partial"] = [1]
        raise RuntimeError("interrupted cache build")

    monkeypatch.setattr("scida.io._base.create_mergedhdf5file", fail_merge)
    with pytest.raises(RuntimeError, match="interrupted cache build"):
        load(directory)
    assert list(cache_path.parent.iterdir()) == [cache_path]
    with h5py.File(cache_path, "r") as original:
        np.testing.assert_array_equal(original["Masses"][:], [1, 2, 3, 11, 12, 13])


@pytest.mark.integration
@pytest.mark.parametrize("direct", [False, True], ids=["directory", "cache_path"])
def test_ioload_refresh_keeps_open_readers_independent(snapshot_shards, direct):
    directory, _, _ = snapshot_shards
    _, _, cache, _ = load(directory, virtualcache=True)
    with cache:
        path = pathlib.Path(cache.filename) if direct else directory

    old_fields, _, old_file, _ = load(path)
    with old_file:
        with h5py.File(directory / "snap_000.2.hdf5", "w") as shard:
            shard["Masses"] = [31, 32, 33]
        if direct:
            # Only the directory loader triggers a refresh.
            _, _, refreshed, _ = load(directory)
            refreshed.close()
        new_fields, _, new_file, _ = load(path)
        with new_file:
            assert old_fields["Masses"].name != new_fields["Masses"].name
            old, new = dask.compute(old_fields["Masses"], new_fields["Masses"])
    np.testing.assert_array_equal(old, [1, 2, 3, 11, 12, 13])
    np.testing.assert_array_equal(new, [1, 2, 3, 11, 12, 13, 31, 32, 33])


@pytest.mark.integration
@pytest.mark.parametrize("legacy", [False, True])
def test_numbered_single_file_snapshot(tmp_path, legacy):
    snapshot = tmp_path / "snapshot.042.hdf5"
    with h5py.File(snapshot, "w") as shard:
        shard.create_group("Header").attrs["NumFilesPerSnapshot"] = 1
        shard["Masses"] = [42]
    if legacy:
        _write_legacy_cache(tmp_path / "snapshot.hdf5", [snapshot])
    fields, _, cache, _ = load(tmp_path)
    with cache:
        np.testing.assert_array_equal(fields["Masses"].compute(), [42])


@pytest.mark.integration
@pytest.mark.parametrize("remove_index", [1, 2], ids=["middle", "last"])
def test_ioload_rejects_missing_shards_declared_in_header(
    snapshot_shards, remove_index
):
    directory, first, second = snapshot_shards
    third = directory / "snap_000.2.hdf5"
    with h5py.File(third, "w") as shard:
        shard["Masses"] = [31, 32, 33]
    files = (first, second, third)
    for path in files:
        with h5py.File(path, "a") as shard:
            shard.create_group("Header").attrs["NumFilesPerSnapshot"] = 3
    files[remove_index].unlink()

    with pytest.raises(FileNotFoundError, match="header declares 3 shards.*found 2"):
        load(directory, virtualcache=True)


def _write_legacy_cache(cache_path, files, nonvirtual_datasets=None):
    create_mergedhdf5file(
        cache_path, files, max_workers=1, nonvirtual_datasets=nonvirtual_datasets
    )
    with h5py.File(cache_path, "a") as cache:
        cache.attrs["_cachingcomplete"] = True
        del cache[SOURCE_SHARDS_PATH]
        del cache[VIRTUAL_SOURCES_PATH]


@pytest.mark.integration
@pytest.mark.parametrize("cache_type", ["managed", "direct", "adjacent"])
def test_ioload_rejects_incomplete_legacy_cache(snapshot_shards, cache_type):
    directory, first, second = snapshot_shards
    with h5py.File(first, "a") as shard:
        shard.create_group("Header").attrs["NumFilesPerSnapshot"] = [2]
    second.unlink()
    if cache_type == "managed":
        cache_path = return_hdf5cachepath(directory, fileprefix="")
    else:
        cache_path = directory / "snap_000.hdf5"
    _write_legacy_cache(cache_path, [first])
    input_path = cache_path if cache_type == "direct" else directory

    with pytest.raises(FileNotFoundError, match="header declares 2 shards.*found 1"):
        load(input_path)


@pytest.mark.integration
def test_ioload_checks_legacy_cache_with_working_directory_relative_shard(
    snapshot_shards, tmp_path, monkeypatch
):
    _, first, second = snapshot_shards
    with h5py.File(first, "a") as shard:
        shard.create_group("Header").attrs["NumFilesPerSnapshot"] = 2
    second.unlink()
    monkeypatch.chdir(tmp_path)
    cache_dir = tmp_path / "legacy"
    cache_dir.mkdir()
    cache_path = cache_dir / "snap_000.hdf5"
    _write_legacy_cache(cache_path, [str(first.relative_to(tmp_path))])

    with pytest.raises(FileNotFoundError, match="header declares 2 shards.*found 1"):
        load(cache_path)


@pytest.mark.integration
@pytest.mark.parametrize("unexpected_index", ["00", "2"], ids=["duplicate", "gap"])
def test_ioload_rejects_invalid_legacy_shard_indices(snapshot_shards, unexpected_index):
    directory, first, second = snapshot_shards
    with h5py.File(first, "a") as shard:
        shard.create_group("Header").attrs["NumFilesPerSnapshot"] = 2
    second.rename(directory / f"snap_000.{unexpected_index}.hdf5")
    _write_legacy_cache(return_hdf5cachepath(directory, fileprefix=""), [first])

    with pytest.raises(FileNotFoundError, match="header declares 2 shards.*found 2"):
        load(directory)


@pytest.mark.integration
def test_ioload_rejects_conflicting_legacy_shard_counts(snapshot_shards):
    directory, first, second = snapshot_shards
    for path, declared in ((first, 2), (second, 3)):
        with h5py.File(path, "a") as shard:
            shard.create_group("Header").attrs["NumFilesPerSnapshot"] = declared
    _write_legacy_cache(return_hdf5cachepath(directory, fileprefix=""), [first, second])

    with pytest.raises(ValueError, match="Conflicting HDF5 snapshot shard counts"):
        load(directory)


@pytest.mark.integration
def test_ioload_validates_complete_legacy_cache_without_extra_io(
    snapshot_shards, monkeypatch
):
    directory, first, second = snapshot_shards
    for path in (first, second):
        with h5py.File(path, "a") as shard:
            shard.create_group("Header").attrs["NumFilesPerSnapshot"] = 2
    cache_path = return_hdf5cachepath(directory, fileprefix="")
    _write_legacy_cache(cache_path, [first, second])

    # Exercise legacy virtual mappings on a cache hit. Unversioned managed
    # caches intentionally trigger a rebuild before the mapping is read.
    with h5py.File(cache_path, "r+") as cache:
        cache.attrs["_cache_format_version"] = CACHE_FORMAT_VERSION

    scan, open_file = os.scandir, h5py.File
    scans, opens = [], []

    def track_scan(path):
        scans.append(pathlib.Path(path))
        return scan(path)

    def track_open(path, *args, **kwargs):
        opens.append(pathlib.Path(path))
        return open_file(path, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", track_scan)
    monkeypatch.setattr(h5py, "File", track_open)
    fields, _, cache_file, _ = load(directory)
    with cache_file:
        assert fields["Masses"].shape == (6,)
    assert scans == [directory]
    assert opens == [pathlib.Path(cache_path)]


@pytest.mark.integration
def test_ioload_refreshes_legacy_cache_after_declared_shards_arrive(snapshot_shards):
    directory, first, second = snapshot_shards
    with h5py.File(first, "a") as shard:
        shard.create_group("Header").attrs["NumFilesPerSnapshot"] = 2
    with h5py.File(second, "a") as shard:
        shard.create_group("Header").attrs["NumFilesPerSnapshot"] = 2
    _write_legacy_cache(return_hdf5cachepath(directory, fileprefix=""), [first])

    fields, _, cache_file, _ = load(directory)
    with cache_file:
        np.testing.assert_array_equal(fields["Masses"].compute(), [1, 2, 3, 11, 12, 13])


@pytest.mark.integration
@pytest.mark.parametrize("load_directory", [False, True], ids=["direct", "adjacent"])
@pytest.mark.parametrize("copied_field", [False, True], ids=["virtual", "mixed"])
def test_ioload_rejects_stale_caller_supplied_legacy_cache(
    snapshot_shards, load_directory, copied_field
):
    directory, first, second = snapshot_shards
    for path, ids in ((first, [4, 5, 6]), (second, [14, 15, 16])):
        with h5py.File(path, "a") as shard:
            shard.create_group("Header").attrs["NumFilesPerSnapshot"] = 2
            if copied_field:
                shard["ParticleIDs"] = ids
                if path == second:
                    del shard["Masses"]
    cache_path = directory / "snap_000.hdf5"
    copied = ["ParticleIDs"] if copied_field else None
    _write_legacy_cache(cache_path, [first], nonvirtual_datasets=copied)
    input_path = directory if load_directory else cache_path
    stale_bytes = cache_path.read_bytes()

    with pytest.raises(InvalidCacheError, match="Stale legacy HDF5 cache"):
        load(input_path)
    assert cache_path.read_bytes() == stale_bytes

    _write_legacy_cache(cache_path, [first, second], nonvirtual_datasets=copied)
    fields, _, cache_file, _ = load(input_path)
    with cache_file:
        if copied_field:
            np.testing.assert_array_equal(fields["Masses"].compute(), [1, 2, 3])
            np.testing.assert_array_equal(
                fields["ParticleIDs"].compute(), [4, 5, 6, 14, 15, 16]
            )
        else:
            np.testing.assert_array_equal(
                fields["Masses"].compute(), [1, 2, 3, 11, 12, 13]
            )
