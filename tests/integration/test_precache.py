"""Tests for cache versioning, pre-cache lookup, and deploy utilities."""

import json
import os
import pathlib
import shutil

import h5py
import numpy as np
import pytest

from scida.config import get_config
from scida.helpers_misc import hash_path
from scida.interface import Dataset
from scida.io._base import ChunkedHDF5Loader, InvalidCacheError
from scida.misc import CACHE_FORMAT_VERSION, find_precached_file, return_hdf5cachepath
from tests.helpers import DummyGadgetSnapshotFile

pytestmark = pytest.mark.integration

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_chunked_snapshot(directory, nchunks=2):
    """Create a multi-chunk Gadget snapshot directory and return the dir path."""
    d = pathlib.Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    dummy = DummyGadgetSnapshotFile()
    dummy.header["NumFilesPerSnapshot"] = nchunks
    for i in range(nchunks):
        dummy.write(str(d / ("snap_%03d.%d.hdf5" % (0, i))))
    return str(d)


def _create_precache_hdf5(start_path, hsh, depth=1):
    """Place a pre-cache HDF5 file at the expected ancestor location.

    Returns the path to the created file.
    """
    p = pathlib.Path(start_path).resolve()
    for _ in range(depth):
        p = p.parent
    dest = p / "postprocessing" / "scida"
    dest.mkdir(parents=True, exist_ok=True)
    fp = dest / ("%s.hdf5" % hsh)
    return str(fp)


def _create_precache_json(start_path, hsh, content, depth=1):
    """Place a pre-cache JSON file at the expected ancestor location.

    Returns the path to the created file.
    """
    p = pathlib.Path(start_path).resolve()
    for _ in range(depth):
        p = p.parent
    dest = p / "postprocessing" / "scida"
    dest.mkdir(parents=True, exist_ok=True)
    fp = dest / ("%s.json" % hsh)
    with open(str(fp), "w") as f:
        json.dump(content, f)
    return str(fp)


# ===========================================================================
# Part A: Cache Versioning
# ===========================================================================


class TestCacheVersionHDF5:
    """HDF5 cache versioning tests."""

    def test_cache_version_written_to_hdf5(self, tmp_path, cachedir):
        """Verify _cache_format_version attribute is written when creating a cache."""
        snap_dir = _make_chunked_snapshot(tmp_path / "snap")
        loader = ChunkedHDF5Loader(snap_dir)
        loader.load(fileprefix="snap_000", chunksize="auto")

        cachefp = return_hdf5cachepath(snap_dir, fileprefix="snap_000")
        with h5py.File(cachefp, "r") as hf:
            assert "_cache_format_version" in hf.attrs
            assert hf.attrs["_cache_format_version"] == CACHE_FORMAT_VERSION

    def test_cache_version_mismatch_rejected(self, tmp_path, cachedir):
        """A cache with the wrong version must raise InvalidCacheError."""
        snap_dir = _make_chunked_snapshot(tmp_path / "snap")
        loader = ChunkedHDF5Loader(snap_dir)
        loader.load(fileprefix="snap_000", chunksize="auto")
        # Close the file handle from the first load
        if loader.file is not None:
            loader.file.close()

        cachefp = return_hdf5cachepath(snap_dir, fileprefix="snap_000")
        # Tamper with the version
        with h5py.File(cachefp, "r+") as hf:
            hf.attrs["_cache_format_version"] = CACHE_FORMAT_VERSION + 99

        loader2 = ChunkedHDF5Loader(snap_dir)
        with pytest.raises(InvalidCacheError, match="version mismatch"):
            loader2.load_cachefile(cachefp)

    def test_cache_missing_version_rejected(self, tmp_path, cachedir):
        """A cache without _cache_format_version must raise InvalidCacheError."""
        snap_dir = _make_chunked_snapshot(tmp_path / "snap")
        loader = ChunkedHDF5Loader(snap_dir)
        loader.load(fileprefix="snap_000", chunksize="auto")
        # Close the file handle from the first load
        if loader.file is not None:
            loader.file.close()

        cachefp = return_hdf5cachepath(snap_dir, fileprefix="snap_000")
        # Remove the version attribute
        with h5py.File(cachefp, "r+") as hf:
            del hf.attrs["_cache_format_version"]

        loader2 = ChunkedHDF5Loader(snap_dir)
        with pytest.raises(InvalidCacheError, match="version mismatch"):
            loader2.load_cachefile(cachefp)


class TestCacheVersionJSON:
    """JSON (series) cache versioning tests."""

    def test_series_cache_version_in_json(self, tmp_path, cachedir):
        """Verify _cache_format_version is written into series JSON cache."""
        from scida.series import DatasetSeries

        snap_dirs = []
        for i in range(2):
            d = tmp_path / ("snap_%d" % i)
            _make_chunked_snapshot(d, nchunks=1)
            snap_dirs.append(d)
        # Use the snapshot HDF5 files directly (single-file, not chunked)
        paths = [list(d.glob("*.hdf5"))[0] for d in snap_dirs]

        series = DatasetSeries(paths, datasetclass=Dataset, lazy=True)
        # metadata was created
        fp = series._metadatafile
        assert fp is not None
        assert os.path.exists(fp)
        with open(fp, "r") as f:
            raw = json.load(f)
        assert "_cache_format_version" in raw
        assert raw["_cache_format_version"] == CACHE_FORMAT_VERSION

    def test_series_cache_version_mismatch(self, tmp_path, cachedir):
        """Stale JSON cache with wrong version triggers re-creation."""
        from scida.series import DatasetSeries

        snap_dirs = []
        for i in range(2):
            d = tmp_path / ("snap_%d" % i)
            _make_chunked_snapshot(d, nchunks=1)
            snap_dirs.append(d)
        paths = [list(d.glob("*.hdf5"))[0] for d in snap_dirs]

        series = DatasetSeries(paths, datasetclass=Dataset, lazy=True)
        fp = series._metadatafile

        # Tamper with version
        with open(fp, "r") as f:
            raw = json.load(f)
        raw["_cache_format_version"] = CACHE_FORMAT_VERSION + 99
        with open(fp, "w") as f:
            json.dump(raw, f)

        # Re-load: the getter should return None (triggering re-creation)
        series2 = DatasetSeries(paths, datasetclass=Dataset, lazy=True)
        # The metadata was re-created (old file overwritten or new one)
        assert series2.metadata is not None
        with open(series2._metadatafile, "r") as f:
            raw2 = json.load(f)
        assert raw2["_cache_format_version"] == CACHE_FORMAT_VERSION


# ===========================================================================
# Part B: Pre-Cache Lookup
# ===========================================================================


class TestFindPrecachedFile:
    """Unit tests for find_precached_file()."""

    def test_found(self, tmp_path):
        """Pre-cache file found at parent/postprocessing/scida/."""
        start = tmp_path / "sim" / "output" / "snapdir_000"
        start.mkdir(parents=True)
        hsh = "abc123"
        dest = tmp_path / "sim" / "postprocessing" / "scida"
        dest.mkdir(parents=True)
        fp = dest / ("%s.hdf5" % hsh)
        fp.touch()

        result = find_precached_file(hsh, "hdf5", str(start))
        assert result == str(fp)

    def test_not_found(self, tmp_path):
        """Returns None when no pre-cache exists."""
        start = tmp_path / "sim" / "output" / "snapdir_000"
        start.mkdir(parents=True)
        result = find_precached_file("nonexistent", "hdf5", str(start))
        assert result is None

    def test_depth_limit(self, tmp_path):
        """Pre-cache beyond max_depth is not found."""
        deep = tmp_path
        for i in range(8):
            deep = deep / ("level%d" % i)
        deep.mkdir(parents=True)

        dest = tmp_path / "postprocessing" / "scida"
        dest.mkdir(parents=True)
        fp = dest / "somehash.hdf5"
        fp.touch()

        # default max_depth=5 should NOT reach it (8 levels deep)
        result = find_precached_file("somehash", "hdf5", str(deep), max_depth=5)
        assert result is None

        # with enough depth it should find it
        result = find_precached_file("somehash", "hdf5", str(deep), max_depth=10)
        assert result == str(fp)


class TestChunkedLoaderPrecache:
    """Integration tests for ChunkedHDF5Loader pre-cache behavior."""

    @pytest.mark.parametrize("user_cache_configured", [False, True])
    def test_chunked_loader_uses_precache(
        self, tmp_path, monkeypatch, user_cache_configured
    ):
        """When user cache is absent, loader should use a valid pre-cache."""
        snap_dir = tmp_path / "sim" / "output" / "snapdir_000"
        _make_chunked_snapshot(snap_dir, nchunks=2)

        # First, create a valid cache to use as the pre-cache source
        loader = ChunkedHDF5Loader(str(snap_dir))
        loader.load(fileprefix="snap_000", chunksize="auto")
        user_cachefp = return_hdf5cachepath(str(snap_dir), fileprefix="snap_000")

        # Place it as a pre-cache
        hsh = hash_path(os.path.join(str(snap_dir), "snap_000"))
        precache_fp = _create_precache_hdf5(str(snap_dir), hsh, depth=1)
        shutil.copy2(user_cachefp, precache_fp)

        # Remove the user cache
        os.remove(user_cachefp)
        if not user_cache_configured:
            monkeypatch.delitem(get_config(), "cache_path")

        # Dataset passes creation-only options through the public loading path.
        ds = Dataset(
            str(snap_dir),
            fileprefix="snap_000",
            nonvirtual_datasets=["PartType0/Coordinates"],
        )
        assert ds.file.filename == precache_fp
        np.testing.assert_array_equal(
            ds.data["PartType0"]["Coordinates"].compute(), np.zeros((2, 3))
        )
        assert not os.path.isfile(user_cachefp)

    def test_uncached_dataset_uses_temporary_file(self, tmp_path, monkeypatch):
        snap_dir = _make_chunked_snapshot(tmp_path / "sim" / "snapdir_000")
        monkeypatch.delitem(get_config(), "cache_path")
        ds = Dataset(snap_dir, fileprefix="snap_000")
        assert pathlib.Path(ds.file.filename).parent == pathlib.Path(ds.tempfile.name)
        assert ds.data["PartType0"]["ParticleIDs"].compute().size == 2

    @pytest.mark.parametrize(
        "invalid", ["truncated", "stale", "incomplete", "bad_flag", "bad_version"]
    )
    def test_metadata_ignores_invalid_precache(self, tmp_path, invalid):
        snap_dir = _make_chunked_snapshot(tmp_path / "sim" / "snapdir_000")
        hsh = hash_path(os.path.join(snap_dir, "snap_000"))
        shared = pathlib.Path(_create_precache_hdf5(snap_dir, hsh))
        if invalid == "truncated":
            shared.write_bytes(b"truncated HDF5")
        else:
            with h5py.File(shared, "w") as hf:
                hf.attrs["_cachingcomplete"] = invalid != "incomplete"
                hf.attrs["_cache_format_version"] = (
                    CACHE_FORMAT_VERSION - 1
                    if invalid == "stale"
                    else CACHE_FORMAT_VERSION
                )
                if invalid == "bad_flag":
                    hf.attrs["_cachingcomplete"] = [True, True]
                if invalid == "bad_version":
                    hf.attrs["_cache_format_version"] = [CACHE_FORMAT_VERSION] * 2
                hf.create_group("Header").attrs["NumFilesPerSnapshot"] = 99
        original = shared.read_bytes()
        loader = ChunkedHDF5Loader(snap_dir)
        metadata = loader.load_metadata(fileprefix="snap_000")
        assert metadata["/Header"]["NumFilesPerSnapshot"] == 2
        assert not os.path.exists(return_hdf5cachepath(snap_dir, fileprefix="snap_000"))
        ds = Dataset(snap_dir, fileprefix="snap_000")
        assert ds._metadata_raw["/Header"]["NumFilesPerSnapshot"] == 2
        assert shared.read_bytes() == original

    def test_shared_virtual_cache_refresh_writes_only_to_user_cache(self, tmp_path):
        directory = tmp_path / "sim" / "snapdir_000"
        directory.mkdir(parents=True)
        with h5py.File(directory / "snap_000.0.hdf5", "w") as shard:
            shard["Masses"] = [1, 2]
        loader = ChunkedHDF5Loader(directory)
        loader.load(virtualcache=True, chunksize="auto")
        with loader.file:
            user = pathlib.Path(loader.file.filename)
        shared = pathlib.Path(_create_precache_hdf5(directory, hash_path(directory)))
        user.replace(shared)
        original = shared.read_bytes()

        with h5py.File(directory / "snap_000.1.hdf5", "w") as shard:
            shard["Masses"] = [3]
        reader = ChunkedHDF5Loader(directory)
        fields, _ = reader.load(chunksize="auto", print_cachefile_creation=False)
        with reader.file:
            assert pathlib.Path(reader.file.filename) == user
            assert reader.file["Masses"].is_virtual
            np.testing.assert_array_equal(fields["Masses"].compute(), [1, 2, 3])
        assert shared.read_bytes() == original

    def test_chunked_loader_prefers_user_cache(self, tmp_path, cachedir):
        """When user cache exists, pre-cache is ignored."""
        snap_dir = tmp_path / "sim" / "output" / "snapdir_000"
        _make_chunked_snapshot(snap_dir, nchunks=2)

        loader = ChunkedHDF5Loader(str(snap_dir))
        loader.load(fileprefix="snap_000", chunksize="auto")
        user_cachefp = return_hdf5cachepath(str(snap_dir), fileprefix="snap_000")
        assert os.path.isfile(user_cachefp)

        # Place a pre-cache (it won't be used since user cache exists)
        hsh = hash_path(os.path.join(str(snap_dir), "snap_000"))
        precache_fp = _create_precache_hdf5(str(snap_dir), hsh, depth=1)
        # Write an INVALID file as pre-cache to prove it's not read
        with h5py.File(precache_fp, "w") as hf:
            hf.attrs["_cachingcomplete"] = False

        # Should succeed (uses user cache, not pre-cache)
        loader2 = ChunkedHDF5Loader(str(snap_dir))
        data, metadata = loader2.load(fileprefix="snap_000", chunksize="auto")
        assert data is not None

    def test_chunked_loader_fallthrough_on_invalid(self, tmp_path, cachedir):
        """Invalid pre-cache causes fallback to creating user cache."""
        snap_dir = tmp_path / "sim" / "output" / "snapdir_000"
        _make_chunked_snapshot(snap_dir, nchunks=2)

        # Place an invalid pre-cache
        hsh = hash_path(os.path.join(str(snap_dir), "snap_000"))
        precache_fp = _create_precache_hdf5(str(snap_dir), hsh, depth=1)
        with h5py.File(precache_fp, "w") as hf:
            hf.attrs["_cachingcomplete"] = True
            hf.attrs["_cache_format_version"] = CACHE_FORMAT_VERSION + 99

        # Load — should fall through to creating user cache
        loader = ChunkedHDF5Loader(str(snap_dir))
        data, metadata = loader.load(fileprefix="snap_000", chunksize="auto")
        assert data is not None
        # User cache should have been created
        user_cachefp = return_hdf5cachepath(str(snap_dir), fileprefix="snap_000")
        assert os.path.isfile(user_cachefp)

    def test_overwrite_cache_skips_precache(self, tmp_path, cachedir):
        """overwrite_cache=True should ignore pre-cache and create fresh user cache."""
        snap_dir = tmp_path / "sim" / "output" / "snapdir_000"
        _make_chunked_snapshot(snap_dir, nchunks=2)

        # Create a valid pre-cache
        loader = ChunkedHDF5Loader(str(snap_dir))
        loader.load(fileprefix="snap_000", chunksize="auto")
        user_cachefp = return_hdf5cachepath(str(snap_dir), fileprefix="snap_000")
        hsh = hash_path(os.path.join(str(snap_dir), "snap_000"))
        precache_fp = _create_precache_hdf5(str(snap_dir), hsh, depth=1)
        shutil.copy2(user_cachefp, precache_fp)
        os.remove(user_cachefp)

        # Load with overwrite_cache — should NOT use pre-cache
        loader2 = ChunkedHDF5Loader(str(snap_dir))
        data, metadata = loader2.load(
            fileprefix="snap_000", chunksize="auto", overwrite_cache=True
        )
        assert data is not None
        # User cache was freshly created
        assert os.path.isfile(user_cachefp)


class TestSeriesPrecache:
    """Pre-cache tests for DatasetSeries."""

    def test_series_uses_precached_json(self, tmp_path, cachedir):
        """Series should use pre-cached JSON when user cache is absent."""
        from scida.series import DatasetSeries

        snap_dirs = []
        for i in range(2):
            d = tmp_path / "sim" / "output" / ("snap_%d" % i)
            _make_chunked_snapshot(d, nchunks=1)
            snap_dirs.append(d)
        paths = [list(d.glob("*.hdf5"))[0] for d in snap_dirs]

        # Create a series to generate the cache
        series = DatasetSeries(paths, datasetclass=Dataset, lazy=True)
        user_fp = series._metadatafile
        assert os.path.exists(user_fp)

        # Read the cache content and place it as pre-cache
        with open(user_fp, "r") as f:
            cache_content = json.load(f)

        hsh = series.hash
        precache_fp = _create_precache_json(str(paths[0]), hsh, cache_content, depth=3)

        # Remove user cache
        os.remove(user_fp)
        # Also remove parent dir if empty
        user_dir = os.path.dirname(user_fp)
        if os.path.isdir(user_dir) and not os.listdir(user_dir):
            os.rmdir(user_dir)

        # Re-create series — should pick up pre-cache
        series2 = DatasetSeries(paths, datasetclass=Dataset, lazy=True)
        assert series2.metadata is not None
        assert series2._metadatafile == precache_fp

    @pytest.mark.parametrize("invalid", ["stale", "truncated", "missing_snapshot"])
    def test_series_invalid_precache_preserved(self, tmp_path, cachedir, invalid):
        """Rebuild invalid shared metadata in the user's cache."""
        from scida.series import DatasetSeries

        snap_dirs = []
        for i in range(2):
            d = tmp_path / "sim" / "output" / ("snap_%d" % i)
            _make_chunked_snapshot(d, nchunks=1)
            snap_dirs.append(d)
        paths = [list(d.glob("*.hdf5"))[0] for d in snap_dirs]

        # Create a series to generate valid cache content
        series = DatasetSeries(paths, datasetclass=Dataset, lazy=True)
        user_fp = series._metadatafile
        with open(user_fp, "r") as f:
            cache_content = json.load(f)

        if invalid == "stale":
            cache_content["_cache_format_version"] = CACHE_FORMAT_VERSION + 99
        elif invalid == "missing_snapshot":
            del cache_content["1"]
        hsh = series.hash
        precache_fp = _create_precache_json(str(paths[0]), hsh, cache_content, depth=3)
        if invalid == "truncated":
            pathlib.Path(precache_fp).write_bytes(b'{"0":')
        original = pathlib.Path(precache_fp).read_bytes()

        # Remove user cache so __init__ picks up the pre-cache
        os.remove(user_fp)
        user_dir = os.path.dirname(user_fp)
        if os.path.isdir(user_dir) and not os.listdir(user_dir):
            os.rmdir(user_dir)

        # Re-create the series with only the invalid shared file in place.
        series2 = DatasetSeries(paths, datasetclass=Dataset, lazy=True)
        assert series2.metadata == series.metadata
        # The pre-cache must still exist (never deleted)
        assert pathlib.Path(precache_fp).read_bytes() == original
        # The new metadata was written to the user cache, not the pre-cache
        assert series2._metadatafile != precache_fp


# ===========================================================================
# Part C: Deploy Utilities
# ===========================================================================


class TestDeployPrecache:
    """Tests for deploy_precache()."""

    def test_deploys_single_path(self, tmp_path, cachedir):
        """Deploys a single local cache with ancestor path in staging dir."""
        from scida.devtools import deploy_precache

        snap_dir = tmp_path / "sim" / "output" / "snapdir_000"
        _make_chunked_snapshot(snap_dir, nchunks=2)

        # Create a local cache
        loader = ChunkedHDF5Loader(str(snap_dir))
        loader.load(fileprefix="snap_000", chunksize="auto")

        basefolder = tmp_path / "shared"
        result = deploy_precache(
            str(snap_dir), basefolder=str(basefolder), fileprefix="snap_000"
        )

        assert len(result) == 1
        assert os.path.isfile(result[0])
        hsh = hash_path(os.path.join(str(snap_dir), "snap_000"))
        # depth=2: snapdir_000 -> output -> sim (ancestor)
        ancestor = str(tmp_path / "sim").lstrip("/")
        expected = os.path.join(
            str(basefolder), ancestor, "postprocessing", "scida", "%s.hdf5" % hsh
        )
        assert result[0] == expected

    def test_deploys_multiple_paths(self, tmp_path, cachedir):
        """Handles a list of paths."""
        from scida.devtools import deploy_precache

        snap_dirs = []
        for i in range(3):
            d = tmp_path / "sim" / "output" / ("snapdir_%d" % i)
            _make_chunked_snapshot(d, nchunks=2)
            loader = ChunkedHDF5Loader(str(d))
            loader.load(fileprefix="snap_000", chunksize="auto")
            snap_dirs.append(str(d))

        basefolder = tmp_path / "shared"
        result = deploy_precache(
            snap_dirs, basefolder=str(basefolder), fileprefix="snap_000"
        )

        assert len(result) == 3
        for r in result:
            assert os.path.isfile(r)

    def test_no_local_cache_raises(self, tmp_path, cachedir):
        """FileNotFoundError when no local cache exists."""
        from scida.devtools import deploy_precache

        snap_dir = tmp_path / "sim" / "output" / "snapdir_000"
        _make_chunked_snapshot(snap_dir, nchunks=2)
        # Do NOT create a local cache

        basefolder = tmp_path / "shared"
        with pytest.raises(FileNotFoundError):
            deploy_precache(
                str(snap_dir), basefolder=str(basefolder), fileprefix="snap_000"
            )

    def test_file_exists_raises(self, tmp_path, cachedir):
        """FileExistsError when output exists and overwrite=False."""
        from scida.devtools import deploy_precache

        snap_dir = tmp_path / "sim" / "output" / "snapdir_000"
        _make_chunked_snapshot(snap_dir, nchunks=2)
        loader = ChunkedHDF5Loader(str(snap_dir))
        loader.load(fileprefix="snap_000", chunksize="auto")

        basefolder = tmp_path / "shared"
        deploy_precache(
            str(snap_dir), basefolder=str(basefolder), fileprefix="snap_000"
        )
        with pytest.raises(FileExistsError):
            deploy_precache(
                str(snap_dir), basefolder=str(basefolder), fileprefix="snap_000"
            )

    def test_overwrite_replaces(self, tmp_path, cachedir):
        """overwrite=True replaces existing file without error."""
        from scida.devtools import deploy_precache

        snap_dir = tmp_path / "sim" / "output" / "snapdir_000"
        _make_chunked_snapshot(snap_dir, nchunks=2)
        loader = ChunkedHDF5Loader(str(snap_dir))
        loader.load(fileprefix="snap_000", chunksize="auto")

        basefolder = tmp_path / "shared"
        result1 = deploy_precache(
            str(snap_dir), basefolder=str(basefolder), fileprefix="snap_000"
        )
        mtime1 = os.path.getmtime(result1[0])

        result2 = deploy_precache(
            str(snap_dir),
            basefolder=str(basefolder),
            fileprefix="snap_000",
            overwrite=True,
        )
        mtime2 = os.path.getmtime(result2[0])

        assert result1[0] == result2[0]
        assert mtime2 >= mtime1

    def test_deployed_file_loadable(self, tmp_path, cachedir):
        """Deployed file is found by find_precached_file and loads correctly."""
        from scida.devtools import deploy_precache

        snap_dir = tmp_path / "sim" / "output" / "snapdir_000"
        _make_chunked_snapshot(snap_dir, nchunks=2)

        # Create local cache
        loader = ChunkedHDF5Loader(str(snap_dir))
        loader.load(fileprefix="snap_000", chunksize="auto")

        # Deploy with depth=2: staging mirrors real filesystem
        # {basefolder}/{sim}/postprocessing/scida/{hash}.hdf5
        # Copy to real location so find_precached_file finds it
        basefolder = tmp_path / "staging"
        result = deploy_precache(
            str(snap_dir),
            basefolder=str(basefolder),
            fileprefix="snap_000",
        )

        # Remove local cache
        user_cachefp = return_hdf5cachepath(str(snap_dir), fileprefix="snap_000")
        os.remove(user_cachefp)

        # The deployed file mirrors the real path, so copying basefolder
        # contents to / would place it correctly.  For testing, copy to
        # the real ancestor location.
        hsh = hash_path(os.path.join(str(snap_dir), "snap_000"))
        precache_dir = tmp_path / "sim" / "postprocessing" / "scida"
        precache_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(result[0], str(precache_dir / ("%s.hdf5" % hsh)))
        found = find_precached_file(hsh, "hdf5", str(snap_dir))
        assert found is not None

        # Verify the file can be loaded as a cache
        loader2 = ChunkedHDF5Loader(str(snap_dir))
        data = loader2.load_cachefile(found, chunksize="auto")
        assert data is not None


class TestDeploySeriesPrecache:
    """Tests for deploy_series_precache()."""

    def test_deploys_local_cache(self, tmp_path, cachedir):
        """Copies JSON cache with ancestor path in staging dir."""
        from scida.devtools import deploy_series_precache
        from scida.series import DatasetSeries

        snap_dirs = []
        for i in range(2):
            d = tmp_path / "sim" / "output" / ("snap_%d" % i)
            _make_chunked_snapshot(d, nchunks=1)
            snap_dirs.append(d)
        paths = [list(d.glob("*.hdf5"))[0] for d in snap_dirs]

        # Create local series cache
        series = DatasetSeries(paths, datasetclass=Dataset, lazy=True)
        assert series._metadatafile is not None

        basefolder = tmp_path / "shared"
        result = deploy_series_precache(series, basefolder=str(basefolder))

        assert os.path.isfile(result)
        hsh = series.hash
        # depth=3: file.hdf5 -> snap_0 -> output -> sim (ancestor)
        ancestor = str(tmp_path / "sim").lstrip("/")
        expected = os.path.join(
            str(basefolder), ancestor, "postprocessing", "scida", "%s.json" % hsh
        )
        assert result == expected

    def test_no_local_cache_raises(self, tmp_path, cachedir):
        """FileNotFoundError when no local series cache exists."""
        from scida.devtools import deploy_series_precache
        from scida.series import DatasetSeries

        snap_dirs = []
        for i in range(2):
            d = tmp_path / ("snap_%d" % i)
            _make_chunked_snapshot(d, nchunks=1)
            snap_dirs.append(d)
        paths = [list(d.glob("*.hdf5"))[0] for d in snap_dirs]

        series = DatasetSeries(paths, datasetclass=Dataset)
        os.remove(series._metadatafile_user)
        basefolder = tmp_path / "shared"
        with pytest.raises(FileNotFoundError):
            deploy_series_precache(series, basefolder=str(basefolder))

    def test_deployed_file_loadable(self, tmp_path, cachedir):
        """Deployed series JSON is picked up by DatasetSeries."""
        from scida.devtools import deploy_series_precache
        from scida.series import DatasetSeries

        snap_dirs = []
        for i in range(2):
            d = tmp_path / "sim" / "output" / ("snap_%d" % i)
            _make_chunked_snapshot(d, nchunks=1)
            snap_dirs.append(d)
        paths = [list(d.glob("*.hdf5"))[0] for d in snap_dirs]

        # Create local cache
        series = DatasetSeries(paths, datasetclass=Dataset, lazy=True)
        user_fp = series._metadatafile_user

        # Deploy — depth=3 puts it at {basefolder}/{sim}/postprocessing/scida/
        basefolder = tmp_path / "staging"
        result = deploy_series_precache(series, basefolder=str(basefolder))
        assert os.path.isfile(result)

        # Copy to real location so find_precached_file finds it
        hsh = series.hash
        precache_dir = tmp_path / "sim" / "postprocessing" / "scida"
        precache_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(result, str(precache_dir / ("%s.json" % hsh)))

        # Remove user cache
        if os.path.exists(user_fp):
            os.remove(user_fp)
            user_dir = os.path.dirname(user_fp)
            if os.path.isdir(user_dir) and not os.listdir(user_dir):
                os.rmdir(user_dir)

        # Re-create series — should pick up the copied pre-cache
        series2 = DatasetSeries(paths, datasetclass=Dataset, lazy=True)
        assert series2.metadata is not None
        shared = precache_dir / f"{series.hash}.json"
        assert pathlib.Path(series2._metadatafile) == shared
        assert not os.path.exists(user_fp)
        previous = shared.read_bytes()
        series2.metadata = {0: {"time": 0}, 1: {"time": 1}}
        assert series2._metadatafile == user_fp
        assert shared.read_bytes() == previous
        assert DatasetSeries(paths, datasetclass=Dataset).metadata == series2.metadata
