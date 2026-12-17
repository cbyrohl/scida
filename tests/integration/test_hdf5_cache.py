from pathlib import Path

import h5py
import numpy as np
import pytest

from scida import load
from scida.config import get_config
from scida.io import load_metadata
from tests.helpers import DummyGadgetSnapshotFile

pytestmark = pytest.mark.integration


@pytest.fixture
def snapshot_shards(tmp_path, monkeypatch):
    monkeypatch.setitem(get_config(), "nthreads", 1)
    snapdir = tmp_path / "snapdir_000"
    snapdir.mkdir()
    for index, particle_id in enumerate([17, 23]):
        shard = DummyGadgetSnapshotFile(lengths=(1, 0, 0, 0, 0, 0))
        shard.header["NumFilesPerSnapshot"] = 2
        shard.header["NumPart_Total"] = 2 * np.array(shard.header["NumPart_ThisFile"])
        shard.particles["PartType0"]["ParticleIDs"][:] = particle_id
        shard.write(snapdir / f"snap_000.{index}.hdf5")
    return snapdir


def test_failed_merge_removes_partial_cache_and_can_retry(
    snapshot_shards, monkeypatch, cachedir
):
    def interrupted_merge(path, *args, **kwargs):
        with h5py.File(path, "w") as cache:
            cache.attrs["partial"] = True
        raise RuntimeError("interrupted merge")

    with monkeypatch.context() as patch:
        patch.setattr("scida.io._base.create_mergedhdf5file", interrupted_merge)
        with pytest.raises(RuntimeError, match="interrupted merge"):
            load(snapshot_shards, units=False, catalog="none")

    assert not any(file.is_file() for file in cachedir.rglob("*"))
    ds = load(snapshot_shards, units=False, catalog="none")
    with ds.file:
        np.testing.assert_array_equal(
            ds.data["PartType0"]["ParticleIDs"].compute(), [17, 23]
        )


@pytest.mark.parametrize("damage", ["incomplete", "unreadable"])
def test_damaged_cache_is_rebuilt(snapshot_shards, damage, caplog):
    ds = load(snapshot_shards, units=False, catalog="none")
    cache = Path(ds.file.filename)
    ds.file.close()
    if damage == "incomplete":
        with h5py.File(cache, "r+") as handle:
            del handle.attrs["_cachingcomplete"]
            del handle["PartType0/ParticleIDs"]
    else:
        cache.write_bytes(b"invalid HDF5 header")

    caplog.clear()
    restored = load(snapshot_shards, units=False, catalog="none")

    with restored.file:
        assert Path(restored.file.filename) == cache
        if damage == "incomplete":
            assert (
                f"Ignoring invalid cache {cache}: Incomplete cache file" in caplog.text
            )
        assert restored.file.attrs["_cachingcomplete"]
        np.testing.assert_array_equal(
            restored.data["PartType0"]["ParticleIDs"].compute(), [17, 23]
        )


@pytest.mark.parametrize("virtualcache", [True, False], ids=["virtual", "copied"])
def test_completed_cache_reused_with_chunk_metadata(
    snapshot_shards, monkeypatch, virtualcache
):
    kwargs = dict(
        units=False, catalog="none", fileprefix="snap", virtualcache=virtualcache
    )
    ds = load(snapshot_shards, **kwargs)
    with ds.file:
        assert ds.file["PartType0/ParticleIDs"].is_virtual == virtualcache

    def unexpected_merge(*args, **kwargs):
        pytest.fail("A completed cache should be reused")

    monkeypatch.setattr("scida.io._base.create_mergedhdf5file", unexpected_merge)
    metadata = load_metadata(snapshot_shards, fileprefix="snap")
    np.testing.assert_array_equal(
        metadata["/_chunks"]["/PartType0/ParticleIDs"], [[0, 1], [1, 1]]
    )
    cached = load(snapshot_shards, **kwargs)
    with cached.file:
        np.testing.assert_array_equal(
            cached.data["PartType0"]["ParticleIDs"].compute(), [17, 23]
        )
