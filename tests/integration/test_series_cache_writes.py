import json
import os
from pathlib import Path

import h5py
import numpy as np
import pytest

from scida.interface import Dataset
from scida.misc import CACHE_FORMAT_VERSION
from scida.series import DatasetSeries

pytestmark = pytest.mark.integration


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    path = tmp_path / "snapshot.hdf5"
    with h5py.File(path, "w") as handle:
        handle.create_group("Header").attrs["generation"] = 1
    monkeypatch.setattr(
        Dataset,
        "_clean_metadata_from_raw",
        classmethod(lambda cls, raw: raw["/Header"]),
    )
    return path


def read_cache(path):
    payload = json.loads(Path(path).read_bytes())
    assert payload.pop("_cache_format_version") == CACHE_FORMAT_VERSION
    return payload


def test_numpy_metadata_survives_cache_round_trip(snapshot):
    with h5py.File(snapshot, "r+") as handle:
        attrs = handle["Header"].attrs
        attrs["redshift"] = np.float32(0.125)
        attrs["active"] = np.bool_(True)
        attrs["particle_id"] = np.uint64(2**63 + 1)
        attrs["matrix"] = np.arange(6, dtype=np.float32).reshape(2, 3)

    series = DatasetSeries([snapshot], datasetclass=Dataset)
    reopened = DatasetSeries([snapshot], datasetclass=Dataset)
    expected = {
        "generation": 1,
        "redshift": 0.125,
        "active": True,
        "particle_id": 2**63 + 1,
        "matrix": [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]],
    }
    assert reopened.metadata == {0: expected}
    assert read_cache(series._metadatafile) == {"0": expected}


def test_array_size_limit_preserves_existing_metadata(snapshot):
    series = DatasetSeries([snapshot], datasetclass=Dataset)
    cache = Path(series._metadatafile)
    previous_bytes = cache.read_bytes()
    before = series.metadata

    with pytest.raises(ValueError):
        series.metadata = {0: {"large": np.zeros((1, 1000), dtype=np.int16)}}
    assert series.metadata is before
    assert cache.read_bytes() == previous_bytes


def test_reassignment_accepts_scalar_array_and_bounded_dimensions(snapshot):
    series = DatasetSeries([snapshot], datasetclass=Dataset)
    series.metadata = {0: {"scalar": np.array(1.5), "matrix": np.ones((40, 40))}}
    entry = DatasetSeries([snapshot], datasetclass=Dataset).metadata[0]
    assert entry["scalar"] == 1.5
    np.testing.assert_array_equal(entry["matrix"], np.ones((40, 40)))


def test_failed_publication_cleans_up_and_preserves_state(snapshot, monkeypatch):
    series = DatasetSeries([snapshot], datasetclass=Dataset)
    cache = Path(series._metadatafile)
    previous_bytes = cache.read_bytes()
    before = series.metadata

    def reject_replacement(source, destination):
        assert Path(destination) == cache
        assert Path(source).stat().st_dev == cache.stat().st_dev
        assert read_cache(source) == {"0": {"generation": 2}}
        assert cache.read_bytes() == previous_bytes
        raise OSError("replacement failed")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", reject_replacement)
        with pytest.raises(OSError, match="replacement failed"):
            series.metadata = {0: {"generation": 2}}

    assert series.metadata is before
    assert cache.read_bytes() == previous_bytes
    assert list(cache.parent.iterdir()) == [cache]
    series.metadata = {0: {"generation": 2}}
    assert DatasetSeries([snapshot], datasetclass=Dataset).metadata == {
        0: {"generation": 2}
    }


def test_failed_forced_rebuild_preserves_cache(snapshot, monkeypatch):
    series = DatasetSeries([snapshot], datasetclass=Dataset)
    cache = Path(series._metadatafile)
    previous_bytes = cache.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(
            Dataset,
            "_clean_metadata_from_raw",
            classmethod(lambda cls, raw: {"unsupported": object()}),
        )
        with pytest.raises(TypeError):
            DatasetSeries([snapshot], datasetclass=Dataset, overwrite_cache=True)
    assert cache.read_bytes() == previous_bytes
    assert DatasetSeries([snapshot], datasetclass=Dataset).metadata == {
        0: {"generation": 1}
    }

    with h5py.File(snapshot, "r+") as handle:
        handle["Header"].attrs["generation"] = 2
    DatasetSeries([snapshot], datasetclass=Dataset, overwrite_cache=True)
    assert DatasetSeries([snapshot], datasetclass=Dataset).metadata == {
        0: {"generation": 2}
    }


def test_first_failed_write_can_be_retried(snapshot, cachedir, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(
            Dataset,
            "_clean_metadata_from_raw",
            classmethod(lambda cls, raw: {"unsupported": object()}),
        )
        with pytest.raises(TypeError):
            DatasetSeries([snapshot], datasetclass=Dataset)

    assert not list(cachedir.rglob("data.json"))
    series = DatasetSeries([snapshot], datasetclass=Dataset)
    assert series.metadata == {0: {"generation": 1}}
    assert read_cache(series._metadatafile) == {"0": {"generation": 1}}


@pytest.mark.parametrize(
    "damaged",
    [b'{"0":', b"[]", b"{}", {"1": {}}, {"0": None}, {"0": {}, "1": {}}],
)
def test_rebuild_unreadable_or_wrong_schema_cache(snapshot, damaged):
    series = DatasetSeries([snapshot], datasetclass=Dataset)
    cache = Path(series._metadatafile)
    if isinstance(damaged, dict):
        # Keep the version valid so these cases exercise entry validation.
        damaged = json.dumps(
            {"_cache_format_version": CACHE_FORMAT_VERSION, **damaged}
        ).encode()
    cache.write_bytes(damaged)

    recovered = DatasetSeries([snapshot], datasetclass=Dataset)
    assert recovered.metadata == {0: {"generation": 1}}
    assert read_cache(cache) == {"0": {"generation": 1}}
