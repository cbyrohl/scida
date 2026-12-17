import json
from pathlib import Path

import h5py
import pytest

from scida.customs.arepo.dataset import ArepoSnapshot
from scida.customs.gadgetstyle.dataset import GadgetStyleSnapshot
from scida.helpers_misc import hash_path
from scida.interface import Dataset, create_datasetclass_with_mixins
from scida.interfaces.mixins import CosmologyMixin
from scida.series import DatasetSeries
from tests.helpers import DummyGadgetCatalogFile, DummyTNGFile

pytestmark = pytest.mark.integration


def write_snapshot(path, time, redshift=2.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as file:
        header = file.create_group("Header")
        header.attrs["Time"] = time
        header.attrs["Redshift"] = redshift


def test_same_relative_path_in_different_working_directories(tmp_path, monkeypatch):
    for directory, redshift in [("first", 0.0), ("second", 2.0)]:
        write_snapshot(tmp_path / directory / "snap.hdf5", 1 / (1 + redshift), redshift)

    reader = create_datasetclass_with_mixins(GadgetStyleSnapshot, [CosmologyMixin])
    monkeypatch.chdir(tmp_path / "first")
    first = DatasetSeries(["snap.hdf5"], datasetclass=reader)
    monkeypatch.chdir(tmp_path / "second")
    second = DatasetSeries(["snap.hdf5"], datasetclass=reader)

    with pytest.raises(ValueError, match="tolerance for redshift"):
        second.get_dataset(redshift=0)
    assert first.metadata[0]["time"] == 1
    assert second.metadata[0]["time"] == 1 / 3
    assert second.get_dataset(time=1 / 3) is second[0]

    monkeypatch.chdir(tmp_path)
    assert first.get_dataset(redshift=0).header["Redshift"] == 0
    assert second.get_dataset(redshift=2).header["Redshift"] == 2
    assert first[0]._metadata_raw["/Header"]["Time"] == 1


def test_equivalent_paths_reuse_metadata(tmp_path, monkeypatch):
    snap = tmp_path / "snap.hdf5"
    write_snapshot(snap, 3)
    alias = tmp_path / "alias.hdf5"
    alias.symlink_to(snap)
    monkeypatch.chdir(tmp_path)

    original = DatasetSeries([snap], datasetclass=GadgetStyleSnapshot)

    def unexpected_read(*args, **kwargs):
        pytest.fail("Equivalent paths should reuse the cached metadata")

    monkeypatch.setattr("scida.series.load_metadata", unexpected_read)
    for equivalent in [str(snap), "snap.hdf5", alias]:
        reopened = DatasetSeries([equivalent], datasetclass=GadgetStyleSnapshot)
        assert reopened.hash == original.hash
        assert reopened.metadata == original.metadata


def test_symlinked_member_keeps_sibling_catalog(tmp_path_factory):
    # Catalog discovery replaces "snap" anywhere in the path, so avoid it in tmp_path.
    tmp_path = tmp_path_factory.mktemp("linked")
    # Snapshot data lives elsewhere; only the symlink sits next to the catalog.
    storage = tmp_path / "storage" / "snapdir_099"
    storage.mkdir(parents=True)
    DummyTNGFile().write(storage / "snap_099.0.hdf5")
    output = tmp_path / "sim" / "output"
    (output / "groups_099").mkdir(parents=True)
    DummyGadgetCatalogFile().write(output / "groups_099" / "fof_subhalo_tab_099.0.hdf5")
    link = output / "snapdir_099"
    link.symlink_to(storage, target_is_directory=True)

    series = DatasetSeries([link], datasetclass=ArepoSnapshot)
    assert series.paths == [link]
    assert series.hash == DatasetSeries([storage], datasetclass=ArepoSnapshot).hash
    snap = series[0]
    assert snap.path == link
    assert snap.catalog is not None
    assert "Group" in snap.data


@pytest.mark.parametrize("as_path", [False, True])
def test_relative_parent_traversal_through_symlink(tmp_path, monkeypatch, as_path):
    # link -> real/child, so link/../data.hdf5 is real/data.hdf5, not ./data.hdf5.
    (tmp_path / "real" / "child").mkdir(parents=True)
    write_snapshot(tmp_path / "real" / "data.hdf5", time=2)
    write_snapshot(tmp_path / "data.hdf5", time=9)
    (tmp_path / "link").symlink_to(
        tmp_path / "real" / "child", target_is_directory=True
    )
    monkeypatch.chdir(tmp_path)
    member = "link/../data.hdf5"

    series = DatasetSeries(
        [Path(member) if as_path else member], datasetclass=GadgetStyleSnapshot
    )
    assert [entry["time"] for entry in series.metadata.values()] == [2]
    assert series[0].header["Time"] == 2


def test_ordered_members_and_path_boundaries(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    # The one-member series has the same concatenated absolute path string as [a, b].
    joined = Path(str(a) + str(b))
    for directory, time in [(a, 1), (b, 2), (joined, 3)]:
        write_snapshot(directory / "snap.0.hdf5", time)

    for paths, expected in [
        ([a, b], [1, 2]),
        ([b, a], [2, 1]),
        ([a], [1]),
        ([a, a], [1, 1]),
        ([joined], [3]),
    ]:
        series = DatasetSeries(paths, datasetclass=GadgetStyleSnapshot)
        assert [entry["time"] for entry in series.metadata.values()] == expected


def test_dataset_class_and_effective_mixins(tmp_path):
    snap = tmp_path / "snap.hdf5"
    write_snapshot(snap, 3)
    plain = DatasetSeries([snap], datasetclass=Dataset)
    gadget = DatasetSeries([snap], datasetclass=GadgetStyleSnapshot)
    cosmological = create_datasetclass_with_mixins(
        GadgetStyleSnapshot, [CosmologyMixin]
    )
    with_cosmology = DatasetSeries([snap], datasetclass=cosmological)

    assert plain.metadata[0] == {}
    assert gadget.metadata[0]["time"] == 3
    assert "redshift" not in gadget.metadata[0]
    assert with_cosmology.metadata[0]["redshift"] == 2


def test_precomposed_classes_with_the_same_generated_name(tmp_path):
    snap = tmp_path / "snap.hdf5"
    write_snapshot(snap, 3)
    # Two external models can provide a same-named mixin with different behavior.
    local_mixin = type("ModelMixin", (), {"__module__": "isolated_model"})
    cosmic_mixin = type("ModelMixin", (CosmologyMixin,), {"__module__": "cosmic_model"})
    local_cls = create_datasetclass_with_mixins(GadgetStyleSnapshot, [local_mixin])
    cosmic_cls = create_datasetclass_with_mixins(GadgetStyleSnapshot, [cosmic_mixin])
    assert local_cls.__name__ == cosmic_cls.__name__
    local = DatasetSeries([snap], datasetclass=local_cls)
    cosmic = DatasetSeries([snap], datasetclass=cosmic_cls)
    assert "redshift" not in local.metadata[0]
    assert cosmic.metadata[0]["redshift"] == 2


def test_equivalent_mixin_composition_reuses_metadata(tmp_path, monkeypatch):
    snap = tmp_path / "snap.hdf5"
    write_snapshot(snap, 3)
    original = DatasetSeries(
        [snap], datasetclass=GadgetStyleSnapshot, mixins=[CosmologyMixin]
    )
    composed = create_datasetclass_with_mixins(GadgetStyleSnapshot, [CosmologyMixin])

    def unexpected_read(*args, **kwargs):
        pytest.fail("Equivalent composed classes should reuse the cached metadata")

    monkeypatch.setattr("scida.series.load_metadata", unexpected_read)
    reopened = DatasetSeries([snap], datasetclass=composed)
    assert reopened.hash == original.hash
    assert reopened.metadata == original.metadata


@pytest.mark.parametrize("legacy_format", ["path-only", "unversioned-identity"])
def test_legacy_cache_is_left_intact(tmp_path, cachedir, legacy_format):
    snap = tmp_path / "snap.hdf5"
    write_snapshot(snap, 3)
    if legacy_format == "path-only":
        old_key = hash_path(str(snap))
    else:
        identity = {
            "paths": [str(snap)],
            "dataset_mro": [
                (cls.__module__, cls.__qualname__)
                for cls in GadgetStyleSnapshot.__mro__
            ],
        }
        old_key = hash_path(json.dumps(identity))
    legacy = cachedir / old_key / "data.json"
    legacy.parent.mkdir()
    stale = '{"0": {"time": 999}}'
    legacy.write_text(stale)

    for overwrite in [False, True]:
        series = DatasetSeries(
            [snap], datasetclass=GadgetStyleSnapshot, overwrite_cache=overwrite
        )
        assert series.metadata[0]["time"] == 3
        assert legacy.read_text() == stale
