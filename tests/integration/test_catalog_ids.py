"""Integration tests for catalog ID assignment (GroupID, SubhaloID)."""

import os
from concurrent.futures import ThreadPoolExecutor
from shutil import copyfile
from threading import Event

import dask
import dask.array as da
import h5py
import numpy as np
import pytest

from scida import load
from scida.config import get_config
from scida.customs.arepo.dataset import ArepoCatalog, ArepoSnapshot
from scida.customs.arepo.TNGcluster.dataset import TNGClusterSnapshot
from scida.customs.gadgetstyle.dataset import GadgetStyleSnapshot
from scida.discovertypes import CandidateStatus
from scida.fields import FieldContainer
from scida.interface import BaseDataset


def _create_arepo_snapshot_and_catalog(tmp_path, parttype=0):
    """Create minimal Arepo-style snapshot + catalog files for testing."""
    npart = 100
    counts = np.zeros(6, dtype=np.int64)
    counts[parttype] = npart
    ngroups = 3
    nsubs = 4

    # Group structure: groups own [40, 30, 20] particles, 10 unbound
    group_lentype = np.zeros((ngroups, 6), dtype=np.int64)
    group_lentype[:, parttype] = [40, 30, 20]

    # Subhalo structure:
    # Group 0: subs 0,1 with 20 particles each
    # Group 1: sub 2 with 30 particles
    # Group 2: sub 3 with 20 particles
    sub_lentype = np.zeros((nsubs, 6), dtype=np.int64)
    sub_lentype[:, parttype] = [20, 20, 30, 20]
    sub_grnr = np.array([0, 0, 1, 2], dtype=np.int64)
    group_firstsub = np.array([0, 2, 3], dtype=np.int64)
    group_nsubs = np.array([2, 1, 1], dtype=np.int64)

    # Write snapshot
    snap_path = tmp_path / "snap_000.hdf5"
    with h5py.File(snap_path, "w") as f:
        hdr = f.create_group("Header")
        hdr.attrs["NumPart_ThisFile"] = counts
        hdr.attrs["NumPart_Total"] = counts
        hdr.attrs["NumPart_Total_HighWord"] = [0, 0, 0, 0, 0, 0]
        hdr.attrs["MassTable"] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        hdr.attrs["Time"] = 1.0
        hdr.attrs["Redshift"] = 0.0
        hdr.attrs["BoxSize"] = 100.0
        hdr.attrs["NumFilesPerSnapshot"] = 1
        hdr.attrs["Omega0"] = 0.3
        hdr.attrs["OmegaBaryon"] = 0.04
        hdr.attrs["OmegaLambda"] = 0.7
        hdr.attrs["HubbleParam"] = 0.7
        hdr.attrs["Flag_Sfr"] = 0
        hdr.attrs["Flag_Cooling"] = 0
        hdr.attrs["Flag_StellarAge"] = 0
        hdr.attrs["Flag_Metals"] = 0
        hdr.attrs["Flag_Feedback"] = 0
        hdr.attrs["Flag_DoublePrecision"] = 0
        hdr.attrs["Flag_IC_Info"] = 0
        hdr.attrs["Flag_LptInitCond"] = 0
        hdr.attrs["Git_commit"] = b"dummy"
        pt0 = f.create_group(f"PartType{parttype}")
        pt0.create_dataset("Coordinates", data=np.zeros((npart, 3), dtype=np.float64))
        pt0.create_dataset("ParticleIDs", data=np.arange(npart, dtype=np.int64))
        pt0.create_dataset("Velocities", data=np.zeros((npart, 3), dtype=np.float64))
        pt0.create_dataset("Masses", data=np.ones(npart, dtype=np.float64))

    # Write catalog
    cat_path = tmp_path / "groups_000.hdf5"
    with h5py.File(cat_path, "w") as f:
        hdr = f.create_group("Header")
        hdr.attrs["Ngroups_ThisFile"] = ngroups
        hdr.attrs["Ngroups_Total"] = ngroups
        hdr.attrs["Nsubgroups_ThisFile"] = nsubs
        hdr.attrs["Nsubgroups_Total"] = nsubs
        hdr.attrs["Time"] = 1.0
        hdr.attrs["Redshift"] = 0.0
        hdr.attrs["BoxSize"] = 100.0
        hdr.attrs["NumFilesPerSnapshot"] = 1
        hdr.attrs["Omega0"] = 0.3
        hdr.attrs["OmegaBaryon"] = 0.04
        hdr.attrs["OmegaLambda"] = 0.7
        hdr.attrs["HubbleParam"] = 0.7
        hdr.attrs["Git_commit"] = b"dummy"
        grp = f.create_group("Group")
        grp.create_dataset("GroupLenType", data=group_lentype)
        grp.create_dataset("GroupLen", data=group_lentype.sum(axis=1))
        grp.create_dataset("GroupFirstSub", data=group_firstsub)
        grp.create_dataset("GroupNsubs", data=group_nsubs)
        grp.create_dataset("GroupPos", data=np.zeros((ngroups, 3), dtype=np.float64))
        grp.create_dataset("GroupMass", data=np.zeros(ngroups, dtype=np.float64))
        sh = f.create_group("Subhalo")
        sh.create_dataset("SubhaloLenType", data=sub_lentype)
        sh.create_dataset("SubhaloLen", data=sub_lentype.sum(axis=1))
        sh.create_dataset("SubhaloGrNr", data=sub_grnr)
        sh.create_dataset("SubhaloPos", data=np.zeros((nsubs, 3), dtype=np.float64))
        sh.create_dataset("SubhaloMass", data=np.zeros(nsubs, dtype=np.float64))

    return snap_path, cat_path


@pytest.mark.integration
@pytest.mark.parametrize("fail_recipe", [False, True], ids=["success", "exception"])
def test_nested_selection_preserves_both_snapshots(tmp_path, fail_recipe):
    snap_path, cat_path = _create_arepo_snapshot_and_catalog(tmp_path)
    snap = load(snap_path, catalog=cat_path, units=False)
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    other_path, other_cat = _create_arepo_snapshot_and_catalog(other_dir)
    with h5py.File(other_path, "r+") as f:
        f["PartType0/ParticleIDs"][:] = np.arange(1000, 1100)
    other = load(other_path, catalog=other_cat, units=False)
    original, other_original = snap.data, other.data

    @snap.data.register_field("PartType0", name="RelativeMass")
    def relative_mass(data):
        reference = other.return_data(haloID=0)["PartType0"]["Masses"][0]
        if fail_recipe:
            raise RuntimeError("failed derived field")
        return data["Masses"] / reference

    # Derived fields are evaluated when first accessed, not during selection.
    selected = snap.return_data(haloID=1)["PartType0"]
    if fail_recipe:
        with pytest.raises(RuntimeError, match="failed derived field"):
            selected["RelativeMass"]
    else:
        np.testing.assert_array_equal(
            selected["ParticleIDs"].compute(), np.arange(40, 70)
        )
        np.testing.assert_array_equal(selected["RelativeMass"].compute(), np.ones(30))

    assert snap.data is original
    assert other.data is other_original
    np.testing.assert_array_equal(
        snap.data["PartType0"]["ParticleIDs"].compute(), np.arange(100)
    )
    np.testing.assert_array_equal(
        other.data["PartType0"]["ParticleIDs"].compute(), np.arange(1000, 1100)
    )


@pytest.mark.integration
def test_active_selection_is_local_to_its_caller(tmp_path, monkeypatch):
    snap_path, cat_path = _create_arepo_snapshot_and_catalog(tmp_path)
    snap = load(snap_path, catalog=cat_path, units=False)
    original = snap.data
    inside, resume = Event(), Event()
    return_data = BaseDataset.return_data

    def pause_first_call(dataset):
        if not inside.is_set():
            inside.set()
            assert resume.wait(timeout=10)
        return return_data(dataset)

    monkeypatch.setattr(BaseDataset, "return_data", pause_first_call)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(snap.return_data, haloID=1)
        try:
            assert inside.wait(timeout=10)
            assert snap.data is original
            second = snap.return_data(haloID=0)
        finally:
            resume.set()
        selected = first.result()

    np.testing.assert_array_equal(
        selected["PartType0"]["ParticleIDs"].compute(), np.arange(40, 70)
    )
    np.testing.assert_array_equal(
        second["PartType0"]["ParticleIDs"].compute(), np.arange(40)
    )
    assert snap.data is original


@pytest.mark.integration
def test_unbound_selection_keeps_final_particle(tmp_path):
    snap_path, cat_path = _create_arepo_snapshot_and_catalog(tmp_path)
    with h5py.File(cat_path, "r+") as catalog:
        catalog["Group/GroupLenType"][-1, 0] = 29
    snap = load(snap_path, catalog=cat_path, units=False)

    particles = snap.return_data(unbound=True)["PartType0"]["ParticleIDs"].compute()

    np.testing.assert_array_equal(particles, [99])


@pytest.mark.integration
def test_local_subhalo_selection_rejects_negative_id(tmp_path):
    snap_path, cat_path = _create_arepo_snapshot_and_catalog(tmp_path)
    snap = load(snap_path, catalog=cat_path, units=False)

    with pytest.raises(ValueError, match="localSubhaloID must be nonnegative"):
        snap.return_data(haloID=1, localSubhaloID=-1)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, [0, 1]),
        ({"withfuzz": True}, [0, 1, 4, 5]),
        ({"onlyfuzz": True}, [4, 5]),
    ],
)
def test_tngcluster_zoom_fuzz_selection(options, expected):
    snap = object.__new__(TNGClusterSnapshot)
    snap.data = FieldContainer()
    snap.data.add_container("PartType0")
    snap.data["PartType0"]["ParticleIDs"] = da.arange(6, chunks=2)
    snap.ntargets = 1
    snap.lengths_zoom = {"particles": np.array([[2, 0, 0, 0, 0, 0]] * 2)}
    snap.offsets_zoom = {"particles": np.array([[0] * 6, [4, 0, 0, 0, 0, 0]])}

    particles = snap.return_data(zoomID=0, **options)["PartType0"]["ParticleIDs"]

    np.testing.assert_array_equal(particles.compute(), expected)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("layout", "catalog_numbers"),
    [
        ("flat", [0, 2, 3]),  # equal counts, different IDs
        ("flat", [3]),  # only the last snapshot has a catalog
        ("directories", [0, 3]),  # gap between matching catalogs
        ("trimmed", [0, 2, 3]),
    ],
)
def test_series_pairs_catalogs_by_snapshot_id(tmp_path, layout, catalog_numbers):
    snap_template, cat_template = _create_arepo_snapshot_and_catalog(tmp_path)
    output = tmp_path / "run" / "output"
    output.mkdir(parents=True)
    numbers = [0, 1, 3]
    suffix = "_trimmed" if layout == "trimmed" else ""
    for number in numbers:
        path = output / f"snap_{number:03d}{suffix}.hdf5"
        if layout == "directories":
            path = output / f"snapdir_{number:03d}" / f"snap_{number:03d}.0.hdf5"
            path.parent.mkdir()
        copyfile(snap_template, path)
        with h5py.File(path, "r+") as snapshot:
            snapshot["PartType0/Masses"][:] = number + 1

    for number in catalog_numbers:
        path = output / f"groups_{number}{suffix}.hdf5"
        if layout == "directories":
            path = output / f"groups_{number}" / f"fof_subhalo_tab_{number}.0.hdf5"
            path.parent.mkdir()
        copyfile(cat_template, path)
        with h5py.File(path, "r+") as catalog:
            catalog["Group/GroupMass"][:] = number + 10
    if layout == "trimmed":
        # A full-run catalog need not describe the particle ordering of an export.
        copyfile(cat_template, output / "groups_001.hdf5")

    series = load(output.parent, units=False)

    assert len(series) == len(numbers)
    for index, number in enumerate(numbers):
        snapshot = series.get_dataset(index)
        np.testing.assert_array_equal(
            snapshot.data["PartType0"]["Masses"].compute(), number + 1
        )
        if number in catalog_numbers:
            np.testing.assert_array_equal(
                snapshot.data["Group"]["GroupMass"].compute(), number + 10
            )
        else:
            assert snapshot.catalog is None
            assert "Group" not in snapshot.data


@pytest.mark.integration
def test_explicit_catalog_resolves_ambiguous_series_catalogs(tmp_path):
    snapshot, catalog = _create_arepo_snapshot_and_catalog(tmp_path)
    copyfile(snapshot, tmp_path / "snap_001.hdf5")
    other = tmp_path / "groups_0.hdf5"
    copyfile(catalog, other)
    with h5py.File(other, "r+") as source:
        source["Group/GroupMass"][:] = 17

    with pytest.raises(ValueError, match="Ambiguous catalog paths"):
        load(tmp_path, units=False)

    series = load(tmp_path, catalog=[other, "none"], units=False)
    np.testing.assert_array_equal(series[0].data["Group"]["GroupMass"].compute(), 17)
    assert "Group" not in series[1].data


@pytest.mark.integration
def test_subhaloid_small_chunksize(tmp_path):
    """Test that SubhaloID computes correctly with small dask chunk sizes (issue #57)."""
    snap_path, cat_path = _create_arepo_snapshot_and_catalog(tmp_path)

    # Use a tiny chunk size so the per-group arrays (e.g. GroupFirstSub,
    # 3 int64 = 24 bytes) get split into multiple chunks, triggering the
    # chunk mismatch with per-particle arrays in map_blocks.
    with dask.config.set({"array.chunk-size": "16B"}):
        snap = load(snap_path, catalog=cat_path, units=False)

    # This would raise "ValueError: Shapes do not align" before the fix
    subhalo_ids = snap.data["PartType0"]["SubhaloID"].compute()
    group_ids = snap.data["PartType0"]["GroupID"].compute()

    maxint = np.iinfo(np.int64).max

    # Verify SubhaloID values
    assert np.all(subhalo_ids[:20] == 0)
    assert np.all(subhalo_ids[20:40] == 1)
    assert np.all(subhalo_ids[40:70] == 2)
    assert np.all(subhalo_ids[70:90] == 3)
    assert np.all(subhalo_ids[90:] == maxint)  # unbound

    # Verify GroupID values
    assert np.all(group_ids[:40] == 0)
    assert np.all(group_ids[40:70] == 1)
    assert np.all(group_ids[70:90] == 2)
    assert np.all(group_ids[90:] == maxint)  # unbound


@pytest.mark.integration
@pytest.mark.parametrize("first_entry", ["snapshot", "hidden", "backup", "directory"])
def test_catalog_ids_ignore_directory_listing_order(tmp_path, monkeypatch, first_entry):
    """Temporary entries must not suppress Arepo catalog attachment. [AI-Codex]"""
    monkeypatch.setitem(get_config(), "nthreads", 1)
    snap_path, cat_path = _create_arepo_snapshot_and_catalog(tmp_path, parttype=4)
    snapdir = tmp_path / "snapdir_000"
    catdir = tmp_path / "groups_000"
    snapdir.mkdir()
    catdir.mkdir()
    names = {
        "snapshot": "snap_000.0.hdf5",
        "hidden": ".snap_000.0.hdf5.PARTIAL",
        "backup": "snap_000.0.hdf5.bak",
        "directory": "notes",
    }
    snap_path.rename(snapdir / names["snapshot"])
    cat_path.rename(catdir / "fof_subhalo_tab_000.0.hdf5")
    # Use multipart headers, including an empty trailing chunk, like real outputs.
    for directory, prefix, count_keys in (
        (snapdir, "snap_000", ("NumPart_ThisFile",)),
        (catdir, "fof_subhalo_tab_000", ("Ngroups_ThisFile", "Nsubgroups_ThisFile")),
    ):
        with h5py.File(directory / f"{prefix}.0.hdf5", "r+") as first:
            first["Header"].attrs["NumFilesPerSnapshot"] = 2
            with h5py.File(directory / f"{prefix}.1.hdf5", "w") as second:
                header = second.create_group("Header")
                header.attrs.update(first["Header"].attrs)
                for key in count_keys:
                    header.attrs[key] = np.zeros_like(header.attrs[key])
    (snapdir / names["hidden"]).write_text("incomplete rsync transfer")
    (snapdir / names["backup"]).write_text("backup")
    (snapdir / names["directory"]).mkdir()
    listdir = os.listdir

    def reordered_listdir(path):
        entries = listdir(path)
        if os.fspath(path) == str(snapdir):
            first = names[first_entry]
            return [first] + [entry for entry in entries if entry != first]
        return entries

    monkeypatch.setattr(os, "listdir", reordered_listdir)
    # Match the production catalogue-first loading order.
    catalog = load(catdir, fileprefix="fof_subhalo_tab_000", units=False)
    assert isinstance(catalog, ArepoCatalog)
    snap = load(snapdir, catalog=catdir, fileprefix="snap_000", units=False)
    assert isinstance(snap, ArepoSnapshot)
    assert isinstance(snap.catalog, ArepoCatalog)
    stars = snap.data["PartType4"]
    np.testing.assert_array_equal(stars["ParticleIDs"].compute(), np.arange(100))
    expected = np.repeat([0, 1, 2, np.iinfo(np.int64).max], [40, 30, 20, 10])
    np.testing.assert_array_equal(stars["GroupID"].compute(), expected)


@pytest.mark.integration
@pytest.mark.parametrize(
    "entry", [None, ".snap_000.0.hdf5", "snap_000.0.hdf5.bak", "directory"]
)
def test_directory_without_snapshot_chunks_is_rejected(tmp_path, entry):
    """Empty or ignored-only directories are not snapshots. [AI-Codex]"""
    if entry == "directory":
        (tmp_path / "snap_000.0.hdf5").mkdir()
    elif entry is not None:
        (tmp_path / entry).touch()
    assert GadgetStyleSnapshot.validate_path(tmp_path) == CandidateStatus.NO


@pytest.mark.integration
@pytest.mark.parametrize("artifact_chunk", [0, 1])
@pytest.mark.parametrize("fileprefix", ["", "snap_000"])
def test_directory_with_non_hdf5_chunk_is_rejected(
    tmp_path, artifact_chunk, fileprefix
):
    """Reject numbered transfer artifacts before or after valid chunks. [AI-Codex]"""
    snap_path, _ = _create_arepo_snapshot_and_catalog(tmp_path)
    snapdir = tmp_path / "snapdir_000"
    snapdir.mkdir()
    snap_path.rename(snapdir / f"snap_000.{1 - artifact_chunk}.hdf5")
    assert (
        GadgetStyleSnapshot.validate_path(snapdir, fileprefix=fileprefix)
        == CandidateStatus.MAYBE
    )

    (snapdir / f"snap_000.{artifact_chunk}.PARTIAL").write_text("incomplete transfer")
    assert (
        GadgetStyleSnapshot.validate_path(snapdir, fileprefix=fileprefix)
        == CandidateStatus.NO
    )


@pytest.mark.integration
@pytest.mark.parametrize("entry", ["directory", "shard", "flat", "decoy"])
def test_catalog_lookup_preserves_parent_path(tmp_path, entry):
    root = tmp_path / "docs-snapshots"
    root.mkdir()
    snapshot, catalog = _create_arepo_snapshot_and_catalog(root)
    if entry == "flat":
        path = snapshot.rename(root / "minimal_TNG_snapshot_z0.hdf5")
        catalog.rename(root / "minimal_TNG_group_z0.hdf5")
    else:
        snapdir = root / "snapdir_000"
        snapdir.mkdir()
        first = snapshot.rename(snapdir / "snap_000.0.hdf5")
        with h5py.File(first, "r+") as shard:
            header = shard["Header"].attrs
            header["NumFilesPerSnapshot"] = 2
            with h5py.File(snapdir / "snap_000.1.hdf5", "w") as empty:
                attrs = empty.create_group("Header").attrs
                attrs.update(header)
                attrs["NumPart_ThisFile"] = np.zeros_like(header["NumPart_ThisFile"])

        # A catalog in a different simulation must never be attached.
        catalog_root = tmp_path / "docs-groupsshots" if entry == "decoy" else root
        groups = catalog_root / "groups_000"
        groups.mkdir(parents=True)
        catalog.rename(groups / "fof_subhalo_tab_000.0.hdf5")
        path = first if entry == "shard" else snapdir

    ds = load(path, units=False)
    if entry == "decoy":
        assert ds.catalog is None
    else:
        assert isinstance(ds.catalog, ArepoCatalog)
        expected = np.repeat([0, 1, 2, ds.misc["unboundID"]], [40, 30, 20, 10])
        np.testing.assert_array_equal(
            ds.data["PartType0"]["GroupID"].compute(), expected
        )


@pytest.mark.integration
def test_halo_field_recipes_are_deferred(tmp_path):
    snap_path, cat_path = _create_arepo_snapshot_and_catalog(tmp_path)
    snap = load(snap_path, catalog=cat_path, units=False)
    particles = snap.data["PartType0"]
    calls = []

    @particles.register_field(name="CenteredID")
    def centered_id(container):
        calls.append(container)
        ids = container["ParticleIDs"]
        return ids - ids.mean()

    first = snap.return_data(haloID=0)["PartType0"]
    second = snap.return_data(haloID=1)["PartType0"]
    assert "CenteredID" in first.keys(withrecipes=False)
    del first["Velocities"]
    assert "Velocities" in second.keys()
    np.testing.assert_array_equal(second["ParticleIDs"].compute(), np.arange(40, 70))
    assert not calls

    result = second["CenteredID"]
    assert second["CenteredID"] is result
    np.testing.assert_array_equal(result.compute(), np.arange(40, 70) - 49.5)
    np.testing.assert_array_equal(first["CenteredID"].compute(), np.arange(40) - 49.5)
    assert len(calls) == 1
    assert calls[0] is particles


@pytest.mark.integration
def test_merged_catalog_exposes_coordinate_aliases(tmp_path):
    snap_path, cat_path = _create_arepo_snapshot_and_catalog(tmp_path)
    snap = load(snap_path, catalog=cat_path, units=False)

    for species, field in (
        ("PartType0", "Coordinates"),
        ("Group", "GroupPos"),
        ("Subhalo", "SubhaloPos"),
    ):
        assert snap.get_coords(species) is snap.data[species][field]


@pytest.mark.integration
def test_reject_catalog_from_a_different_redshift(tmp_path):
    snap_path, cat_path = _create_arepo_snapshot_and_catalog(tmp_path)
    with h5py.File(cat_path, "r+") as catalog:
        catalog["Header"].attrs["Redshift"] = 3.0
        catalog["Header"].attrs["Time"] = 0.25

    with pytest.raises(
        ValueError, match="Redshift mismatch between snapshot and catalog"
    ):
        load(snap_path, catalog=cat_path, units=False)


@pytest.mark.integration
def test_empty_catalog_preserves_snapshot_particles(tmp_path):
    snap_path, cat_path = _create_arepo_snapshot_and_catalog(tmp_path)
    with h5py.File(cat_path, "r+") as catalog:
        del catalog["Group"]
        del catalog["Subhalo"]
        for count in (
            "Ngroups_Total",
            "Ngroups_ThisFile",
            "Nsubgroups_Total",
            "Nsubgroups_ThisFile",
        ):
            catalog["Header"].attrs[count] = 0

    snapshot = load(snap_path, catalog=cat_path, units=False)
    assert isinstance(snapshot.catalog, ArepoCatalog)
    assert "Group" not in snapshot.data
    np.testing.assert_array_equal(
        snapshot.data["PartType0"]["ParticleIDs"].compute(), np.arange(100)
    )


@pytest.mark.integration
@pytest.mark.parametrize("chunksize", ["auto", 25])
@pytest.mark.parametrize("halo_first", [True, False])
def test_scaled_hdf5_slices(tmp_path, monkeypatch, chunksize, halo_first):
    """Halo and ordinary slicing should only read the requested mass rows."""
    path, catalog = _create_arepo_snapshot_and_catalog(tmp_path)
    masses = np.arange(100, dtype="float32")
    with h5py.File(path, "r+") as f:
        del f["PartType0/Masses"]
        f["PartType0/Masses"] = masses

    snap = load(
        path,
        catalog=catalog,
        units=True,
        unitfile={"fields": {"PartType0": {"Masses": "10^10 Msun"}}},
        chunksize=chunksize,
    )
    reads = []
    getitem = h5py.Dataset.__getitem__

    def record(dataset, key):
        result = getitem(dataset, key)
        if dataset.name == "/PartType0/Masses" and result.size:
            reads.append(result.size)
        return result

    monkeypatch.setattr(h5py.Dataset, "__getitem__", record)
    gas = snap.data["PartType0"]
    with snap.file:
        for halo in (halo_first, not halo_first):
            reads.clear()
            if halo:
                selected = snap.return_data(haloID=1)["PartType0"]["Masses"]
            else:
                selected = gas["Masses"][40:70]
            assert not reads
            assert selected.units == snap.ureg.Msun
            actual = selected.magnitude.compute(scheduler="synchronous")
            expected = masses[40:70] * 10**10
            assert selected.dtype == actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual, expected)
            assert sum(reads) == 30

        full = gas["Masses"]
        reads.clear()
        np.testing.assert_array_equal(
            full.magnitude[70:75].compute(scheduler="synchronous"),
            masses[70:75] * 10**10,
        )
        assert sum(reads) == 5
        full.magnitude[41] = 7
        edited = snap.return_data(haloID=1)["PartType0"]["Masses"]
        assert edited.magnitude[1].compute() == 7
