import os

import dask
import h5py
import numpy as np
import pytest

from scida import load

pytestmark = pytest.mark.integration


def write_particles(path, offset=0, saved_names=False):
    ids = np.arange(6) + offset
    with h5py.File(path, "w") as file:
        group = file.create_group("PartType0")
        group["Masses"] = 10 * ids
        group["Coordinates"] = np.column_stack([ids, ids + 20, ids + 40])
        if saved_names:
            group["ParticleIDs"] = ids
            attrs = file.create_group("__dask_tokenize__").attrs
            attrs["PartType0/Masses"] = "saved-masses"
            # Same shape, dtype, chunk layout and saved name as Masses.
            attrs["PartType0/ParticleIDs"] = "saved-masses"
            attrs["PartType0/Coordinates"] = "saved-coordinates"


def test_hdf5_dataframe_selected_components_are_lazy(tmp_path, monkeypatch):
    path = tmp_path / "particles.hdf5"
    write_particles(path)
    reads = []
    getitem = h5py.Dataset.__getitem__

    def record_reads(dataset, key, *args, **kwargs):
        values = getitem(dataset, key, *args, **kwargs)
        if dataset.name.startswith("/PartType0/") and np.size(values):
            reads.append(dataset.name)
        return values

    monkeypatch.setattr(h5py.Dataset, "__getitem__", record_reads)
    with dask.config.set({"array.chunk-size": "32 B"}):
        dataset = load(path, units=False)
        particles = dataset.data["PartType0"]
        frame = particles.get_dataframe(["Coordinates2", "Masses"])
    assert list(frame.columns) == ["Coordinates2", "Masses"]
    assert frame.npartitions > 1
    assert reads == []

    values = frame.compute(scheduler="synchronous")
    np.testing.assert_array_equal(values["Coordinates2"], np.arange(6) + 40)
    np.testing.assert_array_equal(values["Masses"], np.arange(6) * 10)
    assert set(reads) == {"/PartType0/Coordinates", "/PartType0/Masses"}


def test_hdf5_dataframes_with_matching_saved_names_compute_together(tmp_path):
    frames = []
    for offset in [0, 100]:
        path = tmp_path / f"particles_{offset}.hdf5"
        write_particles(path, offset, saved_names=True)
        frames.append(load(path, units=False).data["PartType0"].dataframe)

    first, second = dask.compute(*frames, scheduler="synchronous")
    for table, offset in [(first, 0), (second, 100)]:
        ids = np.arange(6) + offset
        np.testing.assert_array_equal(table["Masses"], ids * 10)
        np.testing.assert_array_equal(table["ParticleIDs"], ids)
        np.testing.assert_array_equal(table["Coordinates1"], ids + 20)


def test_hdf5_dataframe_same_source_different_auto_chunks(tmp_path):
    path = tmp_path / "particles.hdf5"
    write_particles(path, saved_names=True)
    frames = []
    for chunk_size in ["16 B", "32 B"]:
        with dask.config.set({"array.chunk-size": chunk_size}):
            particles = load(path, units=False).data["PartType0"]
            frames.append(particles.get_dataframe(["Masses"]))
    assert frames[0].npartitions != frames[1].npartitions
    for table in dask.compute(*frames, scheduler="synchronous"):
        np.testing.assert_array_equal(table["Masses"], np.arange(6) * 10)


def test_hdf5_dataframe_open_before_atomic_replacement(tmp_path):
    path = tmp_path / "particles.hdf5"
    replacement = tmp_path / "next.hdf5"
    write_particles(path, saved_names=True)
    old = load(path, units=False).data["PartType0"].get_dataframe(["Masses"])
    write_particles(replacement, offset=100, saved_names=True)
    try:
        replacement.replace(path)
    except PermissionError:
        if os.name == "nt":
            pytest.skip("Windows filesystem prevents replacing an open HDF5 file")
        raise
    new = load(path, units=False).data["PartType0"].get_dataframe(["Masses"])

    before, after = dask.compute(old, new, scheduler="synchronous")
    np.testing.assert_array_equal(before["Masses"], np.arange(6) * 10)
    np.testing.assert_array_equal(after["Masses"], (100 + np.arange(6)) * 10)
