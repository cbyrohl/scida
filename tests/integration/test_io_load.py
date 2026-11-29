from io import BytesIO

import dask
import h5py
import numpy as np
import pytest
import requests
import zarr
from astropy.io import fits

import scida
from scida.config import get_config
from scida.io import load
from tests.helpers import DummyGadgetSnapshotFile

pytestmark = pytest.mark.integration


def test_ioload_hdf5flat(tmp_path):
    path = tmp_path / "fields.hdf5"
    with h5py.File(path, "w") as file:
        file["id"] = [7, 3, 2]
        file["mass"] = [1.25, 0.5, 2.75]
    fields, _, handle, _ = load(path)
    with handle:
        np.testing.assert_array_equal(fields["id"].compute(), [7, 3, 2])
        np.testing.assert_array_equal(fields["mass"].compute(), [1.25, 0.5, 2.75])


def test_load_gadget_from_configured_resource(gadgetfile_dummy, monkeypatch):
    resources = {"sample": {"snapshot": {"path": str(gadgetfile_dummy.path)}}}
    monkeypatch.setitem(get_config(), "resources", resources)

    ds = scida.load("sample://snapshot", units=False)

    with ds.file:
        assert ds.header["BoxSize"] == gadgetfile_dummy.header["BoxSize"]
        np.testing.assert_array_equal(
            ds.data["PartType0"]["Coordinates"].compute(),
            gadgetfile_dummy.particles["PartType0"]["Coordinates"],
        )


def test_https_load_reuses_downloaded_snapshot(
    gadgetfile_dummy, monkeypatch, mocker, tmp_path
):
    url = "https://example.invalid/snap_000.hdf5"
    monkeypatch.setitem(get_config(), "download_path", str(tmp_path / "downloads"))
    monkeypatch.setitem(get_config(), "nthreads", 1)
    with h5py.File(gadgetfile_dummy.path, "r+") as snapshot:
        snapshot["PartType0/ParticleIDs"][:] = [73]
    body = gadgetfile_dummy.path.read_bytes()
    response = requests.Response()
    response.status_code = 200
    response.headers["content-length"] = str(len(body))
    response.raw = BytesIO(body)
    get = mocker.patch("scida.convenience.requests.get", return_value=response)

    for _ in range(2):
        ds = scida.load(url, units=False)
        with ds.file:
            np.testing.assert_array_equal(
                ds.data["PartType0"]["ParticleIDs"].compute(), [73]
            )

    get.assert_called_once_with(url, stream=True)


def test_load_fits_binary_table(tmp_path):
    path = tmp_path / "catalog.fits"
    column = fits.Column(name="CX", format="D", array=[-0.25, 0.5])
    fits.BinTableHDU.from_columns([column]).writeto(path)

    ds = scida.load(path, units=False)

    np.testing.assert_array_equal(ds.data["CX"].compute(), [-0.25, 0.5])


@pytest.mark.parametrize("units", [False, True], ids=["unitless", "with-units"])
def test_catalog_zarr_roundtrip(gadgetcatalogfile_dummy, tmp_path, units):
    path = gadgetcatalogfile_dummy.path
    with h5py.File(path, "r+") as catalog:
        catalog["Group/GroupPos"].attrs["units"] = "cm"
        catalog["Group/GroupPos"][:] = [[1.0, 3.0, 5.0]]

    ds = scida.load(path, units=units)
    target = tmp_path / "catalog.zarr"
    with ds.file:
        ds.save(str(target))

    restored = scida.load(target, units=units)
    positions = restored.data["Group"]["GroupPos"]
    if units:
        assert positions.units == restored.ureg.cm
        positions = positions.magnitude
    np.testing.assert_array_equal(positions.compute(), [[1.0, 3.0, 5.0]])
    assert restored.header["Ngroups_Total"] == 1
    np.testing.assert_equal(restored.boxsize, gadgetcatalogfile_dummy.header["BoxSize"])


@pytest.mark.parametrize("extension", ["hdf5", "zarr"])
def test_load_distinguishes_field_paths_with_underscores(tmp_path, extension):
    path = tmp_path / f"input.{extension}"
    if extension == "hdf5":
        with h5py.File(path, "w") as source:
            source["a/b_c"] = [0, 1, 2]
            source["a_b/c"] = [10, 11, 12]
    else:
        source = zarr.open_group(str(path), mode="w")
        source["a/b_c"] = [0, 1, 2]
        source["a_b/c"] = [10, 11, 12]

    dataset = scida.load(path, units=False)
    first, second = dask.compute(dataset["a"]["b_c"], dataset["a_b"]["c"])
    np.testing.assert_array_equal(first, [0, 1, 2])
    np.testing.assert_array_equal(second, [10, 11, 12])

    output = tmp_path / "output.zarr"
    dataset.save(str(output))
    saved = zarr.open_group(str(output), mode="r")
    np.testing.assert_array_equal(saved["a/b_c"][:], [0, 1, 2])
    np.testing.assert_array_equal(saved["a_b/c"][:], [10, 11, 12])


def test_load_distinguishes_fields_with_duplicate_stored_dask_names(tmp_path):
    path = tmp_path / "input.hdf5"
    with h5py.File(path, "w") as source:
        source["first"] = [0, 1, 2]
        source["second"] = [10, 11, 12]
        names = source.create_group("__dask_tokenize__")
        names.attrs["first"] = "stored-name"
        names.attrs["second"] = "stored-name"

    dataset = scida.load(path, units=False)
    first, second = dask.compute(dataset["first"], dataset["second"])
    np.testing.assert_array_equal(first, [0, 1, 2])
    np.testing.assert_array_equal(second, [10, 11, 12])


def test_load_distinguishes_snapshot_prefixes_in_same_directory(tmp_path, monkeypatch):
    monkeypatch.setitem(get_config(), "nthreads", 1)
    snapshot = DummyGadgetSnapshotFile()
    particle_counts = [1, 0, 0, 0, 0, 0]
    snapshot.create_dummyheader(particle_counts)
    snapshot.create_dummyfieldcontainer(particle_counts)
    snapshot.header["NumFilesPerSnapshot"] = 2
    snapshot.header["NumPart_Total"] = [2, 0, 0, 0, 0, 0]

    for prefix, masses in (("snap_000", [0.0, 1.0]), ("snap_001", [10.0, 11.0])):
        for chunk, mass in enumerate(masses):
            snapshot.particles["PartType0"]["Masses"] = np.array([mass])
            snapshot.write(tmp_path / f"{prefix}.{chunk}.hdf5")

    first = scida.load(tmp_path, fileprefix="snap_000", units=False)
    second = scida.load(tmp_path, fileprefix="snap_001", units=False)
    first_masses, second_masses = dask.compute(
        first["PartType0"]["Masses"], second["PartType0"]["Masses"]
    )

    np.testing.assert_array_equal(first_masses, [0.0, 1.0])
    np.testing.assert_array_equal(second_masses, [10.0, 11.0])
