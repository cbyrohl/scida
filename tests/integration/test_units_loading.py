import logging

import h5py
import numpy as np
import pytest

from scida.config import get_config
from scida.convenience import load
from tests.helpers import DummyTNGFile


@pytest.mark.integration
def test_unit_field_slice_reads_selected_rows(tmp_path, monkeypatch):
    snapshot = DummyTNGFile()
    lengths = [12, 0, 0, 0, 0, 0]
    snapshot.create_dummyheader(lengths)
    snapshot.create_dummyfieldcontainer(lengths)
    gas = snapshot.particles["PartType0"]
    gas["Coordinates"] = np.arange(36, dtype="float32").reshape(12, 3)
    gas["Masses"] = np.arange(12, dtype="float32")
    snapshot.write(tmp_path / "snapshot.hdf5")
    ds = load(snapshot.path, units=True)

    reads = {}
    getitem = h5py.Dataset.__getitem__

    def record_selection(dataset, key):
        result = getitem(dataset, key)
        if (
            dataset.name in ("/PartType0/Coordinates", "/PartType0/Masses")
            and result.size
        ):
            reads.setdefault(dataset.name, []).append(result.shape[0])
        return result

    monkeypatch.setattr(h5py.Dataset, "__getitem__", record_selection)
    for name, unit in [
        ("Coordinates", ds.ureg.code_length),
        ("Masses", ds.ureg.code_mass),
    ]:
        field = ds.data["PartType0"][name][5:6]
        np.testing.assert_array_equal(field.magnitude.compute(), gas[name][5:6])
        assert field.units == unit
        assert field.dtype == gas[name].dtype
        assert reads[f"/PartType0/{name}"] == [1]


@pytest.mark.integration
def test_load_cgs(tngfile_dummy):
    p = tngfile_dummy.path
    ds = load(p, units="cgs")
    u = ds.ureg
    ptype = "PartType0"
    gas = ds.data[ptype]
    coords = gas["Coordinates"]
    assert coords.units == u.cm
    dens = gas["Density"]
    assert dens.units == u.g / u.cm**3
    sfr = gas["StarFormationRate"]
    assert sfr.units == u.g / u.s


@pytest.mark.integration
def test_load_codeunits(tngfile_dummy):
    p = tngfile_dummy.path
    ds = load(p, units=True)
    u = ds.ureg
    if "code_velocity" not in u:
        u.define("code_velocity = 1.0 * cm/s")
    if "code_length" not in u:
        u.define("code_length = 1.0 * cm")
    if "code_mass" not in u:
        u.define("code_mass = 1.0 * g")
    ptype = "PartType0"
    gas = ds.data[ptype]
    coords = gas["Coordinates"]
    assert coords.units == u.code_length
    dens = gas["Density"]
    assert dens.units == u.code_mass / u.code_length**3
    code_time = u.code_velocity / u.code_length
    sfr = gas["StarFormationRate"]
    assert sfr.units != u.code_mass / code_time
    assert sfr.units == u.Msun / u.yr
    assert not hasattr(gas["ParticleIDs"], "units")


@pytest.mark.integration
def test_missingunits(monkeypatch, gadgetfile_dummy, caplog):
    p = gadgetfile_dummy.path
    with h5py.File(p, "r+") as f:
        f["PartType0"]["FieldWithoutUnits"] = np.ones(1)
    monkeypatch.setenv("SCIDA_MISSING_UNITS", "raise")
    get_config(reload=True)
    with pytest.raises(ValueError) as exc_info:
        load(str(p), units=True)
    assert "Cannot determine units" in str(exc_info.value)
    monkeypatch.setenv("SCIDA_MISSING_UNITS", "warn")
    get_config(reload=True)
    caplog.set_level(logging.DEBUG)
    load(str(p), units=True)
    assert "Cannot determine units" in caplog.text
    caplog.clear()
    monkeypatch.setenv("SCIDA_MISSING_UNITS", "ignore")
    get_config(reload=True)
    load(str(p), units=True)
    assert "Cannot determine units" not in caplog.text


@pytest.mark.integration
def test_save_units_roundtrip(tngfile_dummy, tmp_path):
    """Units saved to zarr metadata should survive a save-reload cycle."""
    import zarr

    p = tngfile_dummy.path
    ds = load(p, units="cgs")
    ptype = "PartType0"
    orig_coord_units = str(ds.data[ptype]["Coordinates"].units)
    orig_density_units = str(ds.data[ptype]["Density"].units)

    zarr_path = str(tmp_path / "roundtrip.zarr")
    ds.save(zarr_path)

    # Verify units were written to zarr metadata
    root = zarr.open(zarr_path, mode="r")
    assert root[ptype]["Coordinates"].attrs["units"] == orig_coord_units
    assert root[ptype]["Density"].attrs["units"] == orig_density_units


@pytest.mark.integration
def test_check_missingunits(monkeypatch, gadgetfile_dummy, caplog):
    p = gadgetfile_dummy.path
    with h5py.File(p, "r+") as f:
        f["PartType0"]["FieldWithoutUnits"] = np.ones(1)
    ds = load(str(p), units=True)
    assert ds.missing_units(), "Expected missing units"
    print(ds)
