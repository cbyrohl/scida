import h5py
import numpy as np
import pytest
import zarr
from pint import UnitRegistry

from scida import load
from scida.config import get_config
from scida.interfaces.mixins.units import update_unitregistry
from tests.helpers import DummyTNGFile

pytestmark = pytest.mark.integration


def test_load_cgs(tngfile_dummy):
    ds = load(tngfile_dummy.path, units="cgs")
    with ds.file:
        gas = ds.data["PartType0"]
        assert gas["Coordinates"].units == ds.ureg.cm
        assert gas["Density"].units == ds.ureg.g / ds.ureg.cm**3
        assert gas["StarFormationRate"].units == ds.ureg.g / ds.ureg.s


def test_load_codeunits(tngfile_dummy):
    ds = load(tngfile_dummy.path, units=True)
    with ds.file:
        gas = ds.data["PartType0"]
        assert gas["Coordinates"].units == ds.ureg.code_length
        assert gas["Density"].units == ds.ureg.code_mass / ds.ureg.code_length**3
        assert gas["StarFormationRate"].units == ds.ureg.Msun / ds.ureg.yr
        assert not hasattr(gas["ParticleIDs"], "units")


@pytest.fixture
def snapshot_with_unknown_field(gadgetfile_dummy):
    with h5py.File(gadgetfile_dummy.path, "r+") as file:
        file["PartType0/FieldWithoutUnits"] = [1.0]
    return gadgetfile_dummy.path


def test_missing_units_raise_when_configured(snapshot_with_unknown_field, monkeypatch):
    monkeypatch.setitem(get_config(), "missing_units", "raise")
    with pytest.raises(ValueError, match="Cannot determine units"):
        load(snapshot_with_unknown_field, units=True)


def test_unknown_field_is_reported(snapshot_with_unknown_field, monkeypatch):
    monkeypatch.setitem(get_config(), "missing_units", "warn")
    ds = load(snapshot_with_unknown_field, units=True)
    with ds.file:
        assert ds.missing_units()
        assert ds.data["PartType0"]["FieldWithoutUnits"].units == ds.ureg.unknown


def test_save_writes_cgs_units_to_field_metadata(tngfile_dummy, tmp_path):
    ds = load(tngfile_dummy.path, units="cgs")
    path = tmp_path / "snapshot.zarr"
    with ds.file:
        ds.save(str(path), fields={"PartType0": ["Coordinates", "Density"]})

    root = zarr.open(str(path), mode="r")
    assert root["PartType0/Coordinates"].attrs["units"] == str(ds.ureg.cm)
    assert root["PartType0/Density"].attrs["units"] == str(ds.ureg.g / ds.ureg.cm**3)


def test_tng_coordinates_and_velocities_include_cosmological_scaling(tngfile_dummy):
    with h5py.File(tngfile_dummy.path, "r+") as source:
        source["Header"].attrs.update(Redshift=3.0, Time=0.25, HubbleParam=0.8)
        source["PartType0/Coordinates"][:] = [[8.0, 0.0, 0.0]]
        source["PartType0/Velocities"][:] = [[-70.0, 0.0, 0.0]]

    ds = load(tngfile_dummy.path, units=True)
    with ds.file:
        assert ds.ureg("a").to_base_units().magnitude == pytest.approx(0.25)
        assert ds.ureg("h").to_base_units().magnitude == pytest.approx(0.8)
        gas = ds.data["PartType0"]
        # Coordinates scale as a/h; peculiar velocities scale as sqrt(a).
        x = gas["Coordinates"][0, 0].to("kpc").compute()
        vx = gas["Velocities"][0, 0].to("km/s").compute()
        assert x.magnitude == pytest.approx(2.5)
        assert vx.magnitude == pytest.approx(-35.0)


def test_update_unitregistry():
    ureg = UnitRegistry()
    update_unitregistry("units/general.yaml", ureg)
    ureg.define("h0 = 0.6774")
    ureg.define("code_length = 1.0 * kpc / h0")
    assert np.isclose((1.0 * ureg.Msun).to(ureg.g).magnitude, 1.98847e33)
    assert np.isclose((1.0 * ureg.code_length).to(ureg.kpc).magnitude, 1.0 / 0.6774)


def test_unit_field_slice_reads_selected_rows(tmp_path, monkeypatch):
    snapshot = DummyTNGFile()
    lengths = [12, 0, 0, 0, 0, 0]
    snapshot.header.update(NumPart_ThisFile=lengths, NumPart_Total=lengths)
    for ptype, fields in snapshot.particles.items():
        n = lengths[int(ptype[-1])]
        for name, values in fields.items():
            fields[name] = np.zeros((n, *values.shape[1:]), dtype=values.dtype)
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
