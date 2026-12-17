import pathlib

import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM

from scida import load
from scida.customs.gadgetstyle.dataset import GadgetStyleSnapshot
from tests.testdata_properties import require_testdata, require_testdata_path


@pytest.mark.external
@require_testdata_path("interface", only=["TNG50-4_snapshot"])
def test_interface_load(testdatapath):
    snp = GadgetStyleSnapshot(testdatapath)
    assert snp.file is not None


@pytest.mark.external
@require_testdata_path("interface", only=["TNG50-4_snapshot"])
def test_snapshot_load_usecache(testdatapath, cachedir, monkeypatch):
    """A second load reuses the virtual HDF5 cache instead of rebuilding it."""
    import scida.io._base as io_base

    builds = []
    create = io_base.create_mergedhdf5file

    def record_build(*args, **kwargs):
        builds.append(args[0])
        return create(*args, **kwargs)

    monkeypatch.setattr(io_base, "create_mergedhdf5file", record_build)
    first = GadgetStyleSnapshot(testdatapath)
    assert len(builds) == 1
    cachefile = first.file.filename
    first.file.close()

    def fail(*args, **kwargs):
        raise AssertionError("cache was rebuilt instead of reused")

    monkeypatch.setattr(io_base, "create_mergedhdf5file", fail)
    second = GadgetStyleSnapshot(testdatapath)
    assert second.file is not None
    assert second.file.filename == cachefile


@pytest.mark.external
@require_testdata("areposnapshot", only=["TNG50-1_snapshot_z0_minimal"])
def test_areposnapshot_load(testdata_areposnapshot):
    snp = testdata_areposnapshot
    expected_types = {"PartType" + str(i) for i in range(6)}
    overlap = set(snp.data.keys()) & expected_types
    assert len(overlap) >= 5
    assert snp["PartType0"]["Coordinates"].shape[1] == 3


@pytest.mark.external
@require_testdata(
    "illustrissnapshot_withcatalog", exclude=["z127"], exclude_substring=True
)
def test_areposnapshot_load_withcatalog(testdata_illustrissnapshot_withcatalog):
    snp = testdata_illustrissnapshot_withcatalog
    parttypes = {
        "PartType0",
        "PartType1",
        "PartType3",
        "PartType4",
        "PartType5",
        "Group",
        "Subhalo",
    }
    overlap = set(snp.data.keys()) & parttypes
    assert len(overlap) == 7


@pytest.mark.external
@require_testdata("areposnapshot_withcatalog")
def test_areposnapshot_load_withcatalogandunits(testdata_areposnapshot_withcatalog):
    snp = testdata_areposnapshot_withcatalog
    assert snp.file is not None


@pytest.mark.external
@require_testdata_path("interface", only=["TNG50-1_snapshot_z3_minimal"])
def test_discover_groupcatalog(testdatapath):
    ds = load(testdatapath)
    assert ds.catalog is not None


@pytest.mark.external
@require_testdata_path("series", only=["TNG50-4"])
def test_discover_groupcatalog2(testdatapath):
    p = pathlib.Path(testdatapath)
    path = p / "output" / "snapdir_099" / "snap_099.0.hdf5"
    ds = load(path)
    assert ds.catalog is not None


@pytest.mark.external
@require_testdata_path("interface", only=["TNG50-1_snapshot_z3_minimal"])
def test_aliases_bydefault(testdatapath):
    ds = load(testdatapath)
    d = ds.data
    assert d["PartType0"] == d["gas"]
    assert d["PartType1"] == d["dm"]
    if "PartType2" in d:
        assert d["PartType2"] == d["lowres"]
    assert d["PartType3"] == d["tracers"]
    assert d["PartType4"] == d["stars"]
    assert d["PartType5"] == d["bh"]


@pytest.mark.external
@require_testdata_path("interface", only=["TNG50-4_snapshot"])
def test_simulation_tng50(testdatapath):
    """Verify TNG50 unit conversions against cosmological expectations."""
    snp = load(testdatapath, units="cgs")
    cosmology: FlatLambdaCDM = snp.cosmology
    ureg = snp.unitregistry
    vol = np.prod(snp.boxsize) / cosmology.h**3 * ureg.kpc**3
    dens = (cosmology.Om0 - cosmology.Ob0) * cosmology.critical_density0
    dens = dens.value * ureg(dens.unit.to_string("ogip"))
    boxmass = vol * dens
    nparts = snp.header["NumPart_Total"][1]
    massperparticle = snp.header["MassTable"][1]
    partmass = nparts * massperparticle * 1e10 * ureg("Msun") / ureg("h")
    assert np.isclose(boxmass.to("Msun"), partmass.to("Msun"), rtol=1e-4)
    maxpos = snp.data["PartType0"]["Coordinates"].max()
    assert np.isclose(maxpos.to("Mpc").compute().magnitude, 35 / snp.cosmology.h)
