import logging

import dask.array as da
import numpy as np
import pytest

from scida import load
from tests.testdata_properties import require_testdata_path


@pytest.mark.external
@require_testdata_path("interface", only=["TNG50-4_snapshot"])
def test_grouped_mass_matches_tng_catalog(testdatapath):
    snp = load(testdatapath, units=True)
    g = snp.grouped("Masses")
    boundmass = g.sum().evaluate().sum()
    boundmass2 = da.sum(
        snp.data["PartType0"]["Masses"][: np.sum(snp.get_grouplengths())]
    ).compute()
    assert boundmass.units == boundmass2.units
    assert np.isclose(boundmass, boundmass2)
    h_bhmass = (
        snp.grouped("BH_Mass", objtype="halos", parttype="PartType5").sum().evaluate()
    )
    h_bhmass_true = snp.data["Group"]["GroupBHMass"].compute()
    v1, v2 = h_bhmass.magnitude, h_bhmass_true.magnitude
    assert np.allclose(v1, v2)


@pytest.mark.external
@require_testdata_path("interface", only=["TNG50-4_snapshot"])
def test_interface_groupedoperations_subhalo(testdatapath):
    snp = load(testdatapath)
    sh_bhmass = (
        snp.grouped("BH_Mass", objtype="subhalos", parttype="PartType5")
        .sum()
        .evaluate()
    )
    sh_bhmass_true = snp.data["Subhalo"]["SubhaloBHMass"].compute()
    v1, v2 = sh_bhmass.magnitude, sh_bhmass_true.magnitude
    assert np.allclose(v1, v2)
    dmparticle_mass = snp.header["MassTable"][1] * snp.ureg("code_mass")
    ones = np.ones(snp.data["PartType1"]["Coordinates"].shape[0]) * dmparticle_mass
    sh_dmmass = (
        snp.grouped(ones, objtype="subhalos", parttype="PartType1").sum().evaluate()
    )
    sh_dmmass_true = (
        snp.data["Subhalo"]["SubhaloLenType"][:, 1].compute() * dmparticle_mass
    )
    v1, v2 = sh_dmmass.magnitude, sh_dmmass_true.magnitude
    assert np.allclose(v1, v2)


@pytest.mark.external
@require_testdata_path("interface", only=["TNG50-4_snapshot"])
def test_default_recipes(testdatapath):
    obj = load(testdatapath)
    T = obj.data["PartType0"]["Temperature"][0].compute()
    v1 = T.to_base_units().magnitude
    obj2 = load(testdatapath, units=False)
    v2 = obj2.data["PartType0"]["Temperature"][0].compute()
    assert np.allclose(v1, v2)


@pytest.mark.external
@require_testdata_path("interface", only=["TNG50-4_snapshot"])
def test_allunitsdiscovered(testdatapath, caplog):
    caplog.set_level(logging.DEBUG)
    load(testdatapath)
    assert (
        "Cannot determine units from neither unit file nor metadata" not in caplog.text
    )
