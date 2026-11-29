"""Particle selection and reductions on a small, in-memory Arepo catalog."""

import dask.array as da
import numpy as np
import pint
import pytest

from scida.customs.arepo.dataset import ArepoSnapshot
from scida.fields import FieldContainer

pytestmark = pytest.mark.unit


def particle_counts(gas, stars):
    counts = np.zeros((len(gas), 6), dtype=np.int64)
    counts[:, 0] = gas
    counts[:, 4] = stars
    return da.from_array(counts)


@pytest.fixture
def snapshot():
    """Three halos with different mixtures of gas, stars, and subhalos."""
    # Use the same field layout as the loader, without opening a snapshot.
    snap = object.__new__(ArepoSnapshot)
    snap.catalog = FieldContainer(containers=["Group", "Subhalo"])
    snap.data = FieldContainer(containers=["PartType0", "PartType4"])
    snap.data["Group"] = snap.catalog["Group"]
    snap.data["Subhalo"] = snap.catalog["Subhalo"]
    snap._grouplengths = {}
    snap._subhalolengths = {}
    snap._subhalooffsets = {}

    groups = snap.data["Group"]
    groups["GroupLenType"] = particle_counts([3, 4, 0], [1, 2, 1])
    groups["GroupOffsetsType"] = particle_counts([0, 3, 7], [0, 1, 3])
    groups["GroupFirstSub"] = da.from_array([0, 1, -1])
    groups["GroupNsubs"] = da.from_array([1, 2, 0])
    subs = snap.data["Subhalo"]
    subs["SubhaloGrNr"] = da.from_array([0, 1, 1])
    subs["SubhaloLenType"] = particle_counts([2, 1, 2], [1, 1, 0])

    snap.data["PartType0"]["ParticleIDs"] = da.arange(10, 19, chunks=2)
    snap.data["PartType0"]["Masses"] = da.arange(1, 10, chunks=2)
    snap.data["PartType4"]["ParticleIDs"] = da.arange(20, 25, chunks=2)
    return snap


@pytest.mark.parametrize(
    ("selection", "gas", "stars"),
    [
        ({"haloID": 1}, [13, 14, 15, 16], [21, 22]),
        ({"haloID": 2}, [], [23]),
        ({"subhaloID": 2}, [14, 15], []),
        ({"haloID": 1, "localSubhaloID": 1}, [14, 15], []),
    ],
)
def test_selection_by_particle_type(snapshot, selection, gas, stars):
    original = snapshot.data
    selected = snapshot.return_data(**selection)
    np.testing.assert_array_equal(selected["PartType0"]["ParticleIDs"].compute(), gas)
    np.testing.assert_array_equal(selected["PartType4"]["ParticleIDs"].compute(), stars)
    np.testing.assert_array_equal(selected["Group"]["GroupNsubs"].compute(), [1, 2, 0])
    assert snapshot.data is original


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="The unbound slice currently drops the last particle of each type.",
)
def test_unbound_selection_includes_the_tail(snapshot):
    selected = snapshot.return_data(unbound=True)
    np.testing.assert_array_equal(
        selected["PartType0"]["ParticleIDs"].compute(), [17, 18]
    )
    np.testing.assert_array_equal(selected["PartType4"]["ParticleIDs"].compute(), [24])


@pytest.mark.parametrize(
    ("selection", "error"),
    [
        ({"haloID": 0, "subhaloID": 0}, "haloID and subhaloID"),
        ({"unbound": True, "haloID": 0}, "and unbound particles"),
        ({"localSubhaloID": 0}, "without haloID"),
        ({"haloID": 1, "localSubhaloID": 2}, "exceeds number of subhalos"),
    ],
)
def test_invalid_selection(snapshot, selection, error):
    with pytest.raises(ValueError, match=error):
        snapshot.return_data(**selection)


@pytest.mark.parametrize(
    ("objtype", "expected"),
    [("halo", [6, 22, 0]), ("subhalo", [3, 4, 11])],
)
def test_grouped_sum_uses_only_member_particles(snapshot, objtype, expected):
    result = snapshot.grouped("Masses", objtype=objtype).sum().evaluate(compute=False)
    assert isinstance(result, da.Array)
    np.testing.assert_array_equal(result.compute(), expected)


def test_grouped_operations_chain_within_each_halo(snapshot):
    grouped = snapshot.grouped("Masses")
    np.testing.assert_array_equal(grouped.half().sum().evaluate(nmax=2), [4, 10])
    np.testing.assert_array_equal(grouped.sum().evaluate(idxlist=[0, 2]), [6, 0])


def test_grouped_vector_result_and_empty_halo_fill(snapshot):
    def bounds(masses, fieldnames="Masses", fill_value=-1):
        return np.array([np.min(masses), np.max(masses)])

    result = snapshot.grouped().apply(bounds).evaluate()
    np.testing.assert_array_equal(result, [[1, 3], [4, 7], [-1, -1]])


def test_grouped_custom_reduction_combines_fields(snapshot):
    gas = snapshot.data["PartType0"]
    gas["MetalFraction"] = da.from_array([0, 0.5, 1, 0.5, 0, 1, 0.5, 0, 1], chunks=2)

    def metal_mass(mass, fraction, fieldnames=("Masses", "MetalFraction")):
        return mass * fraction

    result = snapshot.grouped().apply(metal_mass).sum().evaluate()
    np.testing.assert_array_equal(result, [4, 11.5, 0])
    precomputed = gas["Masses"] * gas["MetalFraction"]
    np.testing.assert_array_equal(
        snapshot.grouped(precomputed).sum().evaluate(), result
    )


def test_map_group_operation_respects_explicit_shape(snapshot):
    def summarize(ParticleIDs, shape=(2,), fill_value=-1):
        return np.array([ParticleIDs.size, ParticleIDs[0]])

    result = snapshot.map_group_operation(summarize, compute=True)
    np.testing.assert_array_equal(result, [[3, 10], [4, 13], [-1, -1]])


def test_grouped_shape_inference_warns_for_too_short_probe(snapshot, caplog):
    def third_mass(masses, fieldnames="Masses"):
        return masses[2]

    result = snapshot.grouped().apply(third_mass).evaluate(nmax=2)
    assert "Exception during shape inference" in caplog.text
    np.testing.assert_array_equal(result, [3, 6])


def test_map_catalog_quantity_to_particles_across_chunk_boundaries(snapshot):
    ureg = pint.UnitRegistry()
    rate_unit = ureg.g / ureg.s
    snapshot.data["Group"]["GroupSFR"] = (
        da.from_array([1.5, 2.5, 3.5], chunks=1) * rate_unit
    )
    gas = snapshot.data["PartType0"]
    gas["uid"] = da.arange(9, chunks=2)

    snapshot.add_groupquantity_to_particles("GroupSFR")
    rates = gas["GroupSFR"].compute()
    assert rates.units == rate_unit
    np.testing.assert_array_equal(
        rates.magnitude, [1.5, 1.5, 1.5, 2.5, 2.5, 2.5, 2.5, -1, -1]
    )
