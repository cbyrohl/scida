import numpy as np
import pytest

from scida import load
from scida.customs.arepo.dataset import part_type_num
from tests.testdata_properties import require_testdata_path


@pytest.mark.external
@require_testdata_path("interface", only=["TNG50-4_snapshot"])
def test_areposnapshot_selector_subhalos_realdata(testdatapath):
    snap = load(testdatapath)
    parttype = "PartType1"

    def calculate_pindex_min(uid, parttype=parttype):
        try:
            return uid.min()
        except (AttributeError, ValueError):
            return -21

    def calculate_subhalocount(SubhaloID, parttype=parttype):
        return np.unique(SubhaloID).shape[0]

    def calculate_halocount(GroupID, parttype=parttype, dtype=np.int64):
        return np.unique(GroupID).shape[0]

    def calculate_partcount(SubhaloID, parttype=parttype, dtype=np.int64):
        return SubhaloID.shape[0]

    def calculate_subhaloid(
        SubhaloID, parttype=parttype, fill_value=-21, dtype=np.int64
    ):
        return SubhaloID[0]

    def calculate_haloid(GroupID, parttype=parttype, fill_value=-21, dtype=np.int64):
        return GroupID[0]

    pindextask = snap.map_group_operation(
        calculate_pindex_min, compute=False, nchunks_min=20, objtype="subhalo"
    )
    shcounttask = snap.map_group_operation(
        calculate_subhalocount, compute=False, nchunks_min=20, objtype="subhalo"
    )
    hcounttask = snap.map_group_operation(
        calculate_halocount, compute=False, nchunks_min=20, objtype="subhalo"
    )
    partcounttask = snap.map_group_operation(
        calculate_partcount, compute=False, objtype="subhalo"
    )
    hidtask = snap.map_group_operation(
        calculate_haloid, compute=False, objtype="subhalo"
    )
    sidtask = snap.map_group_operation(
        calculate_subhaloid, compute=False, objtype="subhalo"
    )
    pindex_min = pindextask.compute()
    hcount = hcounttask.compute()
    shcount = shcounttask.compute()
    partcount = partcounttask.compute()
    hid = hidtask.compute()
    sid = sidtask.compute()

    shgrnr = snap.data["Subhalo"]["SubhaloGrNr"].compute()
    assert hid.shape[0] == shgrnr.shape[0]

    sh_pcount = snap.data["Subhalo"]["SubhaloLenType"][
        :, part_type_num(parttype)
    ].compute()
    mask = sh_pcount > 0

    assert np.all(hcount[mask] == 1)
    assert np.all(shcount[mask] == 1)
    assert np.all(hid[mask] == shgrnr[mask])
    assert np.all(sid[mask] == np.arange(sid.shape[0])[mask])

    shoffsets = snap.get_subhalooffsets(parttype)
    assert np.all(pindex_min[mask] == shoffsets[mask])

    shlengths = snap.get_subhalolengths(parttype)
    assert np.all(partcount[mask] == shlengths[mask])
