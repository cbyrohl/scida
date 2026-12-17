import dask.array as da
import numpy as np
import pytest

from scida import load

pytestmark = pytest.mark.integration


def test_snapshot_fields_are_loaded_on_access(tngfile_dummy):
    snap = load(tngfile_dummy.path, units=False)
    gas = snap.data["PartType0"]
    count = gas.fieldcount
    assert "Density" in gas.keys()
    assert "Density" not in gas.keys(withrecipes=False)
    assert isinstance(gas["Density"], da.Array)
    assert "Density" in gas.keys(withrecipes=False)
    assert gas.fieldcount == count


def test_registered_field_receives_snapshot_and_unit_registry(tngfile_dummy):
    snap = load(tngfile_dummy.path, units="cgs")

    @snap.register_field("PartType0", name="distance")
    def distance(gas, snap=None, ureg=None):
        assert ureg is snap.ureg
        return gas["Coordinates"][:, 0] + 3 * ureg.cm

    values = snap.data["PartType0"]["distance"]
    np.testing.assert_equal(values.to("cm").compute().magnitude, [3])
