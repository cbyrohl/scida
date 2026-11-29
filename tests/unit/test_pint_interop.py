import dask.array as da
import numpy as np
import pytest
from pint import UnitRegistry

from scida.fields import FieldContainer


@pytest.mark.unit
def test_chunked_cgs_conversion_before_and_after_compute():
    ureg = UnitRegistry(system="cgs")
    ureg.define("halfmeter = 0.5 * meter")
    values = da.from_array([1.0, 2.0], chunks=1) * ureg.halfmeter

    for result in (values.to_base_units().compute(), values.compute().to_base_units()):
        assert result.units == ureg.centimeter
        np.testing.assert_allclose(result.magnitude, [50, 100])


@pytest.mark.unit
def test_field_container_discovers_registry_from_quantity():
    ureg = UnitRegistry()
    fields = FieldContainer()
    fields["velocity"] = da.ones(2) * ureg.meter / ureg.second
    assert fields.get_ureg() is ureg
