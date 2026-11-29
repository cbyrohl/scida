"""Ideal gas temperatures for neutral and ionized gas cells."""

import dask.array as da
import numpy as np
import pint
import pytest

from scida.customs.arepo.extra_fields import Temperature

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("with_units", [False, True])
def test_temperature_at_fixed_specific_energy(with_units):
    # At 1 (km/s)^2 and hydrogen mass fraction 0.76, the mean particle
    # masses are 1.2195 and 0.6329 proton masses for xe = 0 and 1.
    energy = da.ones(2, chunks=1)
    ureg = None
    if with_units:
        ureg = pint.UnitRegistry()
        energy = energy * (ureg.km / ureg.s) ** 2
    gas = {"ElectronAbundance": da.from_array([0.0, 1.0]), "InternalEnergy": energy}

    temperature = Temperature(gas, ureg=ureg)
    if with_units:
        temperature = temperature.to("K").magnitude

    assert isinstance(temperature, da.Array)
    np.testing.assert_allclose(temperature.compute(), [98.494, 51.117], rtol=1e-5)
