import pytest

from scida import ArepoSimulation
from scida.interfaces.mixins.cosmology import CosmologyMixin
from tests.testdata_properties import require_testdata_path


@pytest.mark.external
@require_testdata_path("areposimulation", only=["TNGvariation_simulation"])
def test_areposimulation_load(testdatapath):
    series = ArepoSimulation(testdatapath)
    assert len(series) == 5
    ds = series.get_dataset(redshift=2.0)
    assert ds.header["Redshift"] == pytest.approx(2.0, rel=1e-2)
    assert isinstance(ds, CosmologyMixin)
    assert "PartType0" in ds.data
