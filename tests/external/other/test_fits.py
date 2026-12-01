import pytest

from scida import load
from tests.testdata_properties import require_testdata_path


@pytest.mark.external
@require_testdata_path("fits", only=["SDSS_DR16_fits"])
def test_fitsdataset(testdatapath):
    path = testdatapath

    ds = load(path)
    assert "CX" in ds.data
