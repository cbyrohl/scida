import logging

import pytest

from scida import load
from tests.testdata_properties import require_testdata_path


@pytest.mark.external
@require_testdata_path("interface", exclude=["gaia", "thor"], exclude_substring=True)
def test_allunitsdiscovered(testdatapath, caplog):
    caplog.set_level(logging.DEBUG)
    ds = load(testdatapath)
    assert (
        "Cannot determine units from neither unit file nor metadata" not in caplog.text
    )
    assert not ds.missing_units()
