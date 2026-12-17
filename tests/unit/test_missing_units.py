import logging

import pytest

from scida.interfaces.mixins.units import check_missing_units

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("policy, logs_field", [("warn", True), ("ignore", False)])
def test_missing_unit_policy_controls_field_diagnostic(caplog, policy, logs_field):
    path = "/PartType0/NewField"
    with caplog.at_level(logging.DEBUG, logger="scida.interfaces.mixins.units"):
        assert not check_missing_units(None, policy, path)

    assert any(path in message for message in caplog.messages) == logs_field
