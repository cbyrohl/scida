import pytest

from scida.config import combine_configs, merge_dicts_recursively

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("overwrite_keys", {"length": "cm"}),
        ("overwrite_values", {"mass": "kg", "length": "cm"}),
    ],
)
def test_combine_configs_respects_merge_mode(mode, expected):
    base = {"units": {"mass": "kg", "length": "m"}, "threads": 2}
    override = {"units": {"length": "cm"}, "threads": None, "enabled": True}

    assert combine_configs([base, override], mode=mode) == {
        "units": expected,
        "threads": 2,
        "enabled": True,
    }


def test_conflicting_nested_values_report_the_key():
    with pytest.raises(Exception, match=r"Conflict at units\.length"):
        merge_dicts_recursively({"units": {"length": "m"}}, {"units": {"length": "cm"}})


def test_combine_configs_rejects_unrecognized_mode():
    with pytest.raises(ValueError, match="Unknown mode"):
        combine_configs([{}], mode="append")
