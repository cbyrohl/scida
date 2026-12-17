import pytest

from scida.series import DatasetSeries

pytestmark = pytest.mark.unit


@pytest.fixture
def series():
    series = DatasetSeries.__new__(DatasetSeries)
    series.datasets = [object(), object(), object()]
    series._metadata = {
        0: {"region": "A", "phase": "early", "redshift": 2.0},
        1: {"region": "B", "redshift": 1.0},
        2: {"region": "A", "phase": "late", "redshift": 0.0},
    }
    return series


def test_unique_text_match(series):
    assert series.get_dataset(region="B") is series[1]
    assert series.get_dataset(region="A", phase="late") is series[2]


def test_multiple_exact_matches_are_ambiguous(series):
    with pytest.raises(ValueError, match="Ambiguous"):
        series.get_dataset(region="A")


def test_no_exact_match(series):
    with pytest.raises(ValueError, match="No candidate"):
        series.get_dataset(region="C")


def test_numeric_tolerance_still_applies_to_unique_text_match(series):
    assert series.get_dataset(region="B", redshift=1.001) is series[1]
    with pytest.raises(ValueError, match="tolerance"):
        series.get_dataset(region="B", redshift=1.5)
