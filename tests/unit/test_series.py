import pytest

from scida.series import DatasetSeries, delay_init

pytestmark = pytest.mark.unit


@pytest.fixture
def series():
    # Selection operates on the in-memory index built by the I/O constructor.
    series = DatasetSeries.__new__(DatasetSeries)
    series.names = ["early", "middle", "late"]
    series.datasets = [object() for _ in series.names]
    series._metadata = {
        0: {"redshift": 4.0, "time": 0.2, "region": "A"},
        1: {"redshift": 2.0, "time": 1 / 3, "region": "B"},
        2: {"redshift": 0.0, "time": 1.0, "region": "A"},
    }
    return series


@pytest.mark.parametrize(
    "selector",
    [{"index": 1}, {"snapshot": 1}, {"snap": 1}, {"name": "middle"}],
)
def test_select_series_member(series, selector):
    assert series.get_dataset(**selector) is series[1]


def test_select_nearest_member_with_matching_metadata(series):
    # The overall nearest snapshot is in region B. Among A's snapshots, z=4
    # is closer than z=0 and is within the requested relative tolerance.
    assert series.get_dataset(region="A", redshift=2.25, reltol=0.8) is series[0]


def test_select_skips_nan_only_in_requested_metadata(series):
    series.metadata[0]["redshift"] = float("nan")

    assert series.get_dataset(redshift=2.0) is series[1]
    assert series.get_dataset(time=0.2) is series[0]
    with pytest.raises(ValueError, match="tolerance"):
        series.get_dataset(redshift=2.5)


def test_nan_excludes_member_before_comparing_other_properties(series):
    series.metadata[0].update(time=1 / 3, redshift=float("nan"))
    series.metadata[2]["redshift"] = float("nan")

    assert series.get_dataset(time=1 / 3, redshift=2.0) is series[1]
    with pytest.raises(ValueError, match="No candidate"):
        series.get_dataset(region="A", redshift=2.0)


@pytest.mark.parametrize(
    "selector, message",
    [
        ({}, "Specify index/name"),
        ({"index": 0, "snap": 1}, "Multiple aliases"),
        ({"snap": 0, "snapshot": 1}, "Multiple aliases"),
        ({"name": "missing"}, "Name missing not found"),
        ({"redshift": 2.5}, "tolerance"),
        ({"redshift": 0.0, "time": 0.2}, "Ambiguous"),
        ({"unavailable": 1}, "No candidate"),
    ],
)
def test_reject_invalid_series_selection(series, selector, message):
    with pytest.raises(ValueError, match=message):
        series.get_dataset(**selector)


def test_delayed_dataset_initializes_once_on_demand():
    calls = []

    class Snapshot:
        def __init__(self, index, *, units):
            calls.append(index)
            self.units = units

        @classmethod
        def is_snapshot(cls):
            return True

    lazy_snapshot = delay_init(Snapshot)
    first = lazy_snapshot(1, units="cgs")
    second = lazy_snapshot(2, units="code")

    assert "Lazy" in repr(first)
    assert getattr(first, "_repr_html_", None) is None
    assert first.is_snapshot()
    assert calls == []

    assert first.units == "cgs"
    assert first.units == "cgs"
    assert calls == [1]
    second.evaluate_lazy()
    assert calls == [1, 2]
    assert second.units == "code"
