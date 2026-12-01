import logging
from unittest.mock import patch

import pytest

from scida import ArepoSimulation, load
from tests.helpers import DummyGadgetSnapshotFile

pytestmark = pytest.mark.integration


@pytest.fixture
def simulation_path(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    # Creation order and lexical order both differ from snapshot number order.
    for number, redshift in [(10, 0.0), (2, 2.0)]:
        dummy = DummyGadgetSnapshotFile()
        dummy.header.update(
            Git_commit=b"example",
            NumFilesPerSnapshot=1,
            Time=1 / (1 + redshift),
            Redshift=redshift,
        )
        dummy.write(output / f"snap_{number}.hdf5")
    return tmp_path


@pytest.mark.parametrize("subfolder", ["", "output"], ids=["simulation", "output"])
def test_load_series_from_simulation_or_output(simulation_path, subfolder):
    """Issue #88. Either path should find the same ordered snapshots."""
    series = load(simulation_path / subfolder, units=False)

    assert isinstance(series, ArepoSimulation)
    assert len(series) == 2
    assert series.get_dataset(z=2.0) is series[0]
    assert series.get_dataset(t=1.0) is series[1]
    assert "Lazy" in repr(series[0])
    assert series[0].header["Redshift"] == 2.0
    assert "Lazy" in repr(series[1])


def test_reopen_series_uses_cached_metadata(simulation_path, caplog):
    caplog.set_level(logging.INFO, logger="scida.series")
    first = ArepoSimulation(simulation_path)
    assert "Have not cached this data series" in caplog.text
    caplog.clear()

    with patch("scida.series.load_metadata") as read_metadata:
        reopened = ArepoSimulation(simulation_path)
        read_metadata.assert_not_called()

    assert "Have not cached this data series" not in caplog.text
    assert reopened.metadata == first.metadata
    assert reopened.get_dataset(redshift=0.0) is reopened[1]
