import pytest

from scida.config import get_config
from scida.convenience import find_path


@pytest.mark.integration
def test_find_path_skips_nonexistent_datafolders(tmp_path, monkeypatch):
    """A stale datafolder must not prevent lookup in subsequent folders (#78)."""
    dataset = tmp_path / "snapshots"
    dataset.mkdir()
    monkeypatch.setitem(get_config(), "datafolders", [tmp_path / "missing", tmp_path])
    assert find_path("snapshots") == str(dataset)
    with pytest.raises(ValueError, match="unknown"):
        find_path("missing-snapshot")


@pytest.mark.integration
def test_find_path_expands_home_directory(tmp_path, monkeypatch):
    monkeypatch.setattr("scida.convenience.get_config", dict)
    monkeypatch.setenv("HOME", str(tmp_path))
    target = tmp_path / "simulation"
    target.mkdir()
    assert find_path("~/simulation") == str(target)
