import logging

import pytest

import scida.config

logging.getLogger("numba").setLevel(logging.WARNING)


@pytest.fixture
def cachedir(monkeypatch, tmp_path_factory):
    """Give each dataset test its own cache and restore global config on teardown."""
    path = tmp_path_factory.mktemp("cache")
    monkeypatch.setenv("SCIDA_CACHE_PATH", str(path))
    monkeypatch.setattr(scida.config, "_conf", {})
    return path
