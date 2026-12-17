import pytest

from scida.config import (
    get_config,
    get_config_fromfile,
    get_config_fromfiles,
    get_simulationconfig,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def config_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("SCIDA_CONFIG_PATH", raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path / ".config" / "scida"


def test_first_load_copies_packaged_default(config_home, monkeypatch):
    monkeypatch.delenv("SCIDA_CACHE_PATH", raising=False)

    with pytest.warns(UserWarning, match="Using default configuration"):
        config = get_config(reload=True)

    saved = get_config_fromfile(str(config_home / "config.yaml"))
    assert config["cache_path"] == saved["cache_path"]
    assert saved["copied_default"] is True


def test_load_multiple_packaged_configs(config_home):
    config = get_config_fromfiles(["config.yaml", "units/gadget_cosmological.yaml"])
    assert "cache_path" in config
    assert "units" in config


def test_simulation_overrides_preserve_unrelated_definitions(config_home, tmp_path):
    config_home.mkdir(parents=True)
    # A project config supplies the base simulation definitions.
    (tmp_path / "simulations.yaml").write_text(
        "data:\n  Original: {box: 1}\n  Shared: {box: 2}\n"
    )
    (config_home / "config.yaml").write_text(
        "data:\n  FromConfig: {box: 3}\n  Shared: {box: 4}\n"
    )
    (config_home / "simulations.yaml").write_text(
        "data:\n  Extra: {box: 5}\n  Shared: {size: 6}\n"
    )
    get_config(reload=True)

    assert get_simulationconfig()["data"] == {
        "Original": {"box": 1},
        "FromConfig": {"box": 3},
        "Extra": {"box": 5},
        "Shared": {"size": 6},
    }
