import pytest

from tests.helpers import DummyGadgetCatalogFile, DummyGadgetSnapshotFile, DummyTNGFile


@pytest.fixture
def gadgetfile_dummy(tmp_path):
    dummy = DummyGadgetSnapshotFile()
    dummy.write(tmp_path / "dummy_gadgetfile.hdf5")
    return dummy


@pytest.fixture
def tngfile_dummy(tmp_path):
    dummy = DummyTNGFile()
    dummy.write(tmp_path / "dummy_tngfile.hdf5")
    return dummy


@pytest.fixture
def gadgetcatalogfile_dummy(tmp_path):
    dummy = DummyGadgetCatalogFile()
    dummy.write(tmp_path / "dummy_gadgetcatalogfile.hdf5")
    return dummy


@pytest.fixture(scope="session")
def config_home_dir(tmp_path_factory):
    home = tmp_path_factory.mktemp("scida-home")
    config_dir = home / ".config" / "scida"
    config_dir.mkdir(parents=True)
    (config_dir / "config.yaml").write_text(
        "datafolders: []\nmissing_units: warn\nnthreads: 1\n"
    )
    return home


@pytest.fixture(autouse=True)
def isolate_dataset_config(cachedir, config_home_dir, monkeypatch):
    """Use a fresh cache and an isolated config for every synthetic dataset."""
    monkeypatch.setenv("HOME", str(config_home_dir))
    monkeypatch.delenv("SCIDA_CONFIG_PATH", raising=False)
