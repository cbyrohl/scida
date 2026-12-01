import pytest

from scida import load


@pytest.mark.network
def test_load_https(cachedir):
    url = "https://github.com/cbyrohl/scida/releases/download/testdata-v1/minimal_TNG50-4_snapshot_z0.hdf5"
    obj = load(url)
    assert obj.file is not None
    assert obj.data is not None
