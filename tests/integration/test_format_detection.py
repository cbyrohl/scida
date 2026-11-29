import h5py
import numpy as np
import pytest

from scida import discovertypes
from scida.customs.arepo.dataset import ArepoSnapshot
from scida.customs.arepo.series import ArepoSimulation
from scida.customs.swift.dataset import SwiftSnapshot
from scida.discovertypes import _determine_type
from tests.helpers import DummyGadgetSnapshotFile


@pytest.mark.integration
@pytest.mark.xfail(
    strict=True,
    raises=pytest.fail.Exception,
    reason="ArepoSimulation claims a snapshot directory containing a single shard",
)
def test_single_shard_directory_has_same_type_as_its_snapshot(tmp_path):
    directory = tmp_path / "snapdir_002"
    directory.mkdir()
    shard = directory / "snap_002.0.hdf5"
    snapshot = DummyGadgetSnapshotFile()
    snapshot.header.update(Git_commit=b"example", NumFilesPerSnapshot=1)
    snapshot.write(shard)

    assert _determine_type(shard)[1] == [ArepoSnapshot]
    classes = _determine_type(directory)[1]
    if classes == [ArepoSimulation]:
        pytest.fail("Detected an ArepoSimulation for a single snapshot")
    assert classes == [ArepoSnapshot]


@pytest.mark.integration
def test_swift_marker_beats_generic_arepo_series_shape(monkeypatch, tmp_path):
    for i in range(2):
        with h5py.File(tmp_path / f"flamingo_0042.{i}.hdf5", "w") as f:
            header = f.create_group("Header")
            header.attrs["NumFilesPerSnapshot"] = 1
            header.attrs["NumPart_ThisFile"] = np.zeros(6, dtype="u8")
            header.attrs["NumPart_Total"] = np.zeros(6, dtype="u8")
            code = f.create_group("Code")
            code.attrs["Code"] = np.bytes_(b"SWIFT")

    monkeypatch.setattr(
        discovertypes,
        "dataset_type_registry",
        {"SwiftSnapshot": SwiftSnapshot},
    )
    monkeypatch.setattr(
        discovertypes,
        "dataseries_type_registry",
        {"ArepoSimulation": ArepoSimulation},
    )

    names, classes = _determine_type(tmp_path)

    assert names == ["SwiftSnapshot"]
    assert classes == [SwiftSnapshot]
