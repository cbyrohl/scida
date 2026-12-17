import h5py
import numpy as np
import pytest

from scida import discovertypes
from scida.customs.arepo.series import ArepoSimulation
from scida.customs.swift.dataset import SwiftSnapshot
from scida.discovertypes import CandidateStatus, _determine_type


@pytest.mark.integration
def test_swift_marker_beats_generic_arepo_series_shape(monkeypatch, tmp_path):
    (tmp_path / "snapdir_000").mkdir()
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

    assert ArepoSimulation.validate_path(tmp_path) == CandidateStatus.MAYBE
    assert SwiftSnapshot.validate_path(tmp_path).compatible
    names, classes = _determine_type(tmp_path)

    assert names == ["SwiftSnapshot"]
    assert classes == [SwiftSnapshot]
