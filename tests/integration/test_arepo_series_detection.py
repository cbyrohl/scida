import h5py
import numpy as np
import pytest

from scida import ArepoSimulation, ArepoSnapshot, load
from scida.discovertypes import CandidateStatus
from tests.helpers import DummyGadgetSnapshotFile

pytestmark = pytest.mark.integration


def write_snapshot(path, particle_id):
    snapshot = DummyGadgetSnapshotFile()
    snapshot.header.update(Git_commit=b"example", NumFilesPerSnapshot=1)
    snapshot.particles["PartType0"]["ParticleIDs"][:] = particle_id
    snapshot.write(path)


def test_single_shard_directory_loads_same_particles_as_file(tmp_path):
    directory = tmp_path / "snapdir_002"
    directory.mkdir()
    shard = directory / "snap_002.0.hdf5"
    write_snapshot(shard, 17)

    for path in (shard, directory):
        ds = load(path, units=False)
        assert isinstance(ds, ArepoSnapshot)
        with ds.file:
            np.testing.assert_array_equal(
                ds.data["PartType0"]["ParticleIDs"].compute(), [17]
            )


@pytest.mark.parametrize("prefix", ["snap", "snapdir"])
def test_flat_directory_of_two_snapshots_loads_as_series(tmp_path, prefix):
    with h5py.File(tmp_path / "diagnostics_000.hdf5", "w") as file:
        file["measurements"] = [0]
    write_snapshot(tmp_path / f"{prefix}_002.hdf5", 17)
    write_snapshot(tmp_path / f"{prefix}_010.hdf5", 31)

    series = load(tmp_path, units=False)
    assert isinstance(series, ArepoSimulation)
    assert len(series) == 2
    for ds, particle_id in zip(series, [17, 31]):
        with ds.file:
            np.testing.assert_array_equal(
                ds.data["PartType0"]["ParticleIDs"].compute(), [particle_id]
            )


def test_auxiliary_files_with_single_file_headers_do_not_form_a_series(tmp_path):
    for index in (2, 10):
        with h5py.File(tmp_path / f"diagnostics_{index:03}.hdf5", "w") as file:
            file.create_group("Header").attrs["NumFilesPerSnapshot"] = 1
    assert ArepoSimulation.validate_path(tmp_path) == CandidateStatus.NO
