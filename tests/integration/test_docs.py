from importlib.util import find_spec

import pytest

from tests.doc_examples import examples, run_example
from tests.docs_data import write_demo_snapshot
from tests.helpers import DummyTNGFile

pytestmark = pytest.mark.integration


@pytest.fixture(scope="session")
def demo(tmp_path_factory):
    root = tmp_path_factory.mktemp("docdata")
    write_demo_snapshot(root)
    # The named-series guide selects snapshot index 30 and redshift 2.
    output = root / "TNG50-4" / "output"
    output.mkdir(parents=True)
    snapshot = DummyTNGFile()
    snapshot.header.update(Git_commit=b"demo", NumFilesPerSnapshot=1)
    for index in range(31):
        redshift = 32 - index
        snapshot.header.update(Redshift=redshift, Time=1 / (1 + redshift))
        snapshot.write(output / f"snap_{index:03}.hdf5")
    return root


@pytest.mark.parametrize("example", examples(archive=False), ids=lambda case: case.id)
def test_docs(example, tmp_path, demo):
    directive = example.directive.split()
    if directive and directive[0] == "manual":
        pytest.skip(example.directive.removeprefix("manual "))
    if directive and directive[0] == "packages":
        for package in directive[1:]:
            if find_spec(package) is None:
                pytest.skip(f"Example requires {package}")

    for name in ("TNG50-4", "snapdir_030", "groups_030"):
        (tmp_path / name).symlink_to(demo / name)
    # The TNGLab example uses a home-relative path to the same output.
    output = tmp_path / "sims.TNG" / "TNG50-4" / "output"
    output.mkdir(parents=True)
    for name in ("snapdir_030", "groups_030"):
        (output / name).symlink_to(demo / name)
    (tmp_path / "snapshot_099.hdf5").symlink_to(demo / "TNG50-4/output/snap_030.hdf5")

    run_example(example, tmp_path)
