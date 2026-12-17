from pathlib import Path

import pytest

from tests.doc_examples import examples, run_example
from tests.testdata_properties import testdata_local, testdatadict


@pytest.mark.external
@pytest.mark.parametrize("example", examples(archive=True), ids=lambda case: case.id)
def test_documented_archive(example, tmp_path):
    _, name = example.directive.split()
    path = Path(testdatadict[name].path)
    if name not in testdata_local:
        pytest.skip(f"Example requires {name} at {path}")
    (tmp_path / path.name).symlink_to(path)
    run_example(example, tmp_path)
