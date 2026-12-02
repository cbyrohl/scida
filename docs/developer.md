# Developer Guide

We welcome contributions to scida, such as bug reports, feature requests, and design proposals.
This page contains information on how to contribute to scida.


## Development environment

### Clone the repository

Make a fork of the [repository](https://github.com/cbyrohl/scida), then clone the repository to your local machine:

``` bash
git clone https://github.com/YOURUSERNAME/scida
cd scida
```

### Install

We use [uv](https://docs.astral.sh/uv/) to manage dependencies and the development environment.
After installing uv, you can install scida and its dependencies with

``` bash
uv sync --all-groups
```

This will create a virtual environment and install scida and its dependencies,
including development dependencies.
All commands, such as `python` and `pytest`, should be run via `uv run ...`.

Alternatively, you can install scida with pip in a virtual environment of your choice:

``` bash
python -m venv scida_venv
source scida_venv/bin/activate
pip install -e .
```

Note that in this case, you will have to manage the dependencies yourself, including development dependencies.
If choosing this path, remove any `uv run` prefixes from the commands below accordingly.

### Run tests

To run the tests, use

``` bash
uv run pytest
```

Many tests require test data sets. These might not be available to you and lead to many tests being skipped.


## Contributing code

Use the [pull request template](https://github.com/cbyrohl/scida/blob/main/.github/pull_request_template.md) to describe the problem, the change, and the validation.
See the [AI-assisted contribution policy](https://github.com/cbyrohl/scida/blob/main/CONTRIBUTING.md#ai-assisted-contributions) for disclosure, labeling, and verification expectations.

### Code Formatting

We use the [black](https://github.com/psf/black) code formatter to ensure a consistent code style.
This style is ensured by the [pre-commit hook config](https://github.com/cbyrohl/scida/blob/main/.pre-commit-config.yaml).
Make sure to have [pre-commit](https://pre-commit.com/) installed and run

``` bash
pre-commit install
```

in the repository to install the hook.

### Docstring style

We use [numpydoc](https://numpydoc.readthedocs.io/en/latest/format.html) to format docstrings.
Please annotate all functions and classes with docstrings accordingly.

### Testing

We use [pytest](https://docs.pytest.org/en/stable/) for testing. Add new tests for added functionality
in a test file in the `tests` directory. Make sure to run the tests before submitting a pull request.

Many tests require test data sets. These data sets are not included in the repository.
Scida will check for the existence of these data sets and skip the tests if they are not available.
The metadata for the test data sets is defined in "tests/testdata.yaml".
The paths are evaluated relative to the "testdata_path" entry in the configuration,
see [configuration](configuration.md).
A subset of smaller test data sets can be downloaded for the data sets described in
".github/actions/get-testdata-all/action.yaml" in the scida repository.
This file also contains the symbolic links to larger data sets, which are only available
through access to the /virgotng file system on [MPCDF](https://www.mpcdf.mpg.de/) resources.

### Testing documentation examples

Run the top-level Markdown examples with

```bash
uv run pytest tests/integration/test_docs.py tests/external/test_docs.py -rs
```

The integration tests supply tiny
local snapshots. The external tests read the archive configured by `SCIDA_TESTDATA_PATH`.

Fenced `py`, `python` and `pycon` blocks on a page run in order in a fresh Python
process. For console transcripts, the runner executes the prompts, including
continuation lines. Displayed output can describe a larger dataset than the test
fixture. Add a Python assertion when a particular result is part of the example.

For an example with a prerequisite, place an HTML comment immediately above its
opening fence. Blocks on the same page with the same prerequisite run together.
These groups should include their own imports and setup.

- `<!-- docs-test: data LGal21_snapshot_z3 -->` uses an entry in `tests/testdata.yaml`.
- `<!-- docs-test: packages matplotlib -->` runs when the listed packages are installed.
- `<!-- docs-test: manual Submits a SLURM job. -->` records why a block needs a person to run it.
