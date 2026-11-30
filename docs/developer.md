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

The default suite runs unit and synthetic integration tests locally and on pull requests.

```bash
uv run pytest                     # Both offline tiers
uv run pytest tests/unit          # In-memory behavior
uv run pytest tests/integration   # File formats, loaders, and component interactions
uv run coverage run -m pytest
uv run coverage report -m
```

For compatibility checks against archived simulations, set `SCIDA_TESTDATA_PATH` to the
directory described by `tests/testdata.yaml` and run `uv run pytest tests/external -rs`.
The weekly regression workflow runs this tier on a runner with mounted data. Set
`SCIDA_TESTDATA_SILENT_UNAVAILABLE=FALSE` to list missing dataset cases individually.
Run the live download smoke test separately with `uv run pytest tests/network`.
[Documentation examples](#testing-documentation-examples) run in the integration
or external suite depending on their data requirements.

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

### Writing a test

- Put selection, arithmetic, field recipes, and metadata rules in `tests/unit`.
  Use small arrays with distinguishable values. For Dask operations, put a group
  boundary inside a chunk, assert laziness when it is part of the contract, and
  compare the computed values to an independently worked example.
- Put interactions between components in `tests/integration`. Use `tmp_path`
  and the Gadget or TNG builders in `tests/helpers.py` to create just the groups,
  fields, and headers needed for the case. Exercise the public loader when
  testing format detection, catalog attachment, or a save/reload round trip.
- Mark tests with `pytest.mark.unit`, `integration`, or `external` to match
  their tier. Use function-scoped fixtures for mutable catalogs, registries, and
  caches. Patch at the boundary the test depends on, such as an HTTP request or
  a failing cache write. For cache hits, check that a second read reuses the
  result without invoking the writer. Wall-clock thresholds belong in benchmarks.
- Keep a real-data regression when a producer's schema, header conventions, or
  published catalog values matter. For a bug first seen on a snapshot, add the
  smallest offline case that would have caught it.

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
