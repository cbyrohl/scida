# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [Unreleased]

## [0.5.0] - 2026-12-17

### Upgrading from PyPI

The 0.4.0 GitHub release did not reach PyPI. Users upgrading from 0.3.6
should also read the 0.4.0 compatibility notes below. Python 3.11 or newer
is required. The corrected cosmological time unit can change converted
time, energy and pressure values.

### Added

- Read a TNG subhalo's progenitors with `get_sublink_tree()`. Select the
  fields to load or follow only the main progenitor branch. (#276)
- Add a cookbook example that animates equatorial density in GRMHD data. (#277)

### Changed

- Defer AREPO particle selections until a field is accessed. Direct slices and
  halo selections can now read only the requested rows of lazy HDF5 fields
  with scalar unit factors. (#259, #284)
- Validate HDF5 shard counts, shapes and dtypes, and refresh incomplete
  virtual caches when additional shards appear. (#256)
- Reduce work for sparse halo selections and grouped integer sums.

### Fixed

- Match series snapshots and catalogs by snapshot ID, isolate metadata caches
  by path and dataset class, and rebuild damaged caches. (#271)
- Correct AREPO and TNG-Cluster particle selections, preserve grouped result
  dtypes and vector shapes, and handle coordinate units in spatial cutouts.
- Distinguish Dask sources with different paths or chunk layouts and support
  DataFrames built from HDF5 fields. (#248)
- Preserve nested paths in Zarr exports, stage overwrites and protect source
  stores from accidental replacement.
- Preserve fixed-length vector columns in FITS tables.
- Restrict archive extraction and retain cached downloads if a refresh fails.

## [0.4.0] - 2026-09-21

This release adds explicit control of local Dask resources and improves snapshot
loading, catalog indexing, unit handling, and the safety of dataset exports.

### Compatibility

- Python 3.11 or newer is now required; Python 3.13 is supported. Python 3.9 and
  3.10 users should stay on scida 0.3.6. (#226)
- Jupyter and Matplotlib are no longer installed as runtime dependencies. Install
  them separately when needed for notebooks or plotting. (#232)
- Corrected the default Gadget/AREPO cosmological `code_time` definition and
  affected derived units. This can change converted time, energy, and pressure
  values for datasets using those defaults. (#237)

### Added

- `scida.init_resources()` configures the local threaded scheduler outside TNGLab.
  Use `use_distributed=True` for a local distributed cluster with per-worker
  memory limits. Detected memory is divided across the workers; explicit limits
  remain per worker. Threaded mode rejects memory-limit settings. (#203)
- TNGLab automatically initializes four distributed workers with a 2 GB limit
  each on first load. Call `init_resources(use_distributed=False)` before loading
  to opt out. These are best-effort worker limits, not a hard process-wide cap.
  (#203)
- Save unit metadata when exporting datasets to Zarr. (#220)
- Support two-dimensional halo quantities when mapping catalog values onto
  particles. (#233)
- Add a TNGLab tutorial notebook and improve resource and logging documentation.
  (#225, #203, #243)

### Fixed

- Reject overwriting a nonempty directory that is not a Zarr store, preventing
  accidental deletion through `Dataset.save(overwrite=True)`. (#216)
- Fix AREPO catalog loading from `fof_subhalo_tab` directories. (#231)
- Fix unbound-particle masking, small-chunk SubhaloID calculations, integer
  overflow, and inconsistent sentinel values. (#233, #234)
- Improve dataset-type selection and ignore transfer/backup files during
  snapshot detection while rejecting invalid HDF5 chunks. (#238, #244)
- Correct MCST/AREPO unit overrides and suppress false dimensionless-unit
  mismatches. (#237)
- Retry downloads after transient server failures. (#229)

### Other improvements

- Reduce routine console output and document logging configuration. (#217, #241, #243)
- Improve HDF5 metadata extraction and helper performance. (#219, #228)
- Refresh the documentation site and extend regression coverage. (#218, #222,
  #235, #236, #240, #242, #245)

## [0.3.5] - 2025-01-16

### Fixed

- remove verbose unit check (PR #189)


## [0.3.4] - 2025-01-07

### Added

- THOR code output support
- unitfile for MCST galaxy formation model runs
- add GroupID/SubhaloID field to particles ordered by groups (PR #178)

### Fixed

- get_dataset float compare fix (PR #181)
- fix deprec warnings (PR #182)

### Changed

- make cosmology discovery more flexible (PR #188)
- add TNG-style temperature only if needed fields are available (PR #185)
- accept single chunk snapshots and allow h5 hdf5 file extension


## [0.3.3] - 2024-09-06

### Added
- python 3.12 support
- numpy 2.0 support
- unit config files also search relative to working directory (PR #171)

## [0.3.2] - 2024-05-23

### Added

- for arepo snapshots, add local subhalo id selector (PR #163)
- JOSS publication reference in readme (PR #159)
- add new question to FAQ docs
- move docs to scida.io

### Fixed

- bugfix for potentially wrong snapshot order for gadgetsyle series
- gh pipeline fix required due to new abs path requirement in some pip calls (PR #161)
- update outdated config path in config (PR #162)
- fix wget command in docs (#156)
- some fixes to unit discovery
- fix on parallel cache file access

## [0.3.1] - 2024-02-19

- Cut a new release for zenodo record as required for JOSS publication

## [0.3.0] - 2024-02-16

### Added

- various documentation improvements, including API cleanup, cookbooks and developer guide (PR #123, #136, #137, #145, #153; furthermore fixes #147, #148, #149, #151)
- improved docstring coverage (PR #121)
- more default units for gadget-style snapshots (PR #96)
- unit inference reporting (PR #130)
- tolerance for get_dataset (PR #132)
- overwrite_cache for load of series (PR #152)

### Fixed

- recover from corrupt cache (PR #95)
- various documentation fixes (PR #120, #107, #112, #114, #122, #124, #126, #127)
- testing of markdown docs (PR #128, #135, #146)
- some unit support fix (PR #131)


## [0.2.4] - 2023-08-24

### Added

- FLAMINGO support
- proof-of-concept support for FITS format
- configuration documentation
- py3.11 support
- unit support for field recipes

### Fixed

- MTNG catalog detection
- various minor bugs


## [0.2.3] - 2023-08-14

### Added
- test docs
- simple info() for series
- support unbound=True/subhaloID=... operator for return-data of Arepo snapshots
- support nmax=.../idxlist=... for map-group-operation/grouped
- support per-subhalo operations in grouped
- introduce "unknown" units
- add "LocalSubhaloID" and "SubhaloID" field for Arepo snapshot particles
- Lgalaxies support
- optional sanity check for dataset length in GadgetStyleSnapshot

### Fixed
- various bugs related to dask operations using pint quantities.
- detection for TNG100-2/3
- unit/shape detection for custom function for grouped operations
- fix incorrect output hape of SubhaloIndex for black holes
- improvements/fixes to docs

## [0.2.2] - 2023-07-11

### Added

- Add basic MTNG support
- Add basic TNG-Cluster support
- Add basic FIRE2 support

## [0.2.1] - 2023-06-29

- Still no changelog. Some bug fixes.

## [0.2.0] - 2023-06-21

- First PyPI release
