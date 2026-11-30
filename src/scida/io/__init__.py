"""
scida.io
"""

from __future__ import annotations

from scida.io._base import (
    ChunkedHDF5Loader,
    load,
    load_datadict_old,
    load_metadata,
    load_metadata_all,
    reuse_reference_manifests,
    walk_hdf5file,
)
