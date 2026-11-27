"""
Helper functions for hdf5 and zarr file processing.
"""

from __future__ import annotations

import logging
import os
import posixpath
from collections import OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import h5py
import numpy as np
import zarr

from scida.config import get_config

log = logging.getLogger(__name__)

VIRTUAL_SOURCES_PATH = "/_chunks/virtual_sources"
SOURCE_SHARDS_PATH = "/_chunks/source_shards"


def get_dtype(obj):
    """
    Get the data type of given h5py.Dataset or zarr.Array object

    Parameters
    ----------
    obj: h5py.Dataset or zarr.Array
        object to get dtype from

    Returns
    -------
    dtype: numpy.dtype
        dtype of the object
    """
    if isinstance(obj, h5py.Dataset):
        try:
            dtype = obj.dtype
        except TypeError as e:
            msg = "data type '<u6' not understood"
            if msg == e.__str__():
                # MTNG defines 6 byte unsigned integers, which are not supported by h5py
                # could not figure out how to query type in h5py other than the reporting error.
                # (any call to .dtype will try to resolve "<u6" to a numpy dtype, which fails)
                # we just handle this as 64 bit unsigned integer
                dtype = np.uint64
            else:
                raise e
        return dtype
    elif isinstance(obj, zarr.Array):
        return obj.dtype
    else:
        return None


def walk_group(obj, tree, get_attrs=False, scalar_to_attr=True):
    """
    Walks through a h5py.Group or zarr.Group object and fills the tree dictionary with
    information about the datasets and groups.

    Parameters
    ----------
    obj: h5py.Group or zarr.Group
        object to walk through
    tree: dict
        dictionary to fill recursively
    get_attrs: bool
        whether to get attributes of each object
    scalar_to_attr: bool
        whether to convert scalar datasets to attributes

    Returns
    -------

    """
    if len(tree) == 0:
        tree.update(**dict(attrs={}, groups=[], datasets=[]))
    if isinstance(obj, h5py.Dataset) and obj.name in (
        VIRTUAL_SOURCES_PATH,
        SOURCE_SHARDS_PATH,
    ):
        return
    if get_attrs and len(obj.attrs) > 0:
        tree["attrs"][obj.name] = dict(obj.attrs)
    if isinstance(obj, (h5py.Dataset, zarr.Array)):
        dtype = get_dtype(obj)
        tree["datasets"].append([obj.name, obj.shape, dtype])
        if scalar_to_attr and len(obj.shape) == 0:
            tree["attrs"][obj.name] = obj[()]
    elif isinstance(obj, (h5py.Group, zarr.Group)):
        tree["groups"].append(obj.name)  # continue the walk
        for o in obj.values():
            walk_group(o, tree, get_attrs=get_attrs)


def walk_zarrfile(fn, tree, get_attrs=True):
    """
    Walks through a zarr file and fills the tree dictionary with
    information about the datasets and groups.

    Parameters
    ----------
    fn: str
        file path to zarr file to walk through
    tree: dict
        dictionary to fill recursively
    get_attrs: bool
        whether to get attributes of each object

    Returns
    -------
    tree: dict
        filled dictionary
    """
    with zarr.open(fn) as z:
        walk_group(z, tree, get_attrs=get_attrs)
    return tree


def walk_hdf5file(fn, tree, get_attrs=True):
    """
    Walks through a hdf5 file and fills the tree dictionary with
    information about the datasets and groups.

    Parameters
    ----------
    fn: str
        file path to hdf5 file to walk through
    tree: dict
        dictionary to fill recursively
    get_attrs: bool
        whether to get attributes of each object

    Returns
    -------
    tree: dict
        filled dictionary
    """
    with h5py.File(fn, "r") as hf:
        walk_group(hf, tree, get_attrs=get_attrs)
    return tree


def virtual_concat(field, hf, chunks, shapes, dtypes, files):
    totentries = np.array([k[1] for k in chunks[field]]).sum()
    newshape = (totentries,) + shapes[field][next(iter(shapes[field]))][1:]

    # Each shard contributes its whole field as a contiguous slab of rows.
    layout = h5py.VirtualLayout(
        shape=tuple(newshape), dtype=dtypes[field], filename=hf.filename
    )
    # Reuse the destination dataspace. HDF5 copies its selection into each mapping.
    destination = h5py.h5s.create_simple(tuple(newshape))
    trailing_shape = tuple(newshape[1:])
    field_name = field.encode("utf-8")
    target_filename = os.fsencode(hf.filename)
    offset = 0
    for index, shape in shapes[field].items():
        if 0 in shape or shape[1:] != trailing_shape or os.name != "posix":
            # Delegate unusual shapes and platform-specific path encoding to h5py.
            source = h5py.VirtualSource(files[index], name=field, shape=shape)
            layout[offset : offset + shape[0]] = source
        else:
            start = (offset,) + (0,) * (len(shape) - 1)
            destination.select_hyperslab(start, (1,) * len(shape), block=shape)
            source_space = h5py.h5s.create_simple(shape)
            filename = os.fsencode(files[index])
            if filename == target_filename:
                filename = b"."
            layout.dcpl.set_virtual(destination, filename, field_name, source_space)
        offset += shape[0]
    assert offset == newshape[0]
    hf.create_virtual_dataset(field, layout)


def create_mergedhdf5file(
    fn,
    files,
    max_workers=None,
    virtual=True,
    groupwise_shape=False,
    nonvirtual_datasets: list[str] | None = None,
):
    """
    Merge HDF5 fields along their first axis, using virtual datasets by default.

    A field may be absent from individual files and its row count may vary.
    Its trailing dimensions and numeric dtype must match across all files that
    contain rows of it. Empty (zero-row) shards are not checked.

    Parameters
    ----------
    fn: str
        file to write to
    files: list
        files to merge
    max_workers: int
        parallel workers to process files
    virtual: bool
        whether to create linked ("virtual") dataset on disk (otherwise copy)
    nonvirtual_datasets: list
        list of datasets to copy (not virtual) for more fine-grained control
    groupwise_shape: bool
        Require fields with the same immediate parent group to have matching
        row counts in each shard.

    Returns
    -------
    None
    """
    if nonvirtual_datasets is None:
        nonvirtual_datasets = []
    if max_workers is None:
        # read from config
        config = get_config()
        max_workers = config.get("nthreads", 16)
    # first obtain all datasets and groups
    trees: list[dict[str, Any]] = [{} for i in range(len(files))]

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        result = executor.map(walk_hdf5file, files, trees)
    result = list(result)

    groups = set([item for r in result for item in r["groups"]])
    # filter out internal scida metadata groups/datasets from source files
    groups = {g for g in groups if not g.lstrip("/").startswith("_chunks")}
    datasets = set([item[0] for r in result for item in r["datasets"]])
    datasets = {d for d in datasets if not d.lstrip("/").startswith("_chunks")}

    entries: dict[str, list[tuple[int, tuple, np.dtype]]] = {d: [] for d in datasets}
    for i, r in enumerate(result):
        for name, shape, dtype in r["datasets"]:
            if name not in datasets:
                continue
            if not shape:
                raise ValueError(f"Scalar field {name} in {files[i]} has no row axis.")
            entries[name].append((i, tuple(shape), np.dtype(dtype)))

    shapes = OrderedDict((d, {}) for d in datasets)
    dtypes = {}
    for name, field_entries in entries.items():
        # Empty shards contribute no rows, so their trailing shape and dtype
        # are not checked unless the field is empty in every shard.
        checked = [e for e in field_entries if e[1][0] > 0] or field_entries
        for (i0, shape0, dtype0), (i, shape, dtype) in zip(checked, checked[1:]):
            if shape[1:] != shape0[1:]:
                raise ValueError(
                    f"Incompatible shapes for {name}: {shape0} in "
                    f"{files[i0]} and {shape} in {files[i]}. "
                    "Only the row count may differ."
                )
            if (
                dtype.kind in "biufc"
                and dtype0.kind in "biufc"
                and dtype.metadata is None
                and dtype0.metadata is None
                and dtype.newbyteorder("=") != dtype0.newbyteorder("=")
            ):
                raise ValueError(
                    f"Incompatible dtypes for {name}: {dtype0} in {files[i0]} "
                    f"and {dtype} in {files[i]}."
                )
        # Use the last checked shard's trailing shape and dtype for the field.
        _, reference_shape, dtypes[name] = checked[-1]
        for i, shape, _ in field_entries:
            shapes[name][i] = (shape[0],) + reference_shape[1:]

    # get shapes of the respective chunks
    chunks = {}
    fields_by_group: dict[str, list[str]] = defaultdict(list)
    for field in sorted(shapes):
        chunks[field] = [[k, shapes[field][k][0]] for k in shapes[field]]
        fields_by_group[posixpath.dirname(field)].append(field)
    groupchunks = {}

    # assert that all datasets in a given group have the same chunks.
    for groupfields in fields_by_group.values():
        arr0 = chunks[groupfields[0]]
        for field in groupfields[1:]:
            arr = np.array(chunks[field])
            if groupwise_shape and not np.array_equal(arr0, arr):
                raise ValueError("Requiring same shape (see 'groupwise_shape' flag)")
            # then save the chunking information for this group
            groupchunks[field] = arr0

    # just in case somebody forgot trailing slashes
    nonvirtual_datasets_stripped = [v.strip("/") for v in nonvirtual_datasets]

    # next fill merger file
    virtual_source_indices = set()
    with h5py.File(fn, "w", libver="latest") as hf:
        # create groups
        for group in sorted(groups):
            if group != "/":
                hf.create_group(group)
            groupfields = fields_by_group[group]
            if not groupfields:
                continue

            # create virtual datasets as requested
            for field in groupfields:
                nonvirtual_field = field.strip("/") in nonvirtual_datasets_stripped
                if virtual and not nonvirtual_field:
                    virtual_concat(field, hf, chunks, shapes, dtypes, files)
                    virtual_source_indices.update(shapes[field])

            # remaining datasets are created non-virtual
            groupfields_nonvirtual = [field for field in groupfields if field not in hf]
            if not groupfields_nonvirtual:
                continue
            for field in groupfields_nonvirtual:
                totentries = np.array([k[1] for k in chunks[field]]).sum()
                extrashapes = shapes[field][next(iter(shapes[field]))][1:]
                newshape = (totentries,) + extrashapes
                hf.create_dataset(field, shape=newshape, dtype=dtypes[field])
            counters = {field: 0 for field in groupfields}
            for k, fl in enumerate(files):
                with h5py.File(fl) as hf_load:
                    for field in groupfields_nonvirtual:
                        n = shapes[field].get(k, [0, 0])[0]
                        if n == 0:
                            continue
                        offset = counters[field]
                        hf[field][offset : offset + n] = hf_load[field]
                        counters[field] = offset + n

        # save information regarding chunks
        grp = hf.create_group("_chunks")
        for k, v in groupchunks.items():
            grp.attrs[k] = v
        hf.create_dataset(
            VIRTUAL_SOURCES_PATH,
            data=[os.fsencode(files[i]) for i in sorted(virtual_source_indices)],
            dtype=h5py.string_dtype(),
        )
        if virtual_source_indices:
            hf.create_dataset(
                SOURCE_SHARDS_PATH,
                data=[os.fsencode(os.path.abspath(path)) for path in files],
                dtype=h5py.string_dtype(),
            )

        # write the attributes
        # find attributes that change across data sets
        attrs_key_lists = [
            list(v["attrs"].keys()) for v in result
        ]  # attribute paths for each file
        attrspaths_all = set().union(*attrs_key_lists)
        attrspaths_intersec = set(attrspaths_all).intersection(*attrs_key_lists)
        attrspath_diff = attrspaths_all.difference(attrspaths_intersec)
        if attrspaths_all != attrspaths_intersec:
            # if difference only stems from missing datasets (and their assoc. attrs); thats fine
            if not attrspath_diff.issubset(datasets):
                raise NotImplementedError(
                    "Some attribute paths not present in each partial data file."
                )
        # check for common key+values across all files
        attrs_same: dict[str, Any] = {}
        attrs_differ: dict[str, Any] = {}

        nfiles = len(files)

        for apath in sorted(attrspaths_all):
            attrs_same[apath] = {}
            attrs_differ[apath] = {}
            attrsnames = set().union(
                *[
                    result[i]["attrs"][apath]
                    for i in range(nfiles)
                    if apath in result[i]["attrs"]
                ]
            )
            for k in attrsnames:
                # we ignore apaths and k existing in some files.
                attrvallist = [
                    result[i]["attrs"][apath][k]
                    for i in range(nfiles)
                    if apath in result[i]["attrs"] and k in result[i]["attrs"][apath]
                ]
                attrval0 = attrvallist[0]
                if isinstance(attrval0, np.ndarray):
                    if not (np.all([np.array_equal(attrval0, v) for v in attrvallist])):
                        log.debug("%s: %s has different values." % (apath, k))
                        attrs_differ[apath][k] = np.stack(attrvallist)
                        continue
                else:
                    same = len(set(attrvallist)) == 1
                    if isinstance(attrval0, np.floating):
                        # for floats we do not require binary equality
                        # (we had some incident...)
                        same = np.allclose(attrval0, attrvallist)
                    if not same:
                        log.debug("%s: %s has different values." % (apath, k))
                        attrs_differ[apath][k] = np.array(attrvallist)
                        continue
                attrs_same[apath][k] = attrval0
        for apath in attrspaths_all:
            for k, v in attrs_same.get(apath, {}).items():
                hf[apath].attrs[k] = v
            for k, v in attrs_differ.get(apath, {}).items():
                hf[apath].attrs[k] = v
