"""
Basic IO functionality for scida.
"""

from __future__ import annotations

import abc
import logging
import os
import pathlib
import tempfile
from numbers import Real
from os.path import join
from typing import Any
from uuid import uuid4

import dask.array as da
import h5py
import numpy as np
import pint
import zarr
from dask.base import tokenize
from distributed.protocol import register_generic

from scida.config import get_config
from scida.fields import FieldContainer, walk_container
from scida.helpers_hdf5 import (
    SOURCE_SHARDS_PATH,
    VIRTUAL_SOURCES_PATH,
    create_mergedhdf5file,
    walk_group,
    walk_hdf5file,
    walk_zarrfile,
)
from scida.io.fits import fitsrecords_to_daskarrays
from scida.misc import get_container_from_path, return_hdf5cachepath

log = logging.getLogger(__name__)


class InvalidCacheError(Exception):
    """
    Raised if a cache file is invalid.
    """

    pass


class _StaleVirtualCacheError(InvalidCacheError):
    def __init__(self, files, nonvirtual_datasets):
        super().__init__("New HDF5 shards found for virtual cache")
        self.files = files
        self.nonvirtual_datasets = nonvirtual_datasets


class Loader(abc.ABC):
    """
    Base class for loaders.
    """

    def __init__(self, path):
        """
        Initialize loader by passing target path.
        Parameters
        ----------
        path: str
            path to the dataset
        """
        self.path = path
        self.file = None  # open file handle if available
        self.tempfile = None  # reference to tempfile where needed
        self._directory_files: dict[str, list[str]] = {}

    @abc.abstractmethod
    def load(self):
        """
        Load data from file.
        Returns
        -------

        """
        pass


class FITSLoader(Loader):
    """
    FITS file loader.
    """

    def __init__(self, path):
        """
        Initialize loader by passing target path.
        Parameters
        ----------
        path: str
           path to resource
        """
        super().__init__(path)
        self.location = self.path

    def load(
        self,
        overwrite_cache=False,
        fileprefix="",
        token="",
        chunksize="auto",
        virtualcache=False,
        **kwargs,
    ):
        """
        Load data from FITS file.
        Parameters
        ----------
        overwrite_cache: bool
            Overwrite cache file if it exists.
        fileprefix: str
            Prefix of files to be loaded. If None, we take the first prefix.
        token: str
            Token to be used for dask arrays.
        chunksize: str
            Chunksize for dask arrays.
        virtualcache: bool
            Whether to use virtual caching.
        kwargs: dict
            Additional keyword arguments.

        Returns
        -------

        """
        log.warning("FITS file support is work-in-progress.")
        self.location = self.path
        from astropy.io import fits

        ext = 1
        with fits.open(self.location, memmap=True, mode="denywrite") as hdulist:
            arr = hdulist[ext].data
        darrs = fitsrecords_to_daskarrays(arr)

        derivedfields_kwargs = kwargs.get("derivedfields_kwargs", {})
        withunits = kwargs.get("withunits", False)
        rootcontainer = FieldContainer(
            fieldrecipes_kwargs=derivedfields_kwargs, withunits=withunits
        )

        for name, darr in darrs.items():
            rootcontainer[name] = darr

        metadata: dict[str, Any] = {}
        return rootcontainer, metadata

    def load_metadata(self, **kwargs):
        """
        Take a quick glance at the metadata, only attributes.
        Parameters
        ----------
        kwargs: dict
            Additional keyword arguments.

        Returns
        -------
        dict
            Dictionary of attributes.
        """
        from astropy.io import fits

        ext = 0
        with fits.open(self.location, memmap=True, mode="denywrite") as hdulist:
            return hdulist[ext].header

    def load_metadata_all(self, **kwargs):
        """
        Parameters
        ----------
        kwargs: dict
            Additional keyword arguments.

        Returns
        -------
        dict
            Dictionary of attributes.
        """
        from astropy.io import fits

        ext = 1
        with fits.open(self.location, memmap=True, mode="denywrite") as hdulist:
            arr = hdulist[ext].data
        return arr.header


class HDF5Loader(Loader):
    """
    HDF5 file loader (single file).
    """

    def __init__(self, path):
        """
        Initialize loader by passing target path.
        Parameters
        ----------
        path: str
            path to resource
        """
        super().__init__(path)
        self.location = ""

    def load(
        self,
        overwrite_cache=False,
        fileprefix="",
        token="",
        chunksize="auto",
        virtualcache=False,
        **kwargs,
    ):
        """
        Load data from HDF5 file.
        Parameters
        ----------
        overwrite_cache: bool
            Overwrite cache file if it exists.
        fileprefix: str
            Prefix of files to be loaded. If None, we take the first prefix.
        token: str
            Token to be used for dask arrays.
        chunksize: str
            Chunksize for dask arrays.
        virtualcache: bool
            Whether to use virtual caching.
        kwargs: dict
            Additional keyword arguments.

        Returns
        -------
        tuple
            Tuple of data and metadata.

        """
        self.location = self.path
        kwargs.pop("nonvirtual_datasets", None)
        kwargs.pop("choose_prefix", None)
        self.file = h5py.File(self.location, "r")
        try:
            data, metadata = load_datadict_old(
                self.path,
                self.file,
                token=token,
                chunksize=chunksize,
                directory_files=self._directory_files,
                **kwargs,
            )
        except Exception:
            self.file.close()
            raise
        return data, metadata

    def load_metadata(self, **kwargs):
        """
        Take a quick glance at the metadata.
        Parameters
        ----------
        kwargs: dict
            Additional keyword arguments.

        Returns
        -------
        dict
            Dictionary of attributes.

        """
        tree: dict[str, Any] = {}
        walk_hdf5file(self.path, tree)
        return tree["attrs"]

    def load_metadata_all(self, **kwargs):
        """
        Take a quick glance at the metadata.
        Parameters
        ----------
        kwargs: dict
            Additional keyword arguments.

        Returns
        -------
        dict
            Dictionary of attributes.
        """
        tree: dict[str, Any] = {}
        walk_hdf5file(self.path, tree)
        return tree


class ZarrLoader(Loader):
    """
    Zarr file loader.
    """

    def __init__(self, path):
        """
        Initialize loader by passing target path.
        Parameters
        ----------
        path: str
            path to resource
        """
        super().__init__(path)
        self.location = ""

    def load(
        self,
        overwrite_cache=False,
        fileprefix="",
        token="",
        chunksize="auto",
        virtualcache=False,
        **kwargs,
    ):
        """
        Load data from Zarr file.

        Parameters
        ----------
        overwrite_cache: bool
            Overwrite cache file if it exists.
        fileprefix: str
            Prefix of files to be loaded. If None, we take the first prefix.
        token: str
            Token to be used for dask arrays.
        chunksize: str
            Chunksize for dask arrays.
        virtualcache: bool
            Whether to use virtual caching.
        kwargs: dict
            Additional keyword arguments.

        Returns
        -------
        tuple
            Tuple of data and metadata.
        """
        self.location = self.path
        tree: dict[str, Any] = {}
        walk_zarrfile(self.location, tree=tree)
        self.file = zarr.open(self.location)
        kwargs.pop("nonvirtual_datasets", None)
        data, metadata = load_datadict_old(
            self.path,
            self.file,
            token=token,
            chunksize=chunksize,
            filetype="zarr",
            **kwargs,
        )
        return data, metadata

    def load_metadata(self, **kwargs):
        """
        Take a quick glance at the metadata.
        Parameters
        ----------
        kwargs: dict

        Returns
        -------
        dict
            Dictionary of attributes.

        """
        tree: dict[str, Any] = {}
        walk_zarrfile(self.path, tree)
        return tree["attrs"]


class ChunkedHDF5Loader(Loader):
    """
    Chunked HDF5 file loader.
    """

    def __init__(self, path):
        """
        Initialize loader by passing target path.

        Parameters
        ----------
        path: str
            path to resource
        """
        super().__init__(path)
        self.tempfile = ""
        self.location = ""

    def load_metadata(self, fileprefix="", use_cachefile=True, **kwargs):
        """
        Take a quick glance at the metadata.

        Parameters
        ----------
        use_cachefile: bool
            Whether to use cache file (if present).
        fileprefix: str
            Prefix of files to be loaded. If None, we take the first prefix.
        kwargs: dict
            Additional keyword arguments.

        Returns
        -------
        dict
            Dictionary of attributes.
        """
        paths, cache_prefix = self._resolve_shards(
            fileprefix, kwargs.get("choose_prefix", False)
        )
        cachefp = return_hdf5cachepath(self.path, fileprefix=cache_prefix)
        tree: dict[str, Any] = {}
        if cachefp is not None and os.path.isfile(cachefp) and use_cachefile:
            with h5py.File(cachefp, "r") as cache:
                if len(_recorded_families(cache)) < 2:
                    walk_group(cache, tree, get_attrs=True)
                    return tree["attrs"]
        if not paths:
            raise ValueError("No files for prefix '%s' found." % fileprefix)
        walk_hdf5file(paths[0], tree)
        return tree["attrs"]

    def load(
        self,
        overwrite_cache=False,
        fileprefix="",
        choose_prefix=False,
        token="",
        chunksize="auto",
        virtualcache=False,
        **kwargs,
    ):
        """
        Load data from chunked HDF5 file.

        Parameters
        ----------
        overwrite_cache: bool
            Overwrite cache file if it exists.
        fileprefix: str
            Prefix of files to be loaded. If None, we take the first prefix.
        choose_prefix: bool
            Whether to choose the prefix if multiple are available.
        token: str
            Token to be used for dask arrays.
        chunksize: str
            Chunksize for dask arrays.
        virtualcache: bool
            Whether to use virtual caching.
        kwargs: dict
            Additional keyword arguments.

        Returns
        -------
        tuple
            Tuple of data and metadata.

        """
        selected_files, cache_prefix = self._resolve_shards(fileprefix, choose_prefix)
        cachefp = return_hdf5cachepath(self.path, fileprefix=cache_prefix)
        # three cases we need to cache:
        create = False
        if cachefp is None:
            # 1. no cachepath given
            create = True
        elif not os.path.isfile(cachefp):
            # 2. no cachefile exists
            create = True
        elif overwrite_cache:
            # 3. cachefile exists, but overwrite=True
            create = True

        nonvirtual_datasets: list[str] | None = kwargs.pop("nonvirtual_datasets", None)

        if create:
            print_cachefile_creation = kwargs.get("print_cachefile_creation", True)
            self.create_cachefile(
                fileprefix=cache_prefix,
                files=selected_files,
                virtualcache=virtualcache,
                nonvirtual_datasets=nonvirtual_datasets,
                verbose=print_cachefile_creation,
                choose_prefix=choose_prefix,
            )

        try:
            data, metadata = self.load_cachefile(
                self.location if create else cachefp,
                token=token,
                chunksize=chunksize,
                watch_source_directory=None if create else self.path,
                **kwargs,
            )
        except InvalidCacheError as exc:
            # if we get an error, we try to create a new cache file (once)
            files = selected_files
            if isinstance(exc, _StaleVirtualCacheError):
                log.info("New HDF5 shards found, rebuilding the virtual cache.")
                files = exc.files
                virtualcache = True
                if nonvirtual_datasets is None:
                    nonvirtual_datasets = exc.nonvirtual_datasets
            else:
                log.info("Invalid cache file, attempting to create new one.")
            self.create_cachefile(
                fileprefix=cache_prefix,
                virtualcache=virtualcache,
                choose_prefix=choose_prefix,
                nonvirtual_datasets=nonvirtual_datasets,
                files=files,
            )
            data, metadata = self.load_cachefile(
                self.location, token=token, chunksize=chunksize, **kwargs
            )
        return data, metadata

    def _resolve_shards(self, fileprefix, choose_prefix):
        filenames = self._directory_files.get(os.path.abspath(self.path))
        if filenames is None:
            filenames = _list_directory_files(self.path)
        families = _shard_families(filenames, fileprefix)
        cache_prefix = fileprefix
        try:
            family = _select_family(families, self.path, fileprefix, choose_prefix)
        except ValueError:
            # A managed cache can predate the arrival of an unrelated family.
            cache = return_hdf5cachepath(self.path, fileprefix=fileprefix)
            recorded = _cached_shard_families(cache)
            if len(recorded) != 1 or not recorded.issubset(families):
                raise
            family = recorded.pop()
        else:
            if len(families) > 1:
                # A first/largest/explicit choice must not populate the default cache.
                cache_prefix = os.path.join(".scida-families", ".".join(family))

        paths = _family_files(self.path, family, families, filenames)
        return paths, cache_prefix

    def get_chunkedfiles(
        self, fileprefix: str | None = "", choose_prefix=False
    ) -> list:
        """
        Get all files in directory with given prefix.
        Parameters
        ----------
        choose_prefix
        fileprefix: str | None
            Prefix of files to be loaded. If None, we take the first prefix.

        Returns
        -------

        """
        return _get_chunkedfiles(
            self.path,
            fileprefix=fileprefix,
            choose_prefix=choose_prefix,
            filenames=self._directory_files.get(os.path.abspath(self.path)),
        )

    def create_cachefile(
        self,
        fileprefix="",
        virtualcache=False,
        verbose=None,
        choose_prefix=False,
        nonvirtual_datasets=None,
        files=None,
    ):
        """
        Create a cache file from the chunked HDF5 files.
        Parameters
        ----------
        fileprefix: str
            Prefix of files to be loaded. If None, we take the first prefix.
        virtualcache: bool
            Whether to use virtual caching.
        verbose: bool
            Whether to print messages.
        choose_prefix: bool
            Whether to choose the prefix if multiple are available.
        nonvirtual_datasets: list
            List of datasets to be created as non-virtual in any case.
        files: list, optional
            The selected snapshot shards, when already known.

        Returns
        -------
        None
        """
        config = get_config()
        print_msg = verbose
        if verbose is None:
            print_msg = config.get("print_cachefile_creation", True)
        if print_msg:
            log.info("Creating cache file, this may take a while...")
        if files is None:
            files, fileprefix = self._resolve_shards(fileprefix, choose_prefix)
        cachefp = return_hdf5cachepath(self.path, fileprefix=fileprefix)
        files = [os.path.abspath(path) for path in files]
        if not files:
            raise FileNotFoundError(f"No HDF5 shards found in {self.path}.")
        _check_snapshot_shard_count(files)

        # Replace the previous cache only after a new one has been written.
        staging = tempfile.TemporaryDirectory(
            prefix=".scida-cache-", dir=os.path.dirname(cachefp) if cachefp else None
        )
        staged_path = join(staging.name, "data.hdf5")
        try:
            create_mergedhdf5file(
                staged_path,
                files,
                virtual=virtualcache,
                nonvirtual_datasets=nonvirtual_datasets,
            )
            with h5py.File(staged_path, "r+") as hf:
                hf.attrs["_cachingcomplete"] = True
                hf.attrs["_cache_generation"] = uuid4().hex
            if cachefp is None:
                self.tempfile = staging
                self.location = staged_path
                log.warning(
                    "No caching directory specified. Initial file read will remain slow."
                )
            else:
                os.replace(staged_path, cachefp)
                self.location = cachefp
        finally:
            if self.tempfile is not staging:
                staging.cleanup()

    def load_cachefile(self, location, token="", chunksize="auto", **kwargs):
        """
        Load data from cache file.

        Parameters
        ----------
        location: str
            Location of cache file.
        token: str
            Token to be used for dask arrays.
        chunksize: str
            Chunksize for dask arrays.
        kwargs: dict
            Additional keyword arguments.

        Returns
        -------
        tuple
            Tuple of data and metadata.
        """
        try:
            self.file = h5py.File(location, "r")
        except (
            OSError
        ) as e:  # file potentially corrupted, raise InvalidCacheError and potentially recover
            raise InvalidCacheError(
                """Cache file '%s' might be invalid. An OSError '%s' was raised.
                Delete file and try again."""
                % (location, str(e))
            )
        hf = self.file
        cache_valid = False
        if "_cachingcomplete" in hf.attrs:
            cache_valid = hf.attrs["_cachingcomplete"]
        if not cache_valid:
            self.file.close()
            raise InvalidCacheError(
                "Cache file '%s' is not valid. Delete file and try again." % location
            )

        try:
            datadict = load_datadict_old(
                location,
                self.file,
                token=token,
                chunksize=chunksize,
                directory_files=self._directory_files,
                **kwargs,
            )
        except Exception:
            self.file.close()
            raise
        return datadict


def load_datadict_old(
    location,
    file,
    groups_load=None,
    token="",
    chunksize=None,
    derivedfields_kwargs=None,
    lazy=True,  # if true, call da.from_array delayed
    filetype="hdf5",
    withunits=False,
    directory_files=None,
    watch_source_directory=None,
):
    """
    Load data from HDF5/Zarr resource into a dictionary of dask arrays.
    Parameters
    ----------
    location: str
        Location of resource.
    file: h5py.File | zarr.hierarchy.Group
        File handle.
    groups_load: list
        List of groups to load.
    token: str
        Token to be used for dask arrays.
    chunksize: str
        Chunksize for dask arrays.
    derivedfields_kwargs: dict
        Keyword arguments for derived fields.
    lazy: bool
        Whether to load data lazily.
    filetype: str
        Filetype of resource.
    withunits: bool
        Whether to load units.
    directory_files: dict, optional
        Filenames already found by discovery, keyed by absolute directory path.
    watch_source_directory: str, optional
        Snapshot directory to check for newly arrived shards of a cached snapshot.

    Returns
    -------
    dict
        Dictionary of dask arrays.

    """
    # TODO: Refactor and rename function
    # inline_array: inline arrays in dask; intended to improve dask scheduling,
    # but doesn't work with h5py (needs h5pickle wrapper or zarr).
    inline_array = False

    data: dict[str, Any] = {}
    tree: dict[str, Any] = {}
    file_identity = None
    if filetype == "hdf5":
        walk_group(file, tree, get_attrs=True)
        _check_virtual_sources(
            file,
            tree["datasets"],
            tree["attrs"].get("/Header", {}),
            directory_files or {},
            watch_source_directory,
        )
        # Capture identity while the file is open, before deferred fields are built.
        stat = (
            os.fstat(file.id.get_vfd_handle())
            if os.name == "posix" and file.driver == "sec2"
            else os.stat(location)
        )
        file_identity = (
            os.path.realpath(location),
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            # Direct and directory loads must distinguish replacements at one path.
            tree["attrs"].get("/", {}).get("_cache_generation"),
        )
    elif filetype == "zarr":
        walk_zarrfile(location, tree)
    else:
        raise ValueError("Unknown filetype ''" % filetype)

    # hosting all data
    rootcontainer = FieldContainer(
        fieldrecipes_kwargs=derivedfields_kwargs, withunits=withunits
    )

    datagroups = []  # names of groups with datasets
    # othergroups = []  # names of groups without datasets
    # datasets = []  # list of datasets (relative path from root)
    # each dataset entry is a tuple of (relpath, shape, dtype)
    # attributes = {}  # dictionary of attributes
    # key holds the relpath to the group and the value a dictionary of the attribute data

    grps = tree["groups"]
    dts = tree["datasets"]
    for grp in grps:
        for dt in dts:
            dn = dt[0]
            if dn.startswith(grp):
                datagroups.append(grp)
                break

    # groups
    if groups_load is not None:
        datagroups = sorted([grp for grp in datagroups if grp in groups_load])

    # Make each datadict entry a FieldContainer
    for group in datagroups:
        get_container_from_path(group, rootcontainer, create_missing=True)

    # For multipart HDF5, location is the cache file for the selected prefix.
    source_token = tokenize(
        filetype, os.path.abspath(location), token, chunksize, file_identity
    )
    stored_names = (
        file["__dask_tokenize__"].attrs if "__dask_tokenize__" in file else {}
    )

    # datasets
    for i, dataset in enumerate(tree["datasets"]):
        # fpath is the path to the group containing given field
        # ignore if scalar
        if len(dataset[1]) == 0:
            continue
        fieldpath = dataset[0]
        fpath, _, fieldname = fieldpath.rpartition("/")
        toload = fpath == "" or fpath in datagroups
        if not toload:
            continue

        container = get_container_from_path(fpath, rootcontainer)
        # Stored names can repeat, so include them without replacing field identity.
        name = "Dataset-" + tokenize(
            source_token, fieldpath, stored_names.get(fieldpath.strip("/"))
        )

        # we do not support HDF5 vlen dtype
        if filetype == "hdf5":
            hds = file[fieldpath]
            dt = hds.dtype
            if h5py.check_vlen_dtype(dt):
                log.warning(
                    "HDF5 vlen dtypes not supported. Skip loading field '%s'"
                    % fieldname
                )
                continue

        # Only defer the first field if it can use _ScaledSource. UnitMixin
        # checks nonnumeric dtypes and converts CGS metadata on eager fields.
        defer_first = (
            filetype == "hdf5"
            and withunits in (True, "code")
            and dataset[2].kind in "iuf"
        )
        _add_hdf5arr_to_fieldcontainer(
            file,
            container,
            fieldpath,
            fieldname,
            name,
            chunksize,
            inline_array=inline_array,
            lazy=lazy and (i > 0 or defer_first),
        )

    data = rootcontainer

    dtsdict = {k[0]: k[1:] for k in tree["datasets"]}

    # create uids fields for all containers
    def create_uids(container: FieldContainer, path: str):
        """
        helper function to create unique ids for each container
        """
        nparts = -1
        keys = container.keys(withgroups=False, withrecipes=True)
        for k in keys:
            dpath = path + "/" + k
            shape = dtsdict[dpath][0]
            nparts = shape[0]
        if nparts > -1:
            # TODO: as we do not load any fields any more we do not have a reference for the dask chunking.
            container["uid"] = da.arange(nparts)
        else:
            log.debug("no uid created for %s" % container.name)

    walk_container(data, handler_group=create_uids)

    # attrs
    metadata = tree["attrs"]
    return data, metadata


def _check_virtual_sources(
    file, datasets, header, directory_files, watch_source_directory
):
    if VIRTUAL_SOURCES_PATH in file:
        sources = file[VIRTUAL_SOURCES_PATH][:]
    elif "_chunks" in file:
        # Legacy scida caches have no manifest. A field can exist in only some shards.
        sources = _legacy_virtual_sources(file)
    else:
        return

    refresh = watch_source_directory is not None
    if refresh:
        original = (
            file[SOURCE_SHARDS_PATH][:] if SOURCE_SHARDS_PATH in file else sources
        )
        if len(_source_families(original)) > 1:
            raise InvalidCacheError(
                f"Managed cache {file.filename} contains multiple shard families."
            )

    available = {}
    cache_directory = os.path.dirname(os.path.abspath(file.filename))
    missing = []
    source_paths = set()
    for source in sources:
        source = os.fsdecode(source)
        if source == ".":
            continue  # The virtual dataset references its own file.
        absolute = os.path.abspath(join(cache_directory, source))
        directory, filename = os.path.split(absolute)
        if directory not in available:
            filenames = directory_files.get(directory)
            if filenames is None:
                try:
                    filenames = _list_directory_files(directory)
                except (FileNotFoundError, NotADirectoryError):
                    filenames = []
            available[directory] = set(filenames)
        if filename in available[directory]:
            source_paths.add(absolute)
        else:
            # HDF5 also accepts relative paths from the current working directory.
            if not os.path.isabs(source) and os.path.isfile(source):
                source_paths.add(os.path.abspath(source))
            else:
                missing.append(absolute)
    if missing:
        names = ", ".join(sorted(missing)[:5])
        suffix = f" and {len(missing) - 5} more" if len(missing) > 5 else ""
        raise FileNotFoundError(
            f"Missing HDF5 shards referenced by {file.filename}: {names}{suffix}"
        )

    if not source_paths:
        return

    declared = None
    if SOURCE_SHARDS_PATH in file:
        if not refresh:
            return
        source_paths = {os.fsdecode(path) for path in original}
    elif isinstance(header, dict):
        # Legacy virtual mappings can omit shards that contributed only copied data.
        declared = _snapshot_shard_count_attr(header)

    if refresh:
        directory = os.path.abspath(watch_source_directory)
    elif declared is not None:
        directory = os.path.dirname(next(iter(source_paths)))
    else:
        return

    filenames = directory_files.get(directory, available.get(directory))
    if filenames is None:
        # A relative VDS source may have resolved outside the cache directory.
        filenames = _list_directory_files(directory)
    files = _find_added_shards(directory, filenames, source_paths, declared, refresh)
    if files is None:
        return
    if refresh:
        copied_fields = [path for path, _, _ in datasets if not file[path].is_virtual]
        raise _StaleVirtualCacheError(files, copied_fields)
    # Unmapped shards can already be represented by copied fields in a legacy cache.
    if not _legacy_cache_has_all_rows(datasets, files):
        raise InvalidCacheError(
            f"Stale legacy HDF5 cache {file.filename!r}: cached field lengths "
            "do not match the source shards. Rebuild the cache from the source shards."
        )


def _legacy_cache_has_all_rows(datasets, files):
    cached_rows = {
        path: shape[0]
        for path, shape, _ in datasets
        if shape and not path.lstrip("/").startswith("_chunks")
    }
    source_rows: dict[str, int] = {}
    for filename in files:
        tree: dict[str, Any] = {}
        with h5py.File(filename, "r") as shard:
            walk_group(shard, tree, scalar_to_attr=False)
        for path, shape, _ in tree["datasets"]:
            if shape and not path.lstrip("/").startswith("_chunks"):
                source_rows[path] = source_rows.get(path, 0) + shape[0]

    return source_rows == cached_rows


def _numbered_shard(filename):
    parts = os.path.basename(filename).rsplit(".", 2)
    if len(parts) == 3 and parts[1].isascii() and parts[1].isdigit():
        stem, index, extension = parts
        if extension in ("hdf5", "h5"):
            return (stem, extension), int(index)
    return None


def _legacy_virtual_sources(file):
    sources = set()

    def collect(name, obj):
        if isinstance(obj, h5py.Dataset) and obj.is_virtual:
            layout = obj.id.get_create_plist()
            sources.update(
                layout.get_virtual_filename(i)
                for i in range(layout.get_virtual_count())
            )

    file.visititems(collect)
    return sources


def _source_families(sources):
    return {
        shard[0]
        for source in sources
        if (shard := _numbered_shard(os.fsdecode(source))) is not None
    }


def _recorded_families(cache):
    if SOURCE_SHARDS_PATH in cache:
        return _source_families(cache[SOURCE_SHARDS_PATH][:])
    if VIRTUAL_SOURCES_PATH in cache:
        return _source_families(cache[VIRTUAL_SOURCES_PATH][:])
    if "_chunks" in cache:
        return _source_families(_legacy_virtual_sources(cache))
    return set()


def _cached_shard_families(path):
    if path is None or not os.path.isfile(path):
        return set()
    try:
        with h5py.File(path, "r") as cache:
            return _recorded_families(cache)
    except OSError:
        return set()


def _find_added_shards(directory, filenames, original_paths, declared, refresh):
    parsed = [_numbered_shard(path) for path in original_paths]
    if not all(parsed) or any(
        os.path.dirname(path) != directory for path in original_paths
    ):
        return None
    families = {family for family, _ in parsed}
    if len(families) != 1:
        return None
    family = families.pop()
    current = []
    for name in filenames:
        shard = _numbered_shard(name)
        if shard is not None and shard[0] == family:
            current.append((shard[1], join(directory, name)))

    expected = _parse_snapshot_shard_count(declared)
    if expected is not None:
        _validate_shard_indices(family, expected, sorted(index for index, _ in current))
    if (refresh or expected is not None) and original_paths < {
        path for _, path in current
    }:
        return [path for _, path in sorted(current)]
    return None


def _snapshot_shard_count_attr(header):
    declared = header.get("NumFilesPerSnapshot")
    if declared is None and "Ngroups_ThisFile" in header:
        declared = header.get("NumFiles")
    return declared


def _parse_snapshot_shard_count(declared):
    if declared is None:
        return None
    count = np.asarray(declared)
    if count.size == 0 or not np.issubdtype(count.dtype, np.integer):
        return None
    expected = int(count.flat[0])
    if count.size > 1 and not np.all(count == expected):
        raise ValueError("Conflicting HDF5 snapshot shard counts in the header.")
    return expected if expected > 0 else None


def _validate_shard_indices(family, expected, indices):
    # In a single-file snapshot the number can be the snapshot ID (snapshot.042.hdf5).
    if len(indices) == expected and (
        expected == 1 or all(i == index for i, index in enumerate(indices))
    ):
        return

    sample = ", ".join(str(index) for index in indices[:10])
    if len(indices) > 10:
        sample += ", ..."
    raise FileNotFoundError(
        f"Incomplete HDF5 snapshot {family[0]!r}: header declares {expected} shards "
        f"with indices 0 to {expected - 1}, found {len(indices)} shards ({sample})."
    )


def _check_snapshot_shard_count(files):
    # Unnumbered files and generic HDF5 collections keep their existing behavior.
    parsed = [_numbered_shard(path) for path in files]
    if not all(parsed):
        return
    with h5py.File(files[0], "r") as first:
        if "Header" not in first:
            return
        expected = _parse_snapshot_shard_count(
            _snapshot_shard_count_attr(first["Header"].attrs)
        )
    if expected is None:
        return

    family = parsed[0][0]
    if any(other != family for other, _ in parsed):
        raise ValueError("Cannot combine multiple HDF5 shard families.")
    _validate_shard_indices(family, expected, [index for _, index in parsed])


def determine_loader(path, **kwargs):
    """
    Determine loader from path.
    Parameters
    ----------
    path: str
        Path to resource.
    kwargs: dict
        Additional keyword arguments.

    Returns
    -------
    Loader
    """
    if os.path.isdir(path):
        if os.path.isfile(os.path.join(path, ".zgroup")):
            # object is a zarr object
            loader = ZarrLoader(path)
            return loader
        filenames = _list_directory_files(path)
        newpath = _cachefile_available_in_path(path, filenames=filenames, **kwargs)
        if newpath:  # check whether a virtual merged HDF5 file is present in folder
            loader = HDF5Loader(newpath)
        else:
            # otherwise expect this is a chunked HDF5 file
            loader = ChunkedHDF5Loader(path)
        loader._directory_files[os.path.abspath(path)] = filenames
    elif not os.path.exists(path):
        raise ValueError("Path '%s' does not exist" % path)
    elif str(path).endswith(".hdf5") or str(path).endswith(".h5"):
        # we are directly given a target file
        loader = HDF5Loader(path)
    elif str(path).endswith(".fits"):
        loader = FITSLoader(path)
    else:
        raise ValueError("Unknown filetype of path '%s'" % path)
    return loader


def load_metadata(path, **kwargs):
    """
    Take a quick glance at the metadata.
    Parameters
    ----------
    path: str
        Path to resource.
    kwargs: dict
        Additional keyword arguments.

    Returns
    -------
    dict
        Dictionary of attributes.
    """
    loader = determine_loader(path, **kwargs)
    metadata = loader.load_metadata(**kwargs)
    return metadata


def load_metadata_all(path, **kwargs):
    """
    Take a quick glance at the metadata.
    Parameters
    ----------
    path: str
        Path to resource.
    kwargs: dict
        Additional keyword arguments.

    Returns
    -------
    dict
        Dictionary of attributes.

    """
    loader = determine_loader(path, **kwargs)
    metadata = loader.load_metadata_all(**kwargs)
    return metadata


def load(path, **kwargs):
    """
    Load data from resource.
    Parameters
    ----------
    path: str
        Path to resource.
    kwargs: dict
        Additional keyword arguments.

    Returns
    -------
    tuple
        Tuple of data and metadata.
    """
    loader = determine_loader(path, **kwargs)
    data, metadata = loader.load(**kwargs)
    file = loader.file
    tmpfile = loader.tempfile
    return data, metadata, file, tmpfile


def _cachefile_available_in_path(
    path: str, fileprefix: str | None = "", filenames=None, **kwargs
) -> bool | str:
    """
    Check whether a virtual merged HDF5 file is present in folder.
    Parameters
    ----------
    path: str
    fileprefix: str | None
    kwargs: dict
        Additional keyword arguments.

    Returns
    -------
    bool | str
        False if no cache file is available, otherwise the path to the cache file.

    """
    try:
        chnkfiles = _get_chunkedfiles(
            path,
            fileprefix=fileprefix,
            filenames=filenames,
            choose_prefix=kwargs.get("choose_prefix", False),
        )
    except ValueError:
        return False
    if len(chnkfiles) == 0:
        return False
    fn = chnkfiles[0]
    p = pathlib.Path(fn)
    shard = _numbered_shard(p)
    if shard is None and len(chnkfiles) == 1 and p.suffix in (".hdf5", ".h5"):
        # An adjacent merged cache may be all that is left of this snapshot.
        try:
            with h5py.File(p, "r") as hf:
                if "_chunks" in hf:
                    return str(p)
        except OSError:
            return False
    if shard is None:
        return False
    (stem, extension), _ = shard
    pnew = p.parent / f"{stem}.{extension}"
    if pnew.is_file():
        recorded = _cached_shard_families(pnew)
        if recorded and recorded != {(stem, extension)}:
            raise InvalidCacheError(
                f"Adjacent cache {pnew} references a different shard family."
            )
        return str(pnew)
    return False


class _ScaledSource:
    """Multiply HDF5 selections after Dask has fused slices into the read."""

    def __init__(self, dataset, token, scale):
        self.dataset = dataset
        self.token = token
        self.scale = scale
        self.shape = dataset.shape
        self.ndim = dataset.ndim
        self.chunks = dataset.chunks
        self.dtype = (np.empty(0, dtype=dataset.dtype) * scale).dtype

    def __dask_tokenize__(self):
        return self.token, "scaled", self.scale, self.dtype.str

    def __getitem__(self, key):
        return self.dataset[key] * self.scale


# Serialize the nested dataset with Distributed's read-only HDF5 serializer.
register_generic(_ScaledSource)


def _add_hdf5arr_to_fieldcontainer(
    file,
    container,
    fieldpath,
    fieldname,
    name,
    chunksize,
    inline_array=False,
    lazy=True,
):
    """
    Add HDF5 array to field container.
    Parameters
    ----------
    file: h5py.File
        file handle
    container: FieldContainer
        container to add field to
    fieldpath: str
        path to field in file
    fieldname: str
        name of field
    name: str
        name of dask array
    chunksize: str
        chunksize for dask array
    inline_array: bool
        whether to inline array in dask
    lazy: bool
        whether to load array lazily

    Returns
    -------
    None
    """

    def field(arrs, **kwargs):
        hds = file[fieldpath]
        array_name = name
        scaled_units = None
        if isinstance(hds, h5py.Dataset):
            # UnitMixin populates the recipe after the loader registers it.
            units = (
                arrs._fieldrecipes[fieldname].units if lazy and arrs.withunits else None
            )
            if (
                isinstance(units, pint.Quantity)
                and isinstance(units.magnitude, Real)
                and units.magnitude != 1
                and hds.dtype.kind in "iuf"
            ):
                scaled_units = units
                hds = _ScaledSource(hds, name, units.magnitude)
            else:
                # DataFrame expressions tokenize the graph, including the live HDF5
                # source. Give this instance its field token without reading its data.
                hds.__dask_tokenize__ = lambda: name
            # Dask combines that token with the resolved chunk layout.
            array_name = None
        array = da.from_array(
            hds,
            chunks=chunksize,
            name=array_name,
            inline_array=inline_array,
        )

        if scaled_units is not None:
            return type(scaled_units)(array, scaled_units.units)
        return array

    if lazy:
        container.register_field(
            name=fieldname, description=fieldname + ": lazy field from disk"
        )(field)
    else:
        container[fieldname] = field(container)


def _list_directory_files(path):
    with os.scandir(path) as entries:
        return [entry.name for entry in entries if entry.is_file()]


def _get_chunkedfiles(
    path, fileprefix: str | None = "", choose_prefix=False, filenames=None
) -> list:
    """
    Get all files in directory with given prefix.
    Parameters
    ----------
    choose_prefix
    fileprefix: str | None
        Prefix of files to be loaded. If None, we take the first prefix.

    Returns
    -------

    """

    if filenames is None:
        filenames = _list_directory_files(path)
    families = _shard_families(filenames, fileprefix)
    family = _select_family(families, path, fileprefix, choose_prefix)
    return _family_files(path, family, families, filenames)


def _shard_families(filenames, fileprefix):
    families = {}
    for name in filenames:
        if name.startswith((".", "bak")) or not name.endswith((".hdf5", ".h5")):
            continue
        if fileprefix is not None and not name.startswith(fileprefix):
            continue
        shard = _numbered_shard(name)
        if shard is None:
            stem, suffix = os.path.splitext(name)
            family, index = (stem, suffix.lstrip(".")), -1
        else:
            family, index = shard
        families.setdefault(family, []).append((index, name))
    return families


def _select_family(families, path, fileprefix, choose_prefix):
    if not families:
        return None
    candidates = sorted(families)
    if fileprefix is None:
        return candidates[0]
    exact = [family for family in candidates if family[0] == fileprefix]
    if exact:
        candidates = exact
    if len(candidates) == 1:
        return candidates[0]
    if choose_prefix:
        # Sort first so equal-sized families have a stable tie-break.
        return max(
            candidates,
            key=lambda family: max(1, sum(i >= 0 for i, _ in families[family])),
        )
    raise ValueError(
        f"More than one file prefix in directory '{path}', specify 'fileprefix'."
    )


def _family_files(path, family, families, filenames):
    if family is None:
        return []
    # A visible transfer marker for the selected snapshot signals missing data.
    for name in filenames:
        if name.startswith(family[0] + ".") and name.lower().endswith(".partial"):
            index = name[len(family[0]) + 1 : -len(".partial")]
            if index.isdigit():
                raise ValueError(f"Incomplete HDF5 transfer in {path}: {name}")
    members = families[family]
    # A merged file beside numbered shards is handled separately as an adjacent cache.
    return [
        join(path, name)
        for index, name in sorted(members)
        if index >= 0 or len(members) == 1
    ]
