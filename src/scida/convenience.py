from __future__ import annotations

import copy
import hashlib
import logging
import os
import pathlib
import shutil
import sys
import tarfile
import tempfile
import time
from typing import TYPE_CHECKING, Any

import requests
from filelock import FileLock
from tqdm import tqdm

from scida.series import DatasetSeries

if TYPE_CHECKING:
    from scida.interface import BaseDataset

from scida.config import get_config
from scida.discovertypes import (
    _determine_mixins,
    _determine_type,
    _determine_type_from_simconfig,
)
from scida.interfaces.mixins import UnitMixin
from scida.io import load_metadata
from scida.registries import dataseries_type_registry, dataset_type_registry

log = logging.getLogger(__name__)


def _stream_download(url: str, path: pathlib.Path, progressbar: bool) -> None:
    with requests.get(url, stream=True) as response:
        response.raise_for_status()
        length = response.headers.get("content-length", "")
        # iter_content yields decoded bytes, while Content-Length is on the wire.
        encoding = response.headers.get("content-encoding", "identity").lower()
        total = int(length) if length.isdecimal() and encoding == "identity" else None
        with path.open("wb") as output, tqdm(
            total=total,
            desc="Downloaded",
            unit="B",
            unit_scale=True,
            disable=not progressbar,
            file=sys.stdout,
        ) as progress:
            for chunk in response.iter_content(chunk_size=2**22):
                output.write(chunk)
                progress.update(len(chunk))
            if total is not None and output.tell() != total:
                raise requests.exceptions.ChunkedEncodingError(
                    f"Expected {total} bytes, received {output.tell()}."
                )


def _download(
    url: str,
    path: pathlib.Path,
    progressbar: bool = True,
    overwrite: bool = False,
    *,
    staging_dir: pathlib.Path | None = None,
) -> None:
    """Stream to a temporary file on the destination filesystem before publishing."""
    if path.exists() and not overwrite:
        raise ValueError("Target path '%s' already exists." % path)

    with tempfile.TemporaryDirectory(
        dir=staging_dir or path.parent, prefix=".scida-download-"
    ) as tmp:
        staged = pathlib.Path(tmp) / "payload"
        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            try:
                _stream_download(url, staged, progressbar)
                break
            except (
                requests.exceptions.HTTPError,
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                requests.exceptions.ChunkedEncodingError,
            ) as error:
                if attempt == max_attempts:
                    raise
                reason = type(error).__name__
                if isinstance(error, requests.exceptions.HTTPError):
                    if error.response is None or error.response.status_code < 500:
                        raise
                    reason = f"HTTP {error.response.status_code}"
                delay = 2**attempt
                log.warning(
                    "Download failed (%s), retrying in %ds (attempt %d/%d)...",
                    reason,
                    delay,
                    attempt,
                    max_attempts,
                )
                time.sleep(delay)

        if overwrite:
            staged.replace(path)
        else:
            os.link(staged, path)


def download_and_extract(
    url: str, path: pathlib.Path, progressbar: bool = True, overwrite: bool = False
):
    """
    Download and extract the regular files and directories in a tar.gz archive.

    Parameters
    ----------
    url: str
        The url to download from.
    path: pathlib.Path
        The path to download to.
    progressbar: bool
        Whether to show a progress bar.
    overwrite: bool
        Whether to overwrite an existing file.
    Returns
    -------
    str
        The path to the extracted file(s).
    """
    _download(url, path, progressbar=progressbar, overwrite=overwrite)
    destination = path.parent.resolve()
    archive_path = path.resolve()
    try:
        with tarfile.open(path, "r:gz") as tar:
            members = tar.getmembers()
            if not members:
                raise ValueError("Cannot extract an empty archive.")

            targets = []
            for member in members:
                name = pathlib.PurePosixPath(member.name)
                target = (destination / member.name).resolve()
                if (
                    name.is_absolute()
                    or ".." in name.parts
                    or not target.is_relative_to(destination)
                    or target == archive_path
                ):
                    raise ValueError(f"Unsafe archive path: {member.name!r}")
                if not (member.isfile() or member.isdir()):
                    raise ValueError(f"Unsupported archive entry: {member.name!r}")
                targets.append(target)

            for member, target in zip(members, targets):
                if member.isdir():
                    target.mkdir(mode=0o755, parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
                    with tar.extractfile(member) as source, target.open("wb") as output:
                        shutil.copyfileobj(source, output)
                    target.chmod(0o644)
    finally:
        path.unlink(missing_ok=True)

    return os.path.join(path.parent, members[0].name)


def _archive_contents(directory: pathlib.Path) -> pathlib.Path | None:
    """Locate the dataset in a completed new or legacy extraction."""
    try:
        entries = list(directory.iterdir())
    except FileNotFoundError:
        return None
    if not entries or directory / "archive.tar.gz" in entries:
        return None
    return entries[0] if len(entries) == 1 else directory


def _cached_archive(url: str, directory: pathlib.Path, overwrite: bool) -> pathlib.Path:
    if not overwrite:
        cached = _archive_contents(directory)
        if cached is not None:
            return cached

    # Serialize archive writers. Readers can keep using the old extraction during transfer.
    previous = directory.with_name(f".{directory.name}.previous")
    with FileLock(directory.with_name(f".{directory.name}.lock")):
        if previous.exists():
            if directory.exists():
                shutil.rmtree(previous)
            else:
                previous.rename(directory)
        if not overwrite:
            cached = _archive_contents(directory)
            if cached is not None:
                return cached

        with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
            staged = pathlib.Path(tmp) / "extracted"
            staged.mkdir()
            download_and_extract(url, staged / "archive.tar.gz", overwrite=True)
            contents = _archive_contents(staged)
            if contents is None:
                raise ValueError(f"Archive contains no dataset: {url}")
            if directory.exists():
                directory.rename(previous)
            try:
                staged.rename(directory)
            except BaseException:
                if previous.exists():
                    previous.rename(directory)
                raise
            if previous.exists():
                shutil.rmtree(previous)
            return directory / contents.relative_to(staged)


def get_testdata(name: str) -> str:
    """
    Get path to test data identifier.

    Parameters
    ----------
    name: str
        Name of test data.
    Returns
    -------
    str
    """
    config = get_config()
    tdpath: str | None = config.get("testdata_path", None)
    if tdpath is None:
        raise ValueError("Test data directory not specified in configuration")
    if not os.path.isdir(tdpath):
        raise ValueError("Invalid test data path")
    res = {f: os.path.join(tdpath, f) for f in os.listdir(tdpath)}
    if name not in res.keys():
        raise ValueError("Specified test data not available.")
    return res[name]


def find_path(path, overwrite=False) -> str:
    """
    Find path to dataset.

    Parameters
    ----------
    path: str
    overwrite: bool
        Only for remote datasets. Whether to overwrite an existing download.

    Returns
    -------
    str

    """
    config = get_config()
    path = os.path.expanduser(path)
    if os.path.exists(path):
        # datasets on disk
        pass
    elif len(path.split(":")) > 1:
        # check different alternative backends
        databackend = path.split("://")[0]
        dataname = path.split("://")[1]
        if databackend in ["http", "https"]:
            # dataset on the internet
            savepath = config.get("download_path", None)
            if savepath is None:
                log.info(
                    "Have not specified 'download_path' in config. Using 'cache_path' instead."
                )
                savepath = config.get("cache_path")
            savepath = os.path.expanduser(savepath)
            savepath = pathlib.Path(savepath)
            savepath.mkdir(parents=True, exist_ok=True)
            urlhash = str(
                int(hashlib.sha256(path.encode("utf-8")).hexdigest(), 16) % 10**8
            )
            savepath = savepath / ("download" + urlhash)
            # determine filename and whether this is an archive
            url_basename = os.path.basename(path.split("?")[0].rstrip("/"))
            is_archive = url_basename.endswith((".tar.gz", ".tgz"))
            if is_archive:
                path = _cached_archive(path, savepath, overwrite)
            else:
                savepath.mkdir(exist_ok=True)
                filepath = savepath / (url_basename or "download")
                if overwrite or not filepath.is_file():
                    _download(
                        path, filepath, overwrite=True, staging_dir=savepath.parent
                    )
                path = savepath
        elif databackend == "testdata":
            path = get_testdata(dataname)
        else:
            # potentially custom dataset.
            resources = config.get("resources", {})
            if databackend not in resources:
                raise ValueError("Unknown resource '%s'" % databackend)
            r = resources[databackend]
            if dataname not in r:
                raise ValueError(
                    "Unknown dataset '%s' in resource '%s'" % (dataname, databackend)
                )
            path = os.path.expanduser(r[dataname]["path"])
    else:
        found = False
        if "datafolders" in config:
            for folder in config["datafolders"]:
                folder = os.path.expanduser(folder)
                if os.path.exists(os.path.join(folder, path)):
                    path = os.path.join(folder, path)
                    found = True
                    break
        if not found:
            raise ValueError("Specified path '%s' unknown." % path)
    return path


def load(
    path: str,
    units: bool | str = True,
    unitfile: str = "",
    overwrite: bool = False,
    force_class: type | None = None,
    **kwargs: Any,
) -> BaseDataset | DatasetSeries:
    """
    Load a dataset or dataset series from a given path.
    This function will automatically determine the best-matching
    class to use and return the initialized instance.

    Parameters
    ----------
    path: str
        Path to dataset or dataset series. Usually the base folder containing all files of a given dataset/series.
    units: bool
        Whether to load units.
    unitfile: str
        Can explicitly pass path to a unitfile to use.
    overwrite: bool
        Whether to overwrite an existing cache.
    force_class: object
        Force a specific class to be used.
    kwargs: dict
        Additional keyword arguments to pass to the class.

    Returns
    -------
    Union[Dataset, DatasetSeries]:
        Initialized dataset or dataset series.
    """

    from scida.init import _ensure_distributed_if_needed

    _ensure_distributed_if_needed()

    path = find_path(path, overwrite=overwrite)

    if "catalog" in kwargs:
        c = kwargs["catalog"]
        query_path = True
        query_path &= c is not None
        query_path &= not isinstance(c, bool)
        query_path &= not isinstance(c, list)
        query_path &= c != "none"
        if query_path:
            kwargs["catalog"] = find_path(c, overwrite=overwrite)

    # determine dataset class
    reg: dict[str, type] = dict()
    reg.update(**dataset_type_registry)
    reg.update(**dataseries_type_registry)

    path = os.path.realpath(path)
    cls = _determine_type(path, **kwargs)[1][0]

    msg = "Dataset is identified as '%s' via _determine_type." % cls
    log.debug(msg)

    # any identifying metadata?
    classtype = "dataset"
    if issubclass(cls, DatasetSeries):
        classtype = "series"
    cls_simconf = _determine_type_from_simconfig(path, classtype=classtype, reg=reg)

    if cls_simconf and not issubclass(cls, cls_simconf):
        oldcls = cls
        cls = cls_simconf
        if oldcls != cls:
            msg = "Dataset is identified as '%s' via the simulation config replacing prior candidate '%s'."
            log.debug(msg % (cls, oldcls))
        else:
            msg = "Dataset is identified as '%s' via the simulation config, identical to prior candidate."
            log.debug(msg % cls)

    if force_class is not None:
        cls = force_class

    # determine additional mixins not set by class
    mixins = []
    if hasattr(cls, "_unitfile"):
        unitfile = cls._unitfile
    if unitfile:
        if not units:
            units = True
        kwargs["unitfile"] = unitfile

    if units:
        mixins.append(UnitMixin)
        kwargs["units"] = units

    msg = "Inconsistent overwrite_cache, please only use 'overwrite' in load()."
    assert kwargs.get("overwrite_cache", overwrite) == overwrite, msg
    kwargs["overwrite_cache"] = overwrite

    # we append since unit mixin is added outside of this func right now
    metadata_raw = dict()
    if classtype == "dataset":
        metadata_raw = load_metadata(path, fileprefix=None)
    other_mixins = _determine_mixins(path=path, metadata_raw=metadata_raw)
    mixins += other_mixins

    log.debug("Adding mixins '%s' to dataset." % mixins)
    if hasattr(cls, "_mixins"):
        cls_mixins = cls._mixins
        for m in cls_mixins:
            # remove duplicates
            if m in mixins:
                mixins.remove(m)

    instance = cls(path, mixins=mixins, **kwargs)
    return instance


def get_dataset_by_name(name: str) -> str | None:
    """
    Get dataset name from alias or name found in the configuration files.

    Parameters
    ----------
    name: str
        Name or alias of dataset.

    Returns
    -------
    str
    """
    dname = None
    c = get_config()
    if "datasets" not in c:
        return dname
    datasets = copy.deepcopy(c["datasets"])
    if name in datasets:
        dname = name
    else:
        # could still be an alias
        for k, v in datasets.items():
            if "aliases" not in v:
                continue
            if name in v["aliases"]:
                dname = k
                break
    return dname


def get_datasets_by_props(**kwargs):
    """
    Get dataset names by properties.

    Parameters
    ----------
    kwargs: dict
        Properties to match.

    Returns
    -------
    list[str]:
        List of dataset names.
    """
    dnames: list[str] = []
    c = get_config()
    if "datasets" not in c:
        return dnames
    datasets = copy.deepcopy(c["datasets"])
    for k, v in datasets.items():
        props = v.get("properties", {})
        match = True
        for pk, pv in kwargs.items():
            if pk not in props:
                match = False
                break
            if props[pk] != pv:
                match = False
                break
        if match:
            dnames.append(k)
    return dnames


def get_dataset_candidates(name=None, props=None):
    """
    Get dataset candidates by name or properties.

    Parameters
    ----------
    name: str | None
        Name or alias of dataset.
    props: dict | None
        Properties to match.

    Returns
    -------
    list[str]:
        List of candidate dataset names.

    """
    if name is not None:
        dnames = [get_dataset_by_name(name)]
        return dnames
    if props is not None:
        dnames = get_datasets_by_props(**props)
        return dnames
    raise ValueError("Need to specify name or properties.")


def get_dataset(name=None, props=None):
    """
    Get dataset by name or properties.
    Parameters
    ----------
    name: str | None
        Name or alias of dataset.
    props: dict | None
        Properties to match.

    Returns
    -------
    str:
        Dataset name.

    """
    dnames = get_dataset_candidates(name=name, props=props)
    if len(dnames) > 1:
        raise ValueError("Too many dataset candidates.")
    elif len(dnames) == 0:
        raise ValueError("No dataset candidate found.")
    return dnames[0]
