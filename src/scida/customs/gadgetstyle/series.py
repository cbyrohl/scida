"""
Defines a series representing a Gadget-style simulation.
"""

from __future__ import annotations

import os
import pathlib
from pathlib import Path

from scida.discovertypes import _determine_mixins, _determine_type
from scida.interface import create_datasetclass_with_mixins
from scida.series import DatasetSeries


class GadgetStyleSimulation(DatasetSeries):
    """A series representing a Gadget-style simulation."""

    def __init__(
        self,
        path,
        prefix_dict: dict | None = None,
        subpath_dict: dict | None = None,
        arg_dict: dict | None = None,
        lazy=True,
        **interface_kwargs,
    ):
        """
        Initialize a GadgetStyleSimulation object.

        Parameters
        ----------
        path: str
            Path to the simulation folder, should contain "output" folder.
        prefix_dict: dict
        subpath_dict: dict
        arg_dict: dict
        lazy: bool
        interface_kwargs: dict
        """
        self.path = path
        self.name = os.path.basename(path)
        if prefix_dict is None:
            prefix_dict = dict()
        if subpath_dict is None:
            subpath_dict = dict()
        if arg_dict is None:
            arg_dict = dict()
        p = Path(path)
        if not (p.exists()):
            raise ValueError("Specified path '%s' does not exist." % path)
        paths_dict = dict()
        keys = []
        for d in [prefix_dict, subpath_dict, arg_dict]:
            keys.extend(list(d.keys()))
        keys = set(keys)
        for k in keys:
            subpath = subpath_dict.get(k, "output")
            sp = p / subpath
            # by default, we assume that we are given a folder that has an "output" subfolder.
            # this is not always the case - for example for subboxes.
            # in such case, we attempt to continue with the given path.
            if not sp.exists():
                sp = p

            # normally, runs have subfolders for each snapshot...
            found_prefix = False
            prefix = _get_snapshotfolder_prefix(sp)
            prefix = prefix_dict.get(k, prefix)
            if not sp.exists():
                if k != "paths":
                    continue  # do not require optional sources
                raise ValueError("Specified path '%s' does not exist." % (p / subpath))
            fns = os.listdir(sp)
            prfxs = {
                f.split("_", 1)[0]
                for f in fns
                if f.startswith(prefix)
                and (f.rsplit("_", 1)[-1].isdigit() or f.endswith(".hdf5"))
            }
            if len(prfxs) == 0:
                if k != "paths":
                    continue  # do not require optional sources
            else:
                found_prefix = True
                prfx = prfxs.pop()
            # ... however, sometimes runs have single-file hdf5 snapshots
            if found_prefix:
                paths = sorted(
                    entry
                    for entry in sp.glob(prfx + "_*")
                    if entry.name.rsplit("_", 1)[-1].isdigit()
                    or entry.suffix == ".hdf5"
                )
                if k == "paths":
                    flat_files = [
                        entry.name
                        for entry in paths
                        if entry.suffix == ".hdf5" and entry.is_file()
                    ]
                    has_snapshot_directories = any(
                        entry.name.rsplit("_", 1)[-1].isdigit() and entry.is_dir()
                        for entry in paths
                    )
                    if flat_files and not has_snapshot_directories:
                        paths = self._flat_snapshot_paths(sp, flat_files, prfx)
            else:
                paths = self._flat_snapshot_paths(sp, fns)
            if not paths or (not found_prefix and len(paths) < 2):
                raise ValueError(
                    "Could not find any files with prefix '%s' in '%s'." % (prefix, sp)
                )

            paths_dict[k] = paths

        paths = paths_dict.pop("paths", None)
        if paths is None:
            raise ValueError("Could not find any snapshot paths.")
        try:
            paths.sort(key=_snapshot_number)
        except ValueError:
            pass  # Discovery already sorted nonstandard export names by filename.

        snapshot_keys = [
            _snapshot_key(path, prefix_dict.get("paths", "")) for path in paths
        ]
        for key, companions in paths_dict.items():
            arg = arg_dict.get(key, "catalog")
            if arg not in interface_kwargs:
                interface_kwargs[arg] = _match_companions(
                    snapshot_keys, companions, prefix_dict.get(key, "")
                )

        p = paths[0]
        cls = _determine_type(p)[1][0]

        mixins = _determine_mixins(path=p)
        cls = create_datasetclass_with_mixins(cls, mixins)

        super().__init__(paths, datasetclass=cls, lazy=lazy, **interface_kwargs)

    @classmethod
    def _flat_snapshot_paths(cls, directory, names, prefix="snap"):
        return sorted(
            directory / name
            for name in names
            if name.startswith(prefix + "_")
            and name.endswith(".hdf5")
            and (directory / name).is_file()
        )


def _split_snapshot_filename(name):
    stem = name.removesuffix(".hdf5")
    snapshot, separator, index = stem.rpartition(".")
    if separator and index.isascii() and index.isdigit():
        return snapshot, int(index)
    return stem, None


def _snapshot_number(path):
    stem, _ = _split_snapshot_filename(path.name)
    return int(stem.rsplit("_", 1)[-1])


def _snapshot_key(path: Path, prefix: str) -> str:
    """Drop the file family and zero padding, retaining named export qualifiers."""
    stem, _ = _split_snapshot_filename(path.name)
    if not stem.startswith(prefix + "_"):
        prefix = stem.partition("_")[0]  # e.g. "groups_042" with the prefix "group"
    label = stem.removeprefix(prefix + "_")
    number, separator, suffix = label.partition("_")
    if number.isascii() and number.isdigit():
        return str(int(number)) + separator + suffix
    return label


def _match_companions(
    snapshot_keys: list[str], companions: list[Path], prefix: str
) -> list[Path | None]:
    """Align one family of optional inputs to the ordered snapshots."""
    by_key: dict[str, Path | None] = dict.fromkeys(snapshot_keys)
    for path in companions:
        key = _snapshot_key(path, prefix)
        if key in by_key:
            if by_key[key] is not None:
                raise ValueError(f"Ambiguous catalog paths: {by_key[key]} and {path}")
            by_key[key] = path
    return [by_key[key] for key in snapshot_keys]


def _get_snapshotfolder_prefix(path) -> str:
    """Try to infer the snapshot folder prefix"""
    p = pathlib.Path(path)
    if not p.exists():
        raise ValueError("Specified path '%s' does not exist." % path)
    fns = os.listdir(p)
    fns = [f for f in fns if os.path.isdir(p / f)]
    # find most occuring prefix
    prefixes = [f.split("_")[0] for f in fns]
    if len(prefixes) == 0:
        return ""
    prefix = max(set(prefixes), key=prefixes.count)
    return prefix
