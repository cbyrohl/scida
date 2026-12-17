"""
Contains Series class for Arepo simulations.
"""

from __future__ import annotations

import os
import pathlib
from collections.abc import Sequence
from operator import index
from os.path import join

import h5py
import numpy as np

from scida.customs.gadgetstyle.series import (
    GadgetStyleSimulation,
    _split_snapshot_filename,
)
from scida.discovertypes import (
    CandidateStatus,
    Confidence,
    DetectionResult,
    Specificity,
)


def _locate_sublink_tree(
    postprocessing: pathlib.Path, snapnum: int, subfind_id: int
) -> tuple[pathlib.Path, int, int, int]:
    """Return the shard path, local row, root ID and last progenitor ID."""
    offset_path = postprocessing / "offsets" / f"offsets_{snapnum:03d}.hdf5"
    with h5py.File(offset_path, "r") as offsets:
        lookup = offsets["Subhalo/SubLink"]
        row = int(lookup["RowNum"][subfind_id])
        if row == -1:
            raise KeyError(
                f"No SubLink entry for subhalo {subfind_id} at snapshot {snapnum}"
            )
        root_id = int(lookup["SubhaloID"][subfind_id])
        last_id = int(lookup["LastProgenitorID"][subfind_id])
        starts = offsets["FileOffsets/SubLink"][()]

    # SubLink stores a complete progenitor subtree contiguously in one shard.
    shard = int(np.searchsorted(starts, row, side="right")) - 1
    if shard < 0:
        raise ValueError(f"Invalid SubLink offset for row {row}")
    start = row - int(starts[shard])
    tree_path = postprocessing / "trees" / "SubLink" / f"tree_extended.{shard}.hdf5"
    return tree_path, start, root_id, last_id


class ArepoSimulation(GadgetStyleSimulation):
    """A series representing an Arepo simulation."""

    _detection_specificity = Specificity.FAMILY

    def __init__(self, path, lazy=True, async_caching=False, **interface_kwargs):
        """
        Initialize an ArepoSimulation object.

        Parameters
        ----------
        path: str
            Path to the simulation folder, should contain "output" folder.
        lazy: bool
            Whether to load data files lazily.
        interface_kwargs: dict
            Additional keyword arguments passed to the interface.
        """
        # choose parent folder as path if we are passed "output" dir
        p = pathlib.Path(path)
        if p.name == "output":
            path = str(p.parent)
        prefix_dict = dict(paths="snapdir", gpaths="group")
        arg_dict = dict(gpaths="catalog")
        super().__init__(
            path,
            prefix_dict=prefix_dict,
            arg_dict=arg_dict,
            lazy=lazy,
            **interface_kwargs,
        )

    def get_sublink_tree(
        self,
        snapnum: int,
        subfind_id: int,
        fields: str | Sequence[str] | None = None,
        *,
        main_branch: bool = False,
    ) -> dict[str, np.ndarray]:
        """Read the progenitors of one subhalo from the TNG SubLink release.

        Parameters
        ----------
        snapnum : int
            Snapshot number in the simulation output.
        subfind_id : int
            Row of the subhalo in that snapshot's group catalog.
        fields : str or sequence of str, optional
            Tree fields to read. By default, read all fields.
        main_branch : bool, optional
            Follow only the main progenitor branch.

        Returns
        -------
        dict of str to numpy.ndarray
            Requested fields are read eagerly into memory in native catalog units.
            Rows begin with the selected subhalo and follow SubLink depth-first order.

        Raises
        ------
        KeyError
            The subhalo has no tree entry or a requested field is missing.
        ValueError
            The snapshot number or subhalo ID is negative, or the offsets and
            tree files disagree about the subhalo's location.
        FileNotFoundError
            The TNG offsets file or the required extended tree shard is missing.
        """
        snapnum, subfind_id = index(snapnum), index(subfind_id)
        if snapnum < 0 or subfind_id < 0:
            raise ValueError(
                "Snapshot number and catalog subhalo ID must be nonnegative"
            )

        tree_path, start, root_id, last_id = _locate_sublink_tree(
            pathlib.Path(self.path) / "postprocessing", snapnum, subfind_id
        )
        with h5py.File(tree_path, "r") as tree:
            ids = tree["SubhaloID"]
            if start >= len(ids) or ids[start] != root_id:
                raise ValueError(
                    f"SubLink offsets disagree with {tree_path} at row {start}"
                )
            if main_branch:
                leaf_id = int(tree["MainLeafProgenitorID"][start])
                if leaf_id > last_id:
                    raise ValueError(f"Invalid SubLink progenitor range in {tree_path}")
                last_id = leaf_id
            stop = start + (last_id - root_id) + 1
            if stop <= start or stop > len(ids) or ids[stop - 1] != last_id:
                raise ValueError(f"Invalid SubLink progenitor range in {tree_path}")

            if isinstance(fields, str):
                fields = [fields]
            names = tree.keys() if fields is None else fields
            return {name: tree[name][start:stop] for name in names}

    @classmethod
    def validate_path(cls, path, *args, **kwargs) -> CandidateStatus:
        """
        Validate a path as a candidate for this simulation class.

        Parameters
        ----------
        path: str
            Path to validate.
        args: list
            Additional positional arguments.
        kwargs:
            Additional keyword arguments.

        Returns
        -------
        CandidateStatus
            Whether the path is a candidate for this simulation class.
        """
        valid = CandidateStatus.NO
        if not os.path.isdir(path):
            return CandidateStatus.NO
        fns = os.listdir(path)
        if "gizmo_parameters.txt" in fns:
            return CandidateStatus.NO
        sprefixs = ["snapdir", "snapshot"]
        opath, files = path, fns
        if "output" in fns:
            opath = join(path, "output")
            files = os.listdir(opath)
        folders = [f for f in files if os.path.isdir(join(opath, f))]
        if any([f.startswith(k) for f in folders for k in sprefixs]):
            valid = CandidateStatus.MAYBE

        directory = pathlib.Path(opath)
        prefix = "snap"
        if any(
            name.startswith("snapdir_")
            and name.endswith(".hdf5")
            and (directory / name).is_file()
            for name in files
        ):
            prefix = "snapdir"
        snapshot_paths = cls._flat_snapshot_paths(
            directory, files, prefix, check_standalone=True
        )
        if len(snapshot_paths) > 1:
            return DetectionResult.match(
                Confidence.GENERIC_HEADER,
                specificity=cls._detection_specificity,
                evidence=("NumFilesPerSnapshot=1",),
            )
        return valid

    @classmethod
    def _flat_snapshot_paths(
        cls, directory, names, prefix="snap", *, check_standalone=False
    ):
        paths = super()._flat_snapshot_paths(directory, names, prefix)
        if len(paths) < 2:
            return paths

        snapshots = set()
        headers = []
        standalone = None
        for path in paths:
            snapshot, index = _split_snapshot_filename(path.name)
            if snapshot in snapshots or (index is not None and index != 0):
                return []
            snapshots.add(snapshot)
            if index is not None:
                headers.append(path)
            elif check_standalone and standalone is None:
                standalone = path

        # Automatic type detection also needs a representative standalone header.
        if standalone is not None:
            headers.append(standalone)
        for path in headers:
            with h5py.File(path, "r") as file:
                header = file.get("Header")
                count = (
                    header.attrs.get("NumFilesPerSnapshot")
                    if header is not None
                    else None
                )
                if getattr(count, "size", 1) != 1 or count != 1:
                    return []
        return paths
