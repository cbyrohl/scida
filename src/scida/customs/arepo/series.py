"""
Contains Series class for Arepo simulations.
"""

from __future__ import annotations

import os
import pathlib
from os.path import join

import h5py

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
