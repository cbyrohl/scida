"""Build the small TNG snapshot and halo catalog used by the documentation tests."""

from pathlib import Path

import numpy as np

from tests.helpers import DummyGadgetCatalogFile, DummyTNGFile


def write_demo_snapshot(root: Path) -> Path:
    snapdir = root / "snapdir_030"
    groupsdir = root / "groups_030"
    snapdir.mkdir()
    groupsdir.mkdir()

    snapshot = DummyTNGFile()
    catalog = DummyGadgetCatalogFile()
    for file in (snapshot, catalog):
        file.header.update(Git_commit=b"demo", Redshift=2.0, Time=1 / 3)
    catalog.parameters.update(snapshot.parameters)
    for key in (
        "BoxSize",
        "UnitLength_in_cm",
        "UnitMass_in_g",
        "UnitVelocity_in_cm_per_s",
    ):
        catalog.header[key] = snapshot.header[key]

    # Two shards, with one particle of each populated type per shard.
    counts = 2 * np.asarray(snapshot.header["NumPart_ThisFile"])
    snapshot.header.update(NumFilesPerSnapshot=2, NumPart_Total=counts)
    gas = snapshot.particles["PartType0"]
    gas.update(Masses=[1e-4], ElectronAbundance=[1.0], InternalEnergy=[2e3])
    snapshot.particles["PartType5"].update(Masses=[1e-3], BH_Mass=[2e-4])
    for index in range(2):
        gas["Density"] = [1e-5 * (index + 1)]
        gas["Coordinates"] = [[index + 1.0, 2.0, 3.0]]
        snapshot.write(snapdir / f"snap_030.{index}.hdf5")

    # The central subhalo owns all the particles of the single FoF group.
    catalog.header["NumFilesPerSnapshot"] = 1
    for name in ("Group", "Subhalo"):
        fields = catalog.particles[name]
        fields[name + "LenType"] = [counts]
        fields[name + "Len"] = [counts.sum()]
    catalog.particles["Group"].update(GroupFirstSub=[0], GroupNsubs=[1])
    catalog.write(groupsdir / "fof_subhalo_tab_030.0.hdf5")
    return snapdir
