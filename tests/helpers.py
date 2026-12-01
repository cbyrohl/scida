"""Small, editable HDF5 inputs for dataset integration tests."""

import h5py
import numpy as np


class DummyGadgetFile:
    def __init__(self):
        self.header = {
            "Time": 1.0,
            "Redshift": 0.0,
            "BoxSize": 100.0,
            "NumFilesPerSnapshot": 1,
            "Omega0": 0.3,
            "OmegaBaryon": 0.04,
            "OmegaLambda": 0.7,
            "HubbleParam": 0.7,
        }
        for flag in (
            "Sfr",
            "Cooling",
            "StellarAge",
            "Metals",
            "Feedback",
            "DoublePrecision",
            "IC_Info",
            "LptInitCond",
        ):
            self.header[f"Flag_{flag}"] = 0

        self.parameters = {}
        self.particles = {}
        self.path = None

    def write(self, path):
        with h5py.File(path, "w") as file:
            for name, attributes in (
                ("Header", self.header),
                ("Parameters", self.parameters),
            ):
                if attributes is not None:
                    file.create_group(name).attrs.update(attributes)
            for name, fields in self.particles.items():
                group = file.create_group(name)
                for field, values in fields.items():
                    group.create_dataset(field, data=values)
        self.path = path


class DummyGadgetSnapshotFile(DummyGadgetFile):
    """Change the header, parameters or particle arrays before calling write()."""

    def __init__(self, lengths=(1, 1, 0, 1, 1, 1)):
        super().__init__()
        self.header.update(
            NumPart_ThisFile=list(lengths),
            NumPart_Total=list(lengths),
            NumPart_Total_HighWord=[0] * 6,
            MassTable=[0] * 6,
        )
        for i, n in enumerate(lengths):
            self.particles[f"PartType{i}"] = {
                "Coordinates": np.zeros((n, 3)),
                "ParticleIDs": np.zeros(n, dtype=int),
                "Velocities": np.zeros((n, 3)),
            }
        self.particles["PartType0"].update(
            Masses=np.zeros(lengths[0]), Density=np.zeros(lengths[0])
        )


class DummyGadgetCatalogFile(DummyGadgetFile):
    def __init__(self):
        super().__init__()
        self.header.update(
            Ngroups_ThisFile=1,
            Ngroups_Total=1,
            Nsubgroups_ThisFile=1,
            Nsubgroups_Total=1,
        )
        for prefix in ("Group", "Subhalo"):
            lengths = np.ones((1, 6), dtype=int)
            self.particles[prefix] = {
                f"{prefix}Pos": np.zeros((1, 3)),
                f"{prefix}Mass": np.zeros(1),
                f"{prefix}Vel": np.zeros((1, 3)),
                f"{prefix}LenType": lengths,
                f"{prefix}Len": lengths.sum(axis=1),
            }
        self.particles["Subhalo"]["SubhaloGrNr"] = np.zeros(1, dtype=int)


class DummyTNGFile(DummyGadgetSnapshotFile):
    def __init__(self):
        super().__init__()
        self.header.update(
            BoxSize=35000.0,
            UnitLength_in_cm=3.085678e21,
            UnitMass_in_g=1.989e43,
            UnitVelocity_in_cm_per_s=100000.0,
        )
        self.parameters["InitCondFile"] = (
            "/zhome/academic/HLRS/lha/zahapill/ics/ics_illustrisTNGboxes/L35n2160TNG/output/ICs"
        )
        self.particles["PartType0"]["StarFormationRate"] = np.zeros(
            self.header["NumPart_Total"][0]
        )
