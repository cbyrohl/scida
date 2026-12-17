import dask.array as da
import numpy as np
import pytest

from scida.fields import FieldContainer
from scida.interfaces.mixins.spatial import SpatialCartesian3DMixin

pytestmark = pytest.mark.unit


class InMemoryDataset:
    def __init__(self, data):
        self.data = data
        self.header = {"BoxSize": 10.0}


class SpatialDataset(SpatialCartesian3DMixin, InMemoryDataset):
    pass


@pytest.mark.parametrize(
    "species, field",
    [
        ("PartType0", "Coordinates"),
        ("PartType1", "Position"),
        ("Group", "GroupPos"),
        ("Subhalo", "SubhaloPos"),
    ],
)
def test_coordinate_alias_resolves_to_original_field(species, field):
    data = FieldContainer()
    data.add_container(species)
    coords = da.from_array([[1.0, 2.0, 3.0]])
    data[species][field] = coords
    dataset = SpatialDataset(data)

    assert dataset.get_coords(species) is coords
    assert data[species]["Coordinates"] is coords


def test_missing_coordinate_field():
    data = FieldContainer()
    data.add_container("Group")
    assert SpatialDataset(data).get_coords("Group") is None


def test_periodic_cutout_on_chunked_coordinates():
    data = FieldContainer()
    data.add_container("Group")
    data["Group"]["GroupPos"] = da.from_array(
        [[0.1, 2, 3], [9.9, 2, 3], [5, 2, 3], [0, 4, 3], [0, 2, 5]],
        chunks=(2, 3),
    )
    dataset = SpatialDataset(data)

    mask = dataset.rectangular_cutout_mask([0, 2, 3], [1, 2, 3], parttype="Group")

    assert isinstance(mask, da.Array)
    np.testing.assert_array_equal(mask.compute(), [True, True, False, False, False])
