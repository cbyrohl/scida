import h5py
import numpy as np
import pytest

from scida import load
from scida.fields import FieldContainer

pytestmark = pytest.mark.integration


@pytest.fixture
def survey(tmp_path):
    path = tmp_path / "survey.hdf5"
    with h5py.File(path, "w") as file:
        file["Flux"] = np.array([1.25, 2.5], dtype=np.float32)
        file["Flux"].attrs["units"] = "watt"
        file["PartType0/Masses"] = np.array([17, 23, 42], dtype=np.uint32)
        file["PartType0/Masses"].attrs["units"] = "gram"
        file["Survey/Camera/Flux"] = np.array([[3, 5], [7, 11]], dtype=np.float64)
        file["Survey/Camera/Flux"].attrs["units"] = "erg / second"
    return path


@pytest.mark.parametrize("with_units", [False, True])
def test_save_all_fields_round_trip(survey, tmp_path, with_units):
    source = load(survey, units=with_units)
    camera = source.data["Survey"]["Camera"]

    @camera.register_field(name="DoubleFlux")
    def double_flux(container):
        return 2 * container["Flux"]

    output = tmp_path / "saved.zarr"
    source.save(str(output))
    restored = load(output, units=with_units)
    for path, expected, unit in [
        (["Flux"], [1.25, 2.5], "watt"),
        (["PartType0", "Masses"], [17, 23, 42], "gram"),
        (["Survey", "Camera", "Flux"], [[3, 5], [7, 11]], "erg / second"),
        (["Survey", "Camera", "DoubleFlux"], [[6, 10], [14, 22]], "erg / second"),
    ]:
        before, after = source.data, restored.data
        for key in path:
            before, after = before[key], after[key]
        assert after.dtype == before.dtype
        assert after.shape == np.shape(expected)
        if with_units:
            assert after.units == restored.ureg.Unit(unit)
            after = after.magnitude
        np.testing.assert_array_equal(after.compute(), expected)


def test_filtered_save_preserves_supplied_arrays_and_skips_other_fields(
    survey, tmp_path
):
    source = load(survey, units=False)
    camera = source.data["Survey"]["Camera"]

    @camera.register_field(name="Unused")
    def unused(container):
        pytest.fail("Saving selected fields evaluated an unrelated recipe")

    masses = source.data["PartType0"]["Masses"]
    output = tmp_path / "selection.zarr"
    source.save(
        str(output),
        fields={
            "PartType0": ["Masses"],
            "Selected": {
                "Peak": camera["Flux"].max(axis=1),
                "AboveThreshold": masses[masses > 17],
            },
        },
        cast_uints=True,
    )
    restored = load(output, units=False)
    assert set(restored.data.keys()) == {"PartType0", "Selected"}
    np.testing.assert_array_equal(
        restored.data["PartType0"]["Masses"].compute(), [17, 23, 42]
    )
    np.testing.assert_array_equal(restored.data["Selected"]["Peak"].compute(), [5, 11])
    above = restored.data["Selected"]["AboveThreshold"]
    assert above.dtype == np.dtype("int32")
    np.testing.assert_array_equal(above.compute(), [23, 42])


@pytest.mark.parametrize("with_units", [False, True])
def test_select_root_and_nested_paths(survey, tmp_path, with_units):
    source = load(survey, units=with_units)
    output = tmp_path / "selected-paths.zarr"
    source.save(str(output), fields={"": ["Flux"], "Survey/Camera": ["Flux"]})
    restored = load(output, units=with_units)
    data = restored.data
    assert set(data.keys()) == {"Flux", "Survey"}
    root_flux = data["Flux"]
    camera_flux = data["Survey"]["Camera"]["Flux"]
    if with_units:
        assert root_flux.units == restored.ureg.watt
        assert camera_flux.units == restored.ureg.erg / restored.ureg.second
        root_flux = root_flux.magnitude
        camera_flux = camera_flux.magnitude
    np.testing.assert_array_equal(root_flux.compute(), [1.25, 2.5])
    np.testing.assert_array_equal(camera_flux.compute(), [[3, 5], [7, 11]])


def test_save_supplied_fieldcontainer(survey, tmp_path):
    source = load(survey, units=False)
    selected = FieldContainer(containers=["Photometry"])
    selected["Total"] = source.data["Flux"]
    selected["Photometry"]["Peak"] = source.data["Survey"]["Camera"]["Flux"].max(axis=1)
    output = tmp_path / "selection.zarr"
    source.save(str(output), fields=selected)
    data = load(output, units=False).data
    assert set(data.keys()) == {"Total", "Photometry"}
    np.testing.assert_array_equal(data["Total"].compute(), [1.25, 2.5])
    np.testing.assert_array_equal(data["Photometry"]["Peak"].compute(), [5, 11])


def test_save_header_group_with_attributes_and_fields(gadgetfile_dummy, tmp_path):
    with h5py.File(gadgetfile_dummy.path, "r+") as file:
        file["Header/Counts"] = [4, 7, 9]
        file["Header"].attrs["RunLabel"] = "survey"
    source = load(gadgetfile_dummy.path, units=False)
    output = tmp_path / "header.zarr"
    source.save(str(output))
    restored = load(output, units=False)
    assert restored.header["RunLabel"] == "survey"
    np.testing.assert_array_equal(
        restored.data["Header"]["Counts"].compute(), [4, 7, 9]
    )


def test_overwrite_false_preserves_existing_leaf(survey, tmp_path):
    source = load(survey, units=False)
    output = tmp_path / "existing.zarr"
    fields = {"": ["Flux"]}
    source.save(str(output), fields=fields)
    source.data["Flux"] = 2 * source.data["Flux"]
    with pytest.raises(ValueError):
        source.save(str(output), fields=fields, overwrite=False)
    np.testing.assert_array_equal(
        load(output, units=False).data["Flux"].compute(), [1.25, 2.5]
    )
