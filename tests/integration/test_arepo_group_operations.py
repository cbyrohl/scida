import dask.array as da
import h5py
import numpy as np
import pytest

from scida import load
from scida.customs.arepo.dataset import ChainOps, map_group_operation
from tests.integration.test_catalog_ids import _create_arepo_snapshot_and_catalog


@pytest.mark.integration
def test_grouped_sum_preserves_integer_precision_across_chunk_layouts():
    lengths = np.array([1, 0, 1, 1, 1, 1, 1, 1, 1, 1])
    offsets = np.concatenate(([0], lengths.cumsum()))
    values = np.array([2**53 + 1, *range(2, 10)], dtype=np.uint64)
    fields = {"values": da.from_array(values, chunks=2)}
    expected = np.insert(values, 1, 0)

    layouts = []
    for minimum in (5, 8):
        result = map_group_operation(
            ChainOps(np.sum),
            offsets,
            lengths,
            fields,
            fieldnames=["values"],
            nchunks_min=minimum,
        )
        layouts.append(result.chunks)
        assert result.dtype == np.uint64
        actual = result.compute()
        assert actual.dtype == np.uint64
        np.testing.assert_array_equal(actual, expected)
    assert layouts[0] != layouts[1]


@pytest.mark.integration
def test_grouped_sum_reports_float32_result_dtype(tmp_path):
    snapshot_path, catalog_path = _create_arepo_snapshot_and_catalog(tmp_path)
    snap = load(snapshot_path, catalog=catalog_path, units=False)
    result = snap.grouped(np.ones(100, dtype=np.float32)).sum().evaluate(compute=False)

    assert result.dtype == np.float32
    actual = result.compute()
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, [40, 30, 20])


@pytest.mark.integration
@pytest.mark.parametrize(
    ("fill_value", "expected_fill"), [(-1, np.iinfo(np.uint64).max), (99, 99)]
)
def test_grouped_function_fills_empty_unsigned_groups(
    tmp_path, fill_value, expected_fill
):
    snapshot_path, catalog_path = _create_arepo_snapshot_and_catalog(tmp_path)
    with h5py.File(catalog_path, "r+") as catalog:
        catalog["Group/GroupLenType"][1, 0] = 0
        catalog["Group/GroupLen"][1] = 0
        catalog["Subhalo/SubhaloLenType"][2, 0] = 0
        catalog["Subhalo/SubhaloLen"][2] = 0
    snap = load(snapshot_path, catalog=catalog_path, units=False)
    particle_ids = np.arange(100, dtype=np.uint64)

    def first_id(values, fill_value=fill_value):
        return values[0]

    result = snap.grouped(particle_ids).apply(first_id).evaluate(compute=False)

    assert result.dtype == np.uint64
    actual = result.compute()
    assert actual.dtype == np.uint64
    np.testing.assert_array_equal(actual, np.array([0, expected_fill, 40], dtype="u8"))


@pytest.mark.integration
@pytest.mark.parametrize(
    ("sample", "later", "fits"),
    [
        (np.int32(0), np.int64(1), True),
        (np.int32(0), np.int64(2**31), False),
        (np.int64(0), np.uint64(2**63 - 1), True),
        (np.int64(0), np.uint64(2**63), False),
        (np.uint64(0), np.int64(-1), False),
    ],
)
def test_grouped_function_checks_integer_values_against_inferred_dtype(
    sample, later, fits
):
    values = da.arange(2, chunks=1)

    def custom(value):
        return sample if value[0] == 0 else later

    result = map_group_operation(
        custom, np.arange(2), np.ones(2, dtype=np.int64), {"value": values}
    )
    assert result.dtype == sample.dtype
    if fits:
        np.testing.assert_array_equal(result.compute(), [int(sample), int(later)])
    else:
        with pytest.raises(TypeError, match="Declare a dtype keyword"):
            result.compute()


@pytest.mark.integration
@pytest.mark.parametrize("sample_is_integer", [True, False])
def test_grouped_function_rejects_lossy_inferred_dtype(sample_is_integer):
    values = da.arange(2, chunks=1)

    def custom(value):
        if sample_is_integer:
            return 0 if value[0] == 0 else 1.5
        return 0.5 if value[0] == 0 else np.uint64(2**53 + 1)

    def explicit_dtype(value, dtype=np.float64):
        return custom(value)

    def group(function):
        return map_group_operation(
            function, np.arange(2), np.ones(2, dtype=np.int64), {"value": values}
        )

    with pytest.raises(TypeError, match="Declare a dtype keyword"):
        group(custom).compute()
    expected = [0, 1.5] if sample_is_integer else [0.5, float(2**53 + 1)]
    np.testing.assert_array_equal(group(explicit_dtype).compute(), expected)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("values", "fill_value"),
    [
        (np.array([2**53 + 1, 2**53 + 3, 2**53 + 5], dtype=np.int64), -1),
        (np.array([2**63 + 1, 2**63 + 3, 2**63 + 5], dtype=np.uint64), 2**64 - 1),
        (np.arange(9, dtype=np.float32).reshape(3, 3), -1),
    ],
    ids=("signed", "unsigned", "vector"),
)
def test_halo_quantity_mapping_preserves_dtype_and_shape(tmp_path, values, fill_value):
    snapshot_path, catalog_path = _create_arepo_snapshot_and_catalog(tmp_path)
    snap = load(snapshot_path, catalog=catalog_path, units=False)
    snap.data["PartType0"]["uid"] = snap.data["PartType0"]["uid"].rechunk(17)
    snap.data["Group"]["Value"] = da.from_array(values, chunks=1)

    snap.add_groupquantity_to_particles("Value")

    result = snap.data["PartType0"]["Value"]
    expected = np.full((100, *values.shape[1:]), fill_value, dtype=values.dtype)
    expected[:90] = np.repeat(values, [40, 30, 20], axis=0)
    assert result.shape == expected.shape
    assert result.dtype == values.dtype
    actual = result.compute()
    assert actual.dtype == values.dtype
    np.testing.assert_array_equal(actual, expected)
