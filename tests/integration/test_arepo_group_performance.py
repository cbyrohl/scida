import dask
import dask.array as da
import numpy as np
import pint
import pytest
from dask import delayed

from scida import load
from scida.customs.arepo.dataset import ChainOps, map_group_operation
from tests.integration.test_catalog_ids import _create_arepo_snapshot_and_catalog


@pytest.mark.integration
@pytest.mark.parametrize("builtin", [True, False])
@pytest.mark.parametrize("dtype", [np.int64, np.float64])
def test_sparse_group_operation_skips_unselected_particle_chunks(builtin, dtype):
    reads = []

    @delayed
    def read_chunk(start):
        reads.append(start)
        return np.arange(start, start + 10, dtype=dtype)

    field = da.concatenate(
        [
            da.from_delayed(read_chunk(start), shape=(10,), dtype=dtype)
            for start in range(0, 1000, 10)
        ]
    )
    offsets = np.arange(0, 1000, 2)
    lengths = np.full(len(offsets), 2)
    registry = pint.UnitRegistry()
    field = field * registry.kg

    def custom_sum(values):
        return np.sum(values)

    with dask.config.set(scheduler="synchronous"):
        result = map_group_operation(
            ChainOps(np.sum) if builtin else custom_sum,
            offsets,
            lengths,
            {"values": field},
            idxlist=[5, 450],
            fieldnames=["values"],
            chunksize_bytes=24,
        )
        assert result.chunks == ((1, 1),)
        actual = result.compute()

    assert set(reads) == {10, 900}
    if builtin and dtype == np.int64:
        assert len(reads) == 2
    assert actual.units == registry.kg
    np.testing.assert_array_equal(actual.magnitude, [21, 1801])


@pytest.mark.integration
def test_sparse_group_operation_honors_memory_budget():
    with pytest.raises(ValueError, match="Some halo requires more memory"):
        map_group_operation(
            ChainOps(np.sum),
            np.arange(0, 100, 2),
            np.full(50, 2),
            {"values": da.arange(100, chunks=10, dtype=np.int64)},
            idxlist=[5, 25],
            fieldnames=["values"],
            chunksize_bytes=23,
        )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("indices", "expected"), [(None, [3, 0, 5, 13, 0]), ([], []), ([1, 4], [0, 0])]
)
@pytest.mark.parametrize("dtype", [np.float32, np.int64])
def test_grouped_sum_handles_gaps_and_empty_groups(indices, expected, dtype):
    result = map_group_operation(
        ChainOps(np.sum),
        np.array([1, 3, 5, 6, 10]),
        np.array([2, 0, 1, 2, 0]),
        {"values": da.arange(12, chunks=3, dtype=dtype)},
        idxlist=indices,
        fieldnames=["values"],
    )

    actual = result.compute()
    assert actual.dtype == dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("lengths", "expected"), [([0, 1, 0], [0, 1, 0]), ([0, 0, 0], [0, 0, 0])]
)
def test_grouped_sum_with_empty_only_blocks(lengths, expected):
    result = map_group_operation(
        ChainOps(np.sum),
        np.arange(3),
        np.array(lengths),
        {"values": da.arange(10, chunks=3, dtype=np.int64)},
        idxlist=[0, 1, 2],
        chunksize_bytes=16,
        fieldnames=["values"],
    )

    np.testing.assert_array_equal(result.compute(), expected)


@pytest.mark.integration
def test_all_empty_selection_keeps_output_metadata():
    """Inference must not run on an empty sample when every selected group is empty."""
    ureg = pint.UnitRegistry()
    values = np.arange(12, dtype=np.int64).reshape(4, 3)
    field = da.from_array(values, chunks=2) * ureg.kg

    def first(values, fill_value=-1):
        return values[0]

    result = map_group_operation(
        first,
        np.array([0, 2, 2]),
        np.array([2, 0, 0]),
        {"values": field},
        fieldnames=["values"],
        idxlist=np.array([1, 2]),
    )

    assert result.shape == (2, 3)
    assert result.dtype == np.int64
    assert result.units == ureg.kg
    np.testing.assert_array_equal(result.magnitude.compute(), np.full((2, 3), -1))


@pytest.mark.integration
def test_grouped_sum_accepts_object_arrays(tmp_path):
    snapshot_path, catalog_path = _create_arepo_snapshot_and_catalog(tmp_path)
    snapshot = load(snapshot_path, catalog=catalog_path, units=False)

    values = da.from_array(np.ones(100, dtype=object), chunks=20)
    result = snapshot.grouped(values).sum().evaluate()

    np.testing.assert_array_equal(result, [40, 30, 20])


@pytest.mark.integration
def test_grouped_sum_respects_masked_arrays(tmp_path):
    snapshot_path, catalog_path = _create_arepo_snapshot_and_catalog(tmp_path)
    snapshot = load(snapshot_path, catalog=catalog_path, units=False)
    values = np.arange(100)
    masked = da.from_array(np.ma.array(values, mask=values % 2 == 0), chunks=20)

    result = snapshot.grouped(masked).sum().evaluate()

    np.testing.assert_array_equal(result, [400, 825, 800])


@pytest.mark.integration
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("chunksize", [31, 257])
def test_grouped_sum_matches_numpy_for_cancelling_values(dtype, chunksize):
    first_halo = np.r_[1e16, np.ones(1000), -1e16].astype(dtype)
    if dtype == np.complex128:
        first_halo.imag = first_halo.real
    second_halo = np.array([4, 5], dtype=dtype)
    field = da.from_array(np.concatenate([first_halo, second_halo]), chunks=chunksize)

    result = map_group_operation(
        ChainOps(np.sum),
        np.array([0, len(first_halo)]),
        np.array([len(first_halo), len(second_halo)]),
        {"values": field},
        fieldnames=["values"],
    ).compute()

    assert result.dtype == dtype
    np.testing.assert_array_equal(result, [np.sum(first_halo), np.sum(second_halo)])


@pytest.mark.integration
@pytest.mark.parametrize("chunksize", [7, 50, 1000])
@pytest.mark.parametrize("builtin", [True, False])
def test_scattered_selection_matches_numpy(chunksize, builtin):
    rng = np.random.default_rng(42)
    lengths = rng.integers(0, 6, 200)
    offsets = np.concatenate(([0], lengths.cumsum()[:-1]))
    values = rng.integers(0, 100, lengths.sum())
    indices = np.sort(rng.choice(len(lengths), 60, replace=False))

    def custom_sum(values):
        return np.sum(values)

    result = map_group_operation(
        ChainOps(np.sum) if builtin else custom_sum,
        offsets,
        lengths,
        {"values": da.from_array(values, chunks=chunksize)},
        idxlist=indices,
        fieldnames=["values"],
        chunksize_bytes=200,
    ).compute()

    expected = [values[offsets[i] : offsets[i] + lengths[i]].sum() for i in indices]
    np.testing.assert_array_equal(result, expected)


@pytest.mark.integration
def test_scattered_selection_keeps_task_graph_small():
    lengths = np.full(2000, 5)
    offsets = np.arange(0, 10000, 5)
    field = da.arange(10000, chunks=5000)

    result = map_group_operation(
        ChainOps(np.sum),
        offsets,
        lengths,
        {"values": field},
        idxlist=np.arange(0, 2000, 2),
        fieldnames=["values"],
    )

    # Gaps never skip a whole input chunk, so the selection is read as one range.
    assert len(result.__dask_graph__()) < 50
    np.testing.assert_array_equal(
        result.compute(), [np.arange(o, o + 5).sum() for o in offsets[::2]]
    )
