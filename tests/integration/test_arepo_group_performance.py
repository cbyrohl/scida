import dask
import dask.array as da
import numpy as np
import pint
import pytest
from dask import delayed

from scida.customs.arepo.dataset import ChainOps, map_group_operation


@pytest.mark.integration
@pytest.mark.parametrize("builtin", [True, False])
def test_sparse_group_operation_skips_unselected_particle_chunks(builtin):
    reads = []

    @delayed
    def read_chunk(start):
        reads.append(start)
        return np.arange(start, start + 10, dtype=np.int64)

    field = da.concatenate(
        [
            da.from_delayed(read_chunk(start), shape=(10,), dtype=np.int64)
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
    if builtin:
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
def test_segmented_sum_handles_gaps_and_empty_groups(indices, expected):
    result = map_group_operation(
        ChainOps(np.sum),
        np.array([1, 3, 5, 6, 10]),
        np.array([2, 0, 1, 2, 0]),
        {"values": da.arange(12, chunks=3, dtype=np.float32)},
        idxlist=indices,
        fieldnames=["values"],
    )

    actual = result.compute()
    assert actual.dtype == np.float32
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
