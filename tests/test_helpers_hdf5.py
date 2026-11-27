from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pytest

from scida.helpers_hdf5 import create_mergedhdf5file


def test_create_mergedhdf5file_handles_datasets_missing_from_some_files(tmp_path):
    first = tmp_path / "snapshot.0.hdf5"
    second = tmp_path / "snapshot.1.hdf5"
    merged = tmp_path / "snapshot.hdf5"

    with h5py.File(first, "w") as h5f:
        parttype0 = h5f.create_group("PartType0")
        parttype0.create_dataset(
            "Coordinates",
            data=np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float64),
        )
        parttype0.create_dataset("Masses", data=np.array([10, 20], dtype=np.int64))

    with h5py.File(second, "w") as h5f:
        parttype0 = h5f.create_group("PartType0")
        parttype0.create_dataset(
            "Coordinates",
            data=np.array([[7, 8, 9]], dtype=np.float64),
        )
        parttype1 = h5f.create_group("PartType1")
        parttype1.create_dataset(
            "ParticleIDs",
            data=np.array([101, 102, 103], dtype=np.uint64),
        )

    create_mergedhdf5file(
        merged,
        [first, second],
        max_workers=1,
        virtual=False,
    )

    with h5py.File(merged, "r") as h5f:
        np.testing.assert_array_equal(
            h5f["PartType0/Coordinates"][:],
            np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float64),
        )
        np.testing.assert_array_equal(
            h5f["PartType0/Masses"][:],
            np.array([10, 20], dtype=np.int64),
        )
        np.testing.assert_array_equal(
            h5f["PartType1/ParticleIDs"][:],
            np.array([101, 102, 103], dtype=np.uint64),
        )


@pytest.mark.parametrize("virtual", [True, False])
def test_create_mergedhdf5file_rejects_incompatible_dtypes(tmp_path, virtual):
    first = tmp_path / "snapshot.0.hdf5"
    second = tmp_path / "snapshot.1.hdf5"
    merged = tmp_path / "snapshot.hdf5"
    for path, dtype, value in ((first, "int64", 2**32 + 1), (second, "int32", 5)):
        with h5py.File(path, "w") as shard:
            shard["PartType0/Masses"] = np.array([value], dtype=dtype)

    with pytest.raises(
        ValueError, match=r"Masses.*int64.*snapshot\.0.*int32.*snapshot\.1"
    ):
        create_mergedhdf5file(merged, [first, second], max_workers=1, virtual=virtual)
    assert not merged.exists()


@pytest.mark.parametrize("copy_masses", [True, False])
def test_virtual_merge_opens_sources_only_when_copying(
    tmp_path, monkeypatch, copy_masses
):
    files = [tmp_path / f"snapshot.{index}.hdf5" for index in range(2)]
    for index, path in enumerate(files):
        with h5py.File(path, "w") as shard:
            shard["PartType0/Masses"] = [index + 1]
            shard["PartType1/ParticleIDs"] = [index + 10]

    opens = Counter()
    open_hdf5 = h5py.File

    def count_opens(path, *args, **kwargs):
        if Path(path) in files:
            opens[Path(path)] += 1
        return open_hdf5(path, *args, **kwargs)

    # Keep the metadata opens in this process so they can be counted.
    monkeypatch.setattr("scida.helpers_hdf5.ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr("scida.helpers_hdf5.h5py.File", count_opens)
    merged = tmp_path / "snapshot.hdf5"
    create_mergedhdf5file(
        merged,
        files,
        max_workers=1,
        nonvirtual_datasets=["PartType0/Masses"] if copy_masses else None,
    )

    assert opens == {path: 2 if copy_masses else 1 for path in files}
    with open_hdf5(merged, "r") as result:
        assert bool(result["PartType0/Masses"].is_virtual) is not copy_masses
        assert result["PartType1/ParticleIDs"].is_virtual
        np.testing.assert_array_equal(result["PartType0/Masses"][:], [1, 2])
        np.testing.assert_array_equal(result["PartType1/ParticleIDs"][:], [10, 11])


@pytest.mark.parametrize(
    ("virtual", "copied_fields"),
    [(False, []), (True, []), (True, ["/ab/F"])],
    ids=["copy", "virtual", "mixed"],
)
@pytest.mark.parametrize("groupwise_shape", [False, True], ids=["default", "groupwise"])
def test_merge_keeps_prefix_siblings_separate(
    tmp_path, virtual, copied_fields, groupwise_shape
):
    files = [tmp_path / "shard0.h5", tmp_path / "shard1.h5"]
    for i, (a, ab) in enumerate([([1, 2], [10]), ([3], [20, 30])]):
        with h5py.File(files[i], "w") as shard:
            shard["/a/F"] = a
            shard["/ab/F"] = ab
            shard["/a/G"] = a
            shard["/ab/G"] = ab
            shard["/F"] = [100 + i]
            shard["/a/nested/F"] = [200 + i]
            shard.create_group("/ab/metadata").attrs["name"] = "run"

    merged = tmp_path / "merged.h5"
    create_mergedhdf5file(
        merged,
        files,
        max_workers=1,
        virtual=virtual,
        groupwise_shape=groupwise_shape,
        nonvirtual_datasets=copied_fields,
    )

    with h5py.File(merged, "r") as output:
        metadata = output["/ab/metadata"]
        assert len(metadata) == 0
        assert metadata.attrs["name"] == "run"
        chunks = output["/_chunks"].attrs
        np.testing.assert_array_equal(chunks["/a/G"], [[0, 2], [1, 1]])
        np.testing.assert_array_equal(chunks["/ab/G"], [[0, 1], [1, 2]])
        for path, expected in {
            "/a/F": [1, 2, 3],
            "/ab/F": [10, 20, 30],
            "/a/G": [1, 2, 3],
            "/ab/G": [10, 20, 30],
            "/F": [100, 101],
            "/a/nested/F": [200, 201],
        }.items():
            dataset = output[path]
            assert dataset.is_virtual == (virtual and path not in copied_fields)
            np.testing.assert_array_equal(dataset[:], expected)


def test_merge_groupwise_shape_still_checks_fields_with_same_parent(tmp_path):
    source = tmp_path / "shard.h5"
    with h5py.File(source, "w") as shard:
        shard["/a/F"] = [1, 2]
        shard["/a/G"] = [3]

    with pytest.raises(ValueError, match="groupwise_shape"):
        create_mergedhdf5file(
            tmp_path / "merged.h5", [source], max_workers=1, groupwise_shape=True
        )
