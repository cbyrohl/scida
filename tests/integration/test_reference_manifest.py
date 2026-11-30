import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import dask
import dask.array as da
import h5py
import numpy as np
import pytest

from scida import load
from scida.customs.gadgetstyle.dataset import GadgetStyleSnapshot
from scida.discovertypes import CandidateStatus
from scida.io import _base, load_metadata_all
from scida.io._base import determine_loader


def make_source(path, values):
    with h5py.File(path, "w") as handle:
        field = handle.create_dataset("Masses", data=np.array(values, dtype="<i4"))
        return field.id.get_offset()


def write_manifest(path, target, offset, version=1):
    group = json.dumps({"zarr_format": 2})
    refs = {
        ".zgroup": group,
        "__dask_tokenize__/.zgroup": group,
        "__dask_tokenize__/.zattrs": json.dumps(
            {"stars/catalog/Masses": "shared-name"}
        ),
        "stars/.zgroup": group,
        "stars/catalog/.zgroup": group,
        "stars/catalog/.zattrs": json.dumps({"survey": "example"}),
        "stars/catalog/Masses/.zarray": json.dumps(
            dict(
                zarr_format=2,
                shape=[4],
                chunks=[4],
                dtype="<i4",
                fill_value=0,
                order="C",
                filters=None,
                compressor=None,
            )
        ),
        "stars/catalog/Masses/0": [target, offset, 16],
    }
    manifest = refs
    if version:
        refs["stars/catalog/Masses/0"][0] = "{{source}}"
        manifest = {"version": 1, "templates": {"source": target}, "refs": refs}
    path.write_text(json.dumps(manifest))


def test_reference_manifest_load(tmp_path):
    arrays = []
    for index, filename in enumerate(["old.json", "current.json"]):
        values = np.arange(4) + 10 * index
        source = tmp_path / f"source{index}.h5"
        offset = make_source(source, values)
        manifest = tmp_path / filename
        write_manifest(manifest, str(source), offset, version=index)
        tree = load_metadata_all(manifest)
        assert tree["attrs"]["/stars/catalog"] == {"survey": "example"}
        dataset = load(manifest, units=False)
        masses = dataset.data["stars"]["catalog"]["Masses"]
        assert isinstance(masses, da.Array)
        assert masses.dtype == np.dtype("<i4")
        arrays.append(masses[1:3])
    first, second = dask.compute(*arrays)
    np.testing.assert_array_equal(first, [1, 2])
    np.testing.assert_array_equal(second, [11, 12])


def test_load_reuses_manifest_and_refreshes_after_rewrite(tmp_path, monkeypatch):
    manifest = tmp_path / "catalog.json"
    original = _base._read_reference_manifest
    reads = []

    def record_read(path):
        reads.append(path)
        return original(path)

    monkeypatch.setattr(_base, "_read_reference_manifest", record_read)
    arrays = []
    for index in (1, 2):
        source = tmp_path / f"data{index}.h5"
        offset = make_source(source, [index] * 4)
        write_manifest(manifest, str(source), offset)
        dataset = load(manifest, units=False)
        arrays.append(dataset.data["stars"]["catalog"]["Masses"])

    assert reads == [str(manifest), str(manifest)]
    for index, values in enumerate(dask.compute(*arrays), start=1):
        np.testing.assert_array_equal(values, [index] * 4)


def test_reference_manifest_http_range(tmp_path):
    pytest.importorskip("aiohttp", reason="HTTP reference targets use fsspec[http]")
    source = tmp_path / "source.h5"
    offset = make_source(source, [4, 3, 2, 1])
    ranges = []

    class RangeHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            requested = self.headers.get("Range")
            ranges.append(requested)
            if requested != f"bytes={offset}-{offset + 15}":
                self.send_error(416)
                return
            self.send_response(206)
            self.send_header("Content-Length", "16")
            self.send_header(
                "Content-Range", f"bytes {offset}-{offset + 15}/{source.stat().st_size}"
            )
            self.end_headers()
            with source.open("rb") as stream:
                stream.seek(offset)
                self.wfile.write(stream.read(16))

    with ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            manifest = tmp_path / "remote.json"
            target = f"http://127.0.0.1:{server.server_port}/source.h5"
            write_manifest(manifest, target, offset)
            dataset = load(manifest, units=False)
            masses = dataset.data["stars"]["catalog"]["Masses"]
            assert ranges == []
            np.testing.assert_array_equal(masses[1:3].compute(), [3, 2])
            assert ranges == [f"bytes={offset}-{offset + 15}"]
        finally:
            server.shutdown()
            thread.join()


def test_json_reference_snapshot_detection(tmp_path):
    path = tmp_path / "snapshot.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "refs": {
                    ".zgroup": {"zarr_format": 2},
                    "Header/.zgroup": {"zarr_format": 2},
                    "Header/.zattrs": {"NumPart_Total": [0], "NumPart_ThisFile": [0]},
                },
            }
        )
    )
    assert GadgetStyleSnapshot.validate_path(path) == CandidateStatus.MAYBE


@pytest.mark.parametrize("entry", [{"gen": [{}]}, {"templates": {"path": "{{x}}"}}])
def test_generated_references_are_rejected(tmp_path, entry):
    path = tmp_path / "dynamic.json"
    manifest = {"version": 1, "refs": {".zgroup": {"zarr_format": 2}}, **entry}
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Only static"):
        determine_loader(path)


def test_computed_target_is_rejected(tmp_path):
    path = tmp_path / "computed.json"
    manifest = {
        "version": 1,
        "templates": {"source": "data.h5"},
        "refs": {
            ".zgroup": {"zarr_format": 2},
            "values/0": ["{{source.upper()}}", 0, 16],
        },
    }
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Only static"):
        determine_loader(path)


@pytest.mark.parametrize("body", ["{}", "not json", '{"version": 1, "refs": {}}'])
def test_other_json_is_not_a_reference_group(tmp_path, body):
    path = tmp_path / "other.json"
    path.write_text(body)
    with pytest.raises(ValueError, match="not a Zarr group reference manifest"):
        determine_loader(path)


def test_zarr_file_is_not_a_reference_manifest(tmp_path):
    path = tmp_path / "manifest.zarr"
    write_manifest(path, str(tmp_path / "source.h5"), 0)
    with pytest.raises(ValueError, match="Unknown filetype"):
        determine_loader(path)


def test_http_target_without_http_support(tmp_path, monkeypatch):
    original = _base.importlib.util.find_spec
    monkeypatch.setattr(
        _base.importlib.util,
        "find_spec",
        lambda name, *args: None if name == "aiohttp" else original(name, *args),
    )
    path = tmp_path / "remote.json"
    write_manifest(path, "https://example.org/source.h5", 0)
    with pytest.raises(ImportError, match=r"scida\[remote\]"):
        determine_loader(path)
