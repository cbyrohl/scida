import pathlib
import tarfile
from unittest.mock import MagicMock, patch

import pytest
import requests

from scida.config import get_config
from scida.convenience import find_path

pytestmark = pytest.mark.integration


def _make_mock_response(status_code=200, content=b"data"):
    """Create a mock response that works as a context manager."""
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.headers = {"content-length": str(len(content))}
    resp.iter_content.return_value = [content]
    resp.__enter__ = lambda s: s
    resp.__exit__ = MagicMock(return_value=False)

    if status_code >= 400:
        http_error = requests.exceptions.HTTPError(response=resp)
        resp.raise_for_status.side_effect = http_error
    else:
        resp.raise_for_status.return_value = None

    return resp


@pytest.fixture
def download_requests(monkeypatch, tmp_path):
    monkeypatch.setitem(get_config(), "download_path", str(tmp_path / "downloads"))
    with patch("scida.convenience.requests.get") as get, patch(
        "scida.convenience.time.sleep"
    ):
        yield get


def _interrupted_response():
    def interrupted_stream(chunk_size):
        yield b"partial"
        raise requests.exceptions.ConnectionError("stream interrupted")

    response = _make_mock_response(content=b"complete response")
    response.iter_content.side_effect = interrupted_stream
    return response


def _catalog_response(tmp_path, filename, payload):
    if filename.endswith(".tgz"):
        source = tmp_path / "catalog"
        source.mkdir(exist_ok=True)
        (source / "catalog.hdf5").write_bytes(payload)
        archive_path = tmp_path / filename
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(source, arcname="catalog")
        payload = archive_path.read_bytes()
    return _make_mock_response(content=payload)


def test_remote_download_without_content_length(download_requests, capsys):
    url = "https://example.invalid/catalog.hdf5"
    response = _make_mock_response()
    response.headers.clear()
    response.iter_content.return_value = [b"abc", b"def"]
    download_requests.return_value = response

    cache = find_path(url)
    assert (pathlib.Path(cache) / "catalog.hdf5").read_bytes() == b"abcdef"
    progress = capsys.readouterr().out
    assert progress.strip()
    assert "%" not in progress
    assert find_path(url) == cache
    download_requests.assert_called_once_with(url, stream=True)


def test_remote_download_recovers_after_interruption(download_requests):
    url = "https://example.invalid/catalog.hdf5"
    download_requests.return_value = _interrupted_response()
    with pytest.raises(requests.exceptions.ConnectionError):
        find_path(url)

    download_requests.reset_mock()
    download_requests.return_value = _make_mock_response(content=b"complete")
    cache = find_path(url)
    assert (pathlib.Path(cache) / "catalog.hdf5").read_bytes() == b"complete"
    assert find_path(url) == cache
    download_requests.assert_called_once_with(url, stream=True)


@pytest.mark.parametrize("filename", ["catalog.hdf5", "catalog.tgz"])
def test_remote_download_refresh_preserves_cache_on_failure(
    download_requests, tmp_path, filename
):
    url = f"https://example.invalid/{filename}"
    download_requests.return_value = _catalog_response(tmp_path, filename, b"original")
    cache = find_path(url)
    cached_file = pathlib.Path(cache) / "catalog.hdf5"
    assert cached_file.read_bytes() == b"original"

    download_requests.return_value = _interrupted_response()
    with pytest.raises(requests.exceptions.ConnectionError):
        find_path(url, overwrite=True)
    assert cached_file.read_bytes() == b"original"
    download_requests.reset_mock()
    assert find_path(url) == cache
    download_requests.assert_not_called()

    replacement = _catalog_response(tmp_path, filename, b"replacement")
    body = replacement.iter_content.return_value[0]

    def refreshing_stream(chunk_size):
        yield body[: len(body) // 2]
        assert cached_file.read_bytes() == b"original"
        yield body[len(body) // 2 :]

    replacement.iter_content.side_effect = refreshing_stream
    download_requests.return_value = replacement
    assert find_path(url, overwrite=True) == cache
    assert cached_file.read_bytes() == b"replacement"
    assert find_path(url) == cache
    download_requests.assert_called_once_with(url, stream=True)


def test_remote_archive_recovers_incomplete_legacy_cache(download_requests, tmp_path):
    url = "https://example.invalid/catalog.tgz"
    valid = _catalog_response(tmp_path, "catalog.tgz", b"complete")
    download_requests.return_value = valid
    dataset = pathlib.Path(find_path(url))
    # An interrupted legacy extraction left both the archive and a partial dataset.
    (dataset.parent / "archive.tar.gz").write_bytes(b"partial archive")
    (dataset / "catalog.hdf5").write_bytes(b"partial field")
    download_requests.reset_mock()
    download_requests.side_effect = [_make_mock_response(content=b"invalid tar"), valid]

    with pytest.raises(tarfile.ReadError):
        find_path(url)
    assert pathlib.Path(find_path(url)) == dataset
    assert (dataset / "catalog.hdf5").read_bytes() == b"complete"
    assert pathlib.Path(find_path(url)) == dataset
    assert download_requests.call_count == 2
