"""Exercise retry behavior using in-memory HTTP responses and a temporary file."""

from io import BytesIO
from unittest.mock import call

import pytest
import requests

from scida.convenience import _download

pytestmark = pytest.mark.integration

URL = "https://example.invalid/snapshot"


def response(status, data=b""):
    result = requests.Response()
    result.status_code = status
    result.raw = BytesIO(data)
    result.headers["content-length"] = str(len(data))
    return result


@pytest.fixture
def http(mocker):
    return mocker.patch("scida.convenience.requests.get")


@pytest.fixture
def sleep(mocker):
    return mocker.patch("scida.convenience.time.sleep")


@pytest.mark.parametrize(
    "first",
    [response(502), requests.ConnectionError(), requests.Timeout()],
    ids=["server-error", "connection-error", "timeout"],
)
def test_transient_failure_retries_then_saves_file(tmp_path, http, sleep, first):
    target = tmp_path / "snapshot"
    http.side_effect = [first, response(200, b"complete")]
    _download(URL, target, progressbar=False)
    assert target.read_bytes() == b"complete"
    assert http.call_count == 2
    sleep.assert_called_once_with(2)


@pytest.mark.parametrize("status, delays", [(404, []), (502, [2, 4])])
def test_terminal_error_propagates(tmp_path, http, sleep, status, delays):
    target = tmp_path / "snapshot"
    http.return_value = response(status)
    with pytest.raises(requests.HTTPError) as error:
        _download(URL, target, progressbar=False)
    assert error.value.response.status_code == status
    assert http.call_count == 1 + len(delays)
    assert sleep.call_args_list == [call(delay) for delay in delays]
    assert not target.exists()


def test_partial_download_is_removed_before_retry(tmp_path, http, sleep, monkeypatch):
    target = tmp_path / "snapshot"
    interrupted = response(200)

    def partial_body(chunk_size):
        yield b"partial"
        raise requests.ConnectionError()

    monkeypatch.setattr(interrupted, "iter_content", partial_body)
    http.side_effect = [interrupted, response(200, b"complete")]
    files_during_backoff = []
    sleep.side_effect = lambda delay: files_during_backoff.append(target.exists())

    _download(URL, target, progressbar=False)
    assert files_during_backoff == [False]
    assert target.read_bytes() == b"complete"


def test_existing_file_is_preserved(tmp_path, http):
    target = tmp_path / "snapshot"
    target.write_bytes(b"existing")
    with pytest.raises(ValueError, match="already exists"):
        _download(URL, target, progressbar=False)
    http.assert_not_called()
    assert target.read_bytes() == b"existing"
