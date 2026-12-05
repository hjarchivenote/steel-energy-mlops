import hashlib
import io
from urllib.request import Request
from urllib.error import HTTPError, URLError

import pytest

from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops import release_download as download


class Response(io.BytesIO):
    def __init__(self, raw, length=None, url="https://example.test/demo.zip"):
        super().__init__(raw)
        self.headers = {} if length is None else {"Content-Length": length}
        self.url = url

    def geturl(self):
        return self.url


class Opener:
    def __init__(self, response):
        self.response = response

    def open(self, request, timeout):
        assert request.full_url == "https://example.test/demo.zip"
        assert timeout == 30
        return self.response


def configure(monkeypatch, response):
    monkeypatch.setattr(download, "build_opener", lambda *args: Opener(response))


@pytest.mark.parametrize("length", [None, "7"])
def test_https_download_requires_matching_external_digest(tmp_path, monkeypatch, length):
    raw = b"fixture"
    configure(monkeypatch, Response(raw, length))
    target = tmp_path / "new/demo.zip"
    assert download.fetch_package("https://example.test/demo.zip", target,
                                  hashlib.sha256(raw).hexdigest()) == target
    assert target.read_bytes() == raw
    assert not list(target.parent.glob(".steel-download-*"))
    with pytest.raises(DataValidationError, match="already exists"):
        download.fetch_package("https://example.test/demo.zip", target, "a" * 64)


@pytest.mark.parametrize("url", ["http://example.test/x", "https:///missing", "file:///tmp/x",
                                 "https://user:secret@example.test/x", "https://example.test/x#fragment"])
def test_unsafe_urls_are_rejected_before_network_access(url):
    with pytest.raises(DataValidationError):
        download.require_https(url)


@pytest.mark.parametrize("length,url,limit", [("1000", "https://example.test/demo.zip", 10),
                                              ("oops", "https://example.test/demo.zip",
                                               10), (None, "https://example.test/demo.zip", 2),
                                              (None, "http://example.test/x", 100)])
def test_invalid_or_oversized_download_leaves_no_file(tmp_path, monkeypatch, length, url, limit):
    configure(monkeypatch, Response(b"fixture", length, url))
    monkeypatch.setattr(download, "MAX_DOWNLOAD_BYTES", limit)
    target = tmp_path / "demo.zip"
    with pytest.raises(DataValidationError):
        download.fetch_package("https://example.test/demo.zip", target, "a" * 64)
    assert not target.exists()
    assert not list(tmp_path.glob(".steel-download-*"))


def test_digest_mismatch_and_insecure_redirect_are_rejected(tmp_path, monkeypatch):
    configure(monkeypatch, Response(b"fixture"))
    with pytest.raises(DataValidationError, match="digest"):
        download.fetch_package("https://example.test/demo.zip", tmp_path / "demo.zip", "a" * 64)
    handler = download._HTTPSRedirect()
    request = Request("https://example.test/demo.zip")
    with pytest.raises(DataValidationError):
        handler.redirect_request(request, None, 302, "Found", {}, "http://example.test/x")
    redirected = handler.redirect_request(request, None, 302, "Found", {}, "https://other.test/x")
    assert redirected.full_url == "https://other.test/x"


@pytest.mark.parametrize("error", [URLError("temporary"), TimeoutError("slow"), ConnectionError("cut"),
                                   HTTPError("https://example.test/x", 503, "busy", {}, None)])
def test_transient_failures_are_retried_with_a_bound(tmp_path, monkeypatch, error):
    calls = []
    sleeps = []

    def fail(*args):
        calls.append(args)
        raise error

    monkeypatch.setattr(download, "_fetch_once", fail)
    monkeypatch.setattr(download.time, "sleep", sleeps.append)
    with pytest.raises(type(error)):
        download.fetch_package("https://example.test/demo.zip", tmp_path / "x.zip", "a" * 64)
    assert len(calls) == 3
    assert sleeps == [0.25, 0.5]


def test_retry_recovers_and_nontransient_errors_are_not_retried(tmp_path, monkeypatch):
    calls = []

    def recover(*args):
        calls.append(args)
        if len(calls) == 1:
            raise URLError("temporary")
        return args[1]

    monkeypatch.setattr(download, "_fetch_once", recover)
    monkeypatch.setattr(download.time, "sleep", lambda seconds: None)
    assert download.fetch_package("https://example.test/x", tmp_path / "x", "a" * 64) == tmp_path / "x"
    assert len(calls) == 2
    for error in (DataValidationError("digest mismatch"), HTTPError("https://example.test/x", 404, "no", {}, None)):
        calls.clear()

        def fail(*args):
            calls.append(args)
            raise error

        monkeypatch.setattr(download, "_fetch_once", fail)
        with pytest.raises(type(error)):
            download.fetch_package("https://example.test/x", tmp_path / "x", "a" * 64)
        assert len(calls) == 1


def test_incomplete_stream_is_cleaned_before_retry(tmp_path, monkeypatch):
    raw = b"fixture"
    responses = [Response(raw[:2], str(len(raw))), Response(raw, str(len(raw)))]
    monkeypatch.setattr(download, "build_opener", lambda *args: Opener(responses.pop(0)))
    monkeypatch.setattr(download.time, "sleep", lambda seconds: None)
    target = tmp_path / "demo.zip"
    download.fetch_package("https://example.test/demo.zip", target, hashlib.sha256(raw).hexdigest())
    assert target.read_bytes() == raw
    assert not list(tmp_path.glob(".steel-download-*"))
