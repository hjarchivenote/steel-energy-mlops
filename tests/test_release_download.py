import hashlib
import io
from urllib.request import Request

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
                                              ("10", "https://example.test/demo.zip", 100),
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
