"""Download a pinned demo archive over verified HTTPS with bounded resources."""

import os
from pathlib import Path
import time
from typing import Any
from urllib.error import HTTPError, URLError
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, Request

from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops.release_integrity import require_sha256, verify_sha256

MAX_DOWNLOAD_BYTES = 128 * 1024 * 1024


def require_https(url: str) -> str:
    parts = urlsplit(url)
    if (parts.scheme != "https" or not parts.hostname or parts.username is not None
            or parts.password is not None or parts.fragment):
        raise DataValidationError("Use an HTTPS archive URL without embedded credentials or fragments.")
    return url


class _HTTPSRedirect(HTTPRedirectHandler):
    def redirect_request(self, req: Request, fp: Any, code: int, msg: str,
                         headers: Any, newurl: str) -> Request | None:
        require_https(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetch_once(url: str, destination: Path, sha256: str) -> Path:
    require_https(url)
    require_sha256(sha256)
    if destination.exists() or destination.is_symlink():
        raise DataValidationError("Download destination already exists.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(prefix=".steel-download-", dir=destination.parent, delete=False) as output:
            temporary = Path(output.name)
            request = Request(url, headers={"User-Agent": "steel-energy-demo/0.1"})
            with build_opener(_HTTPSRedirect()).open(request, timeout=30) as response:
                require_https(response.geturl())
                size = response.headers.get("Content-Length")
                if size is not None and (not size.isdecimal() or int(size) > MAX_DOWNLOAD_BYTES):
                    raise DataValidationError("The archive download exceeds the size limit.")
                received = 0
                while chunk := response.read(1024 * 1024):
                    received += len(chunk)
                    if received > MAX_DOWNLOAD_BYTES:
                        raise DataValidationError("The archive download exceeds the size limit.")
                    output.write(chunk)
                if size is not None and received != int(size):
                    raise ConnectionError("The archive download is incomplete.")
        verify_sha256(temporary, sha256)
        # Exclusive creation avoids replacing an existing download.
        os.link(temporary, destination)
        return destination
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def fetch_package(url: str, destination: Path, sha256: str) -> Path:
    """Retry at most three times for transport failures, never for a bad digest."""
    attempt = 0
    while True:
        try:
            return _fetch_once(url, destination, sha256)
        except (URLError, TimeoutError, ConnectionError) as error:
            if isinstance(error, HTTPError) and error.code not in (429, 502, 503, 504):
                raise
            if attempt == 2:
                raise
            time.sleep(0.25 * (2 ** attempt))
            attempt += 1
