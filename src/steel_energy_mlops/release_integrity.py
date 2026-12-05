"""Check externally trusted archive digests before loading bundled assets."""

import hashlib
from pathlib import Path
import re

from steel_energy_mlops.data import DataValidationError


def require_sha256(value: str) -> str:
    if re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise DataValidationError("Provide the published 64-character lowercase SHA256 digest.")
    return value


def verify_sha256(path: Path, expected: str) -> str:
    require_sha256(expected)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected:
        raise DataValidationError("Archive SHA256 differs from the trusted published digest.")
    return actual


def checksum_sidecar(path: Path, archive_name: str) -> str:
    """Accept only the exact companion filename; never follow paths from a sidecar."""
    if path.stat().st_size > 4096:
        raise DataValidationError("The checksum sidecar is too large.")
    match = re.fullmatch(r"([0-9a-f]{64})  ([^\r\n]+)\n?", path.read_text(encoding="utf-8"))
    if (match is None or match[2] != archive_name or Path(archive_name).name != archive_name
            or "\\" in archive_name):
        raise DataValidationError("Checksum sidecar must name exactly the selected archive.")
    return match[1]
