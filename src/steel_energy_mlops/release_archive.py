"""Verify portable demo archives using only the Python standard library."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
from typing import Any
import zipfile

from steel_energy_mlops.data import DataValidationError

PREFIX = "steel-energy-mlops/"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe(name: str) -> bool:
    path = PurePosixPath(name)
    return (str(path) == name and not path.is_absolute() and ".." not in path.parts and "\\" not in name
            and not set(path.parts) & {".git", ".venv", "__pycache__", "mlruns", "mlartifacts"}
            and path.suffix not in (".db", ".sqlite", ".sqlite3", ".pem", ".key")
            and (not path.name.startswith(".env") or path.name == ".env.example"))


def _manifest(raw: bytes) -> dict[str, Any]:
    value = json.loads(raw)
    if (not isinstance(value, dict) or type(value.get("format_version")) is not int
            or value["format_version"] != 1 or not isinstance(value.get("files"), dict) or not value["files"]
            or re.fullmatch(r"[0-9a-f]{40}", str(value.get("source_commit"))) is None):
        raise DataValidationError("The demo archive manifest is incomplete or incompatible.")
    for name, record in value["files"].items():
        if (not isinstance(name, str) or not isinstance(record, dict)
                or re.fullmatch(r"[0-9a-f]{64}", str(record.get("sha256"))) is None
                or type(record.get("bytes")) is not int or record["bytes"] < 0):
            raise DataValidationError("The demo archive contains an invalid file record.")
    return value


def verify_package(path: Path) -> dict[str, Any]:
    """Return verified identity, or a controlled error for damaged/malformed archives."""
    try:
        return _verify_package(path)
    except (OSError, zipfile.BadZipFile, KeyError, ValueError, UnicodeError, RuntimeError) as error:
        raise DataValidationError("The demo archive cannot be verified: " + str(error)) from error


def _verify_package(path: Path) -> dict[str, Any]:
    """Verify complete membership and hashes before extracting or starting a demo."""
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if (len(set(names)) != len(names) or any(not name.startswith(PREFIX) for name in names)
                or any(stat.S_ISLNK(info.external_attr >> 16) for info in archive.infolist())):
            raise DataValidationError("The demo archive has duplicate entries or an unexpected root.")
        manifest = _manifest(archive.read(PREFIX + "release-manifest.json"))
        files = manifest["files"]
        if set(names) != {PREFIX + name for name in (*files, "release-manifest.json")}:
            raise DataValidationError("The demo archive manifest is incomplete or incompatible.")
        for name, record in files.items():
            if name != ".env" and not _safe(name):
                raise DataValidationError("The demo contains an unsafe archive path.")
            info = archive.getinfo(PREFIX + name)
            content = archive.read(info)
            if (stat.S_ISLNK(info.external_attr >> 16) or _sha(content) != record["sha256"]
                    or len(content) != record["bytes"]):
                raise DataValidationError("A demo file differs from its recorded checksum or type.")
    return manifest
