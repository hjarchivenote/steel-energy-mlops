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


def verify_package(path: Path) -> dict[str, Any]:
    """Verify complete membership and hashes before extracting or starting a demo."""
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if (len(set(names)) != len(names) or any(not name.startswith(PREFIX) for name in names)
                or any(stat.S_ISLNK(info.external_attr >> 16) for info in archive.infolist())):
            raise DataValidationError("The demo archive has duplicate entries or an unexpected root.")
        manifest = json.loads(archive.read(PREFIX + "release-manifest.json"))
        files = manifest["files"]
        if (manifest.get("format_version") != 1 or not isinstance(files, dict) or not files
                or re.fullmatch(r"[0-9a-f]{40}", str(manifest.get("source_commit"))) is None
                or set(names) != {PREFIX + name for name in (*files, "release-manifest.json")}):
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
