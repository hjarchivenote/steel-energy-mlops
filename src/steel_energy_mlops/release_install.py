"""Install a verified archive into a fresh, isolated directory."""

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Any
import zipfile

from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops.release_archive import MAX_TOTAL_BYTES, PREFIX, verify_package
from steel_energy_mlops.release_integrity import require_sha256, verify_sha256


def install_package(archive: Path, destination: Path, sha256: str) -> dict[str, Any]:
    require_sha256(sha256)
    if archive.stat().st_size > MAX_TOTAL_BYTES:
        raise DataValidationError("The local demo archive exceeds its installation size limit.")
    destination = destination.absolute()
    if destination.exists() or destination.is_symlink():
        raise DataValidationError("Choose a new installation directory; existing work is never replaced.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.with_name(destination.name + ".install.lock")
    try:
        descriptor = lock.open("x")
    except FileExistsError as error:
        raise DataValidationError("Another installation owns this destination lock.") from error
    try:
        with descriptor, TemporaryDirectory(prefix=".steel-install-", dir=destination.parent) as temporary:
            staging = Path(temporary)
            snapshot = staging / "archive.zip"
            shutil.copyfile(archive, snapshot)
            verify_sha256(snapshot, sha256)
            manifest = verify_package(snapshot)
            if "installation.json" in manifest["files"]:
                raise DataValidationError("The archive contains a reserved installation receipt path.")
            project = staging / "project"
            project.mkdir()
            with zipfile.ZipFile(snapshot) as package:
                for name in (*manifest["files"], "release-manifest.json"):
                    target = project / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(package.read(PREFIX + name))
            receipt = {"source_commit": manifest["source_commit"], "archive_sha256": sha256,
                       "models_retrained": False, "final_test_evaluated": False}
            (project / "installation.json").write_text(json.dumps(receipt, indent=2) + "\n")
            if destination.exists() or destination.is_symlink():
                raise DataValidationError("The installation destination appeared while verifying the archive.")
            project.rename(destination)
            return receipt
    finally:
        lock.unlink()
