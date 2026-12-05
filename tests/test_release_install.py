import hashlib
from pathlib import Path

import pytest

from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops.release_install import install_package
from tests.archive_helpers import make_archive


def test_fresh_installation_is_complete_and_records_verified_identity(tmp_path):
    archive = tmp_path / "demo.zip"
    make_archive(archive, {"src/code.py": b"# fixture", ".env": b"PORT=1"})
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    target = tmp_path / "new/demo"
    receipt = install_package(archive, target, digest)
    assert receipt["source_commit"] == "a" * 40
    assert receipt["archive_sha256"] == digest
    assert receipt["models_retrained"] is False
    assert (target / "src/code.py").read_bytes() == b"# fixture"
    assert (target / ".env").read_bytes() == b"PORT=1"
    assert (target / "release-manifest.json").is_file()
    assert (target / "installation.json").is_file()
    assert not list(target.parent.glob(".steel-install-*"))
    with pytest.raises(DataValidationError, match="new installation"):
        install_package(archive, target, digest)


@pytest.mark.parametrize("invalid_archive", [False, True])
def test_failed_verification_leaves_no_partial_installation(tmp_path, invalid_archive):
    archive = tmp_path / "demo.zip"
    make_archive(archive)
    if invalid_archive:
        archive.write_bytes(b"not zip")
    target = tmp_path / "demo"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest() if invalid_archive else "a" * 64
    with pytest.raises(DataValidationError):
        install_package(archive, target, digest)
    assert not target.exists()
    assert not list(tmp_path.glob(".steel-install-*"))
    assert not target.with_name("demo.install.lock").exists()


def test_installation_refuses_symlinks_and_another_installer_lock(tmp_path):
    archive = tmp_path / "demo.zip"
    make_archive(archive)
    target = tmp_path / "demo"
    target.symlink_to(tmp_path / "absent", target_is_directory=True)
    with pytest.raises(DataValidationError):
        install_package(archive, target, "a" * 64)
    target.unlink()
    lock = tmp_path / "demo.install.lock"
    lock.write_text("other installer")
    with pytest.raises(DataValidationError, match="lock"):
        install_package(archive, target, "a" * 64)
    assert lock.read_text() == "other installer"


def test_extraction_failure_rolls_back(tmp_path, monkeypatch):
    archive = tmp_path / "demo.zip"
    make_archive(archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    original = Path.write_bytes

    def fail_readme(path, raw):
        if path.name == "README.md":
            raise OSError("disk full")
        return original(path, raw)

    monkeypatch.setattr(Path, "write_bytes", fail_readme)
    with pytest.raises(OSError, match="disk full"):
        install_package(archive, tmp_path / "demo", digest)
    assert not (tmp_path / "demo").exists()
    assert not list(tmp_path.glob(".steel-install-*"))


def test_installer_bounds_local_copy_and_reserves_its_receipt(tmp_path, monkeypatch):
    from steel_energy_mlops import release_install
    archive = tmp_path / "demo.zip"
    make_archive(archive, {"installation.json": b"cannot replace installer metadata"})
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    target = tmp_path / "demo"
    with pytest.raises(DataValidationError, match="reserved"):
        install_package(archive, target, digest)
    assert not target.exists()
    monkeypatch.setattr(release_install, "MAX_TOTAL_BYTES", 1)
    with pytest.raises(DataValidationError, match="size limit"):
        install_package(archive, target, digest)
    assert not target.exists()
