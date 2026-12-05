import json
import stat
import zipfile

import pytest

from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops.release_archive import PREFIX
import os
from pathlib import Path
import subprocess
import sys

from steel_energy_mlops.release_archive import verify_package
from tests.archive_helpers import make_archive


def test_archive_checksums_can_be_verified_without_model_dependencies(tmp_path):
    path = tmp_path / "fixture.zip"
    manifest = make_archive(path)
    assert verify_package(path) == manifest
    script = """
import importlib.abc
import sys
class NoAnalytics(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'mlflow', 'evidently', 'sklearn', 'numpy', 'pandas', 'sqlalchemy'}:
            raise AssertionError('Archive verification imported analytics: ' + fullname)
sys.meta_path.insert(0, NoAnalytics())
from pathlib import Path
from steel_energy_mlops.release_archive import verify_package
assert verify_package(Path(sys.argv[1]))['source_commit'] == 'a' * 40
"""
    root = Path(__file__).resolve().parents[1]
    environment = {**os.environ, "PYTHONPATH": str(root / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")}
    result = subprocess.run([sys.executable, "-c", script, str(path)], env=environment,
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("manifest", [None, [], {}, {"format_version": True},
                                      {"format_version": 1, "files": {}, "source_commit": "a" * 40},
                                      {"format_version": 1, "files": {"README.md": None}, "source_commit": "a" * 40},
                                      {"format_version": 1, "files": {"README.md": {
                                          "sha256": "bad", "bytes": 1}}, "source_commit": "a" * 40},
                                      {"format_version": 1, "files": {"README.md": {"sha256": "a" * 64, "bytes": True}},
                                       "source_commit": "a" * 40},
                                      {"format_version": 1, "files": {"README.md": {"sha256": "a" * 64, "bytes": -1}},
                                       "source_commit": "a" * 40}])
def test_invalid_manifest_is_a_controlled_validation_failure(tmp_path, manifest):
    path = tmp_path / "broken.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(PREFIX + "release-manifest.json", json.dumps(manifest))
    with pytest.raises(DataValidationError):
        verify_package(path)


@pytest.mark.parametrize("raw", [b"not a zip", b"PK", b""])
def test_truncated_archives_fail_cleanly(tmp_path, raw):
    path = tmp_path / "broken.zip"
    path.write_bytes(raw)
    with pytest.raises(DataValidationError):
        verify_package(path)


@pytest.mark.parametrize("raw", [b"{", b"\xff"])
def test_invalid_manifest_encoding_and_json_fail_cleanly(tmp_path, raw):
    path = tmp_path / "broken.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(PREFIX + "release-manifest.json", raw)
    with pytest.raises(DataValidationError):
        verify_package(path)


def test_missing_manifest_and_missing_archive_fail_cleanly(tmp_path):
    path = tmp_path / "missing.zip"
    with pytest.raises(DataValidationError):
        verify_package(path)
    with zipfile.ZipFile(path, "w"):
        pass
    with pytest.raises(DataValidationError):
        verify_package(path)


@pytest.mark.parametrize("limit,value", [("MAX_FILES", 1), ("MAX_FILE_BYTES", 2),
                                         ("MAX_TOTAL_BYTES", 3), ("MAX_MANIFEST_BYTES", 2)])
def test_archive_expansion_is_bounded_before_payload_reads(tmp_path, monkeypatch, limit, value):
    from steel_energy_mlops import release_archive
    path = tmp_path / "fixture.zip"
    make_archive(path)
    monkeypatch.setattr(release_archive, limit, value)
    with pytest.raises(DataValidationError, match="limit"):
        verify_package(path)


@pytest.mark.parametrize("name", ["../escape", "bad:drive", "bad\nname", "folder/", "back\\slash"])
def test_unsafe_install_names_are_rejected(tmp_path, name):
    path = tmp_path / "fixture.zip"
    make_archive(path, {name: b"x"})
    with pytest.raises(DataValidationError):
        verify_package(path)


@pytest.mark.parametrize("mode", [stat.S_IFLNK, stat.S_IFIFO, stat.S_IFSOCK])
def test_special_archive_entries_are_rejected(tmp_path, mode):
    path = tmp_path / "fixture.zip"
    info = zipfile.ZipInfo(PREFIX + "special")
    info.external_attr = (mode | 0o600) << 16
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(info, b"x")
    with pytest.raises(DataValidationError):
        verify_package(path)


@pytest.mark.parametrize("names", [("code.py", "CODE.py"), ("caf\u00e9.py", "cafe\u0301.py")])
def test_filenames_cannot_collide_on_case_insensitive_or_unicode_filesystems(tmp_path, names):
    path = tmp_path / "fixture.zip"
    make_archive(path, {name: b"fixture" for name in names})
    with pytest.raises(DataValidationError, match="conflicting"):
        verify_package(path)


@pytest.mark.parametrize("changes,payload", [({"source_commit": int("1" * 40)}, None), ({}, {".": b"x"})])
def test_manifest_identity_and_file_paths_retain_strict_json_types(tmp_path, changes, payload):
    path = tmp_path / "fixture.zip"
    make_archive(path, payload=payload, manifest_changes=changes)
    with pytest.raises(DataValidationError):
        verify_package(path)
