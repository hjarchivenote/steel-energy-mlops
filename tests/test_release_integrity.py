import hashlib

import pytest

from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops.release_integrity import checksum_sidecar, require_sha256, verify_sha256


def test_streamed_digest_and_matching_sidecar(tmp_path):
    path = tmp_path / "demo.zip"
    raw = b"archive fixture" * 100000
    path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    sidecar = tmp_path / "demo.zip.sha256"
    sidecar.write_text(digest + "  demo.zip\n")
    assert checksum_sidecar(sidecar, path.name) == digest
    assert verify_sha256(path, digest) == digest
    with pytest.raises(DataValidationError, match="differs"):
        verify_sha256(path, "a" * 64)


@pytest.mark.parametrize("value", ["", "A" * 64, "a" * 63, "a" * 65, "z" * 64, "a" * 64 + "\n"])
def test_only_complete_lowercase_digests_are_accepted(value):
    with pytest.raises(DataValidationError):
        require_sha256(value)


@pytest.mark.parametrize("name,contents", [("demo.zip", "bad"),
                                           ("demo.zip", "a" * 64 + "  another.zip\n"),
                                           ("demo.zip", "a" * 64 + "  demo.zip\nextra"),
                                           ("../demo.zip", "a" * 64 + "  ../demo.zip"),
                                           ("dir\\demo.zip", "a" * 64 + "  dir\\demo.zip"),
                                           ("demo.zip", "x" * 4097)])
def test_sidecar_cannot_select_another_file(tmp_path, name, contents):
    sidecar = tmp_path / "checksum"
    sidecar.write_text(contents)
    with pytest.raises(DataValidationError):
        checksum_sidecar(sidecar, name)
