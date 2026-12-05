import hashlib
import json

from steel_energy_mlops import demo_cli
from tests.archive_helpers import make_archive


def test_cli_verifies_and_installs_without_training(tmp_path, capsys):
    archive = tmp_path / "fixture.zip"
    make_archive(archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert demo_cli.main(["verify", str(archive), "--sha256", digest]) == 0
    assert json.loads(capsys.readouterr().out)["source_commit"] == "a" * 40
    target = tmp_path / "demo"
    assert demo_cli.main(["install", "--archive", str(archive), "--sha256", digest,
                          "--destination", str(target)]) == 0
    assert json.loads(capsys.readouterr().out)["models_retrained"] is False
    assert demo_cli.main(["verify", str(archive), "--sha256", "a" * 64]) == 1
    assert "failed" in capsys.readouterr().out


def test_cli_url_install_uses_verified_download(tmp_path, monkeypatch, capsys):
    archive = tmp_path / "fixture.zip"
    make_archive(archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    calls = []

    def fetch(url, destination, sha256):
        calls.append((url, sha256))
        destination.write_bytes(archive.read_bytes())
        return destination

    monkeypatch.setattr(demo_cli, "fetch_package", fetch)
    assert demo_cli.main(["install", "--url", "https://example.test/demo.zip", "--sha256", digest,
                          "--destination", str(tmp_path / "demo")]) == 0
    assert calls == [("https://example.test/demo.zip", digest)]
    assert "archive_sha256" in capsys.readouterr().out


def test_cli_accepts_an_exact_companion_checksum_file(tmp_path, capsys):
    archive = tmp_path / "fixture.zip"
    make_archive(archive)
    checksum = tmp_path / "fixture.zip.sha256"
    checksum.write_text(hashlib.sha256(archive.read_bytes()).hexdigest() + "  fixture.zip\n")
    assert demo_cli.main(["verify", str(archive), "--checksum-file", str(checksum)]) == 0
    assert "source_commit" in capsys.readouterr().out
    checksum.write_text("a" * 64 + "  other.zip\n")
    assert demo_cli.main(["verify", str(archive), "--checksum-file", str(checksum)]) == 1
    assert "exactly" in capsys.readouterr().out
