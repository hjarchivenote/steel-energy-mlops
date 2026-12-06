"""Synthetic release fixtures exercise provenance, archive isolation and corruption checks."""

import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

import pytest

from steel_energy_mlops import release_packaging as release
from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops.forecast_monitoring import export_forecast_reference
from steel_energy_mlops.forecast_runtime import export_forecast_pair
from steel_energy_mlops.runtime import export_champion
from steel_energy_mlops.training import train_models
from tests.forecast_helpers import make_forecast_pair

ROOT = Path(__file__).resolve().parents[1]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root)


def commit(root):
    git(root, "add", ".")
    git(root, "-c", "user.name=Synthetic Test", "-c", "user.email=test@example.invalid",
        "commit", "-qm", "Synthetic test fixture")


@pytest.fixture(scope="module")
def release_fixture(tmp_path_factory):
    temporary = tmp_path_factory.mktemp("synthetic-release")
    pair = make_forecast_pair(temporary / "models")
    assert train_models(pair["directory"], pair["workspace"], families=("ridge",))["promoted"]
    root = temporary / "repo"
    root.mkdir()
    with zipfile.ZipFile(io.BytesIO(git(ROOT, "archive", "--format=zip", "HEAD"))) as archive:
        archive.extractall(root)
    shutil.copytree(ROOT / "src", root / "src", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    assessed = ROOT / "experiments/history_15min"
    shutil.copytree(assessed / "frozen_source", root / "experiments/history_15min/frozen_source", dirs_exist_ok=True)
    shutil.copyfile(assessed / "runtime_source_compatibility.json",
                    root / "experiments/history_15min/runtime_source_compatibility.json")
    shutil.copytree(pair["directory"], root / "data/processed")
    for path in ("data/raw/Steel_industry_data.csv", "data/coursework/Steel_industry_data_5000.csv"):
        shutil.copyfile(temporary / "models/training_source.csv", root / path)
    seeds = root / "artifacts/deployment"
    export_champion(pair["workspace"], seeds / "champion")
    forecast = export_forecast_pair(pair["workspace"], seeds / "forecast")
    export_forecast_reference(temporary / "models/training_source.csv", pair["directory"], pair["workspace"],
                              seeds / "forecast-reference")
    preparation = json.loads((root / "data/processed/manifest.json").read_text())
    protocol_path = root / "experiments/history_15min/final_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    protocol.update(seed_sha256=release._digest(forecast), splits=preparation["splits"], expected_rows=160,
                    context_source_sha256=pair["evidence"]["plan"]["context_source_sha256"],
                    publication_run_id=forecast["source_run_id"], model_version=forecast["source_version"],
                    evidence_run_id=pair["evidence"]["run_id"],
                    preparation_manifest_sha256=sha((root / "data/processed/manifest.json").read_bytes()))
    protocol_path.write_text(json.dumps(protocol, sort_keys=True))
    # Explicit stand-in metrics check packaging contracts; they are not factory performance results.
    final = {"test_fixture_only": True, "protocol_sha256": sha(protocol_path.read_bytes()),
             "run_id": "synthetic-final", "publication_run_id": forecast["source_run_id"],
             "model_version": forecast["source_version"], "evidence_run_id": pair["evidence"]["run_id"],
             "test_sha256": preparation["splits"]["test"]["sha256"], "target_rows": 24,
             "test_evaluated": True, "training_performed": False, "registry_mutated": False,
             "scores": {"candidate": {"mae": 1.}}}
    (root / "experiments/history_15min/final_assessment.json").write_text(json.dumps(final))
    git(root, "init", "-q")
    commit(root)
    return root


@pytest.fixture
def release_repo(release_fixture, tmp_path):
    root = tmp_path / "repo"
    shutil.copytree(release_fixture, root)
    return root


def test_release_is_complete_reproducible_and_contains_only_explicit_local_assets(release_repo):
    root = release_repo
    (root / "artifacts/unrelated.db").write_text("private test state")
    (root / ".env").write_text("SHOULD_NEVER_SHIP=private-test-value\n")
    first = release.build_package(root, expected_rows=160)
    second = release.build_package(root, root / "artifacts/second.zip", expected_rows=160)
    assert first["sha256"] == second["sha256"]
    manifest = release.verify_package(Path(first["archive"]))
    assert manifest["source_commit"] == git(root, "rev-parse", "HEAD").decode().strip()
    assert manifest["test_fixture_only"] is True and manifest["midnight_development_candidate_deployed"] is False
    assert manifest["target_rows"] == 160 and manifest["forecast_reference_rows"] == 112
    with zipfile.ZipFile(first["archive"]) as archive:
        packaged_test = archive.read(release.PREFIX + "data/processed/test.csv")
        assert packaged_test == (root / "data/processed/test.csv").read_bytes()
        assert "SHOULD_NEVER_SHIP" not in archive.read(release.PREFIX + ".env").decode()
        assert not any(name.endswith(".db") or "/.git/" in name for name in archive.namelist())
        assert b"COMPOSE_PROJECT_NAME=steel-energy-demo-" in archive.read(release.PREFIX + ".env")
    assert Path(first["archive"]).with_suffix(".zip.sha256").read_text().startswith(first["sha256"])
    with pytest.raises(DataValidationError, match="refusing to overwrite"):
        release.build_package(root, expected_rows=160)


def test_uncommitted_source_is_rejected(release_repo):
    (release_repo / "README.md").write_text("uncommitted changes")
    with pytest.raises(DataValidationError, match="Commit or set aside"):
        release.build_package(release_repo, expected_rows=160)


def test_nested_directory_cannot_silently_package_its_parent_checkout(release_repo):
    with pytest.raises(DataValidationError, match="checkout root"):
        release.build_package(release_repo / "data", expected_rows=160)


@pytest.mark.parametrize("failure", ["partition", "raw", "cohort", "model", "reference", "linked"])
def test_corrupt_or_mixed_local_assets_cannot_be_packaged(release_repo, failure):
    root = release_repo
    relative = {"partition": "data/processed/test.csv", "raw": "data/raw/Steel_industry_data.csv",
                "cohort": "data/coursework/Steel_industry_data_5000.csv",
                "model": "artifacts/deployment/forecast/payload/history/model.skops",
                "reference": "artifacts/deployment/forecast-reference/reference.csv",
                "linked": "artifacts/deployment/forecast/payload/history/model.skops"}[failure]
    path = root / relative
    if failure == "linked":
        other = root / "artifacts/other.skops"
        path.rename(other)
        path.symlink_to(other)
    else:
        path.write_text("damaged asset")
    with pytest.raises(DataValidationError):
        release.build_package(root, expected_rows=160)


@pytest.mark.parametrize("failure", ["final-model", "code", "required", "private", "count"])
def test_wrong_source_or_performance_identity_cannot_be_labeled_as_a_release(release_repo, failure):
    root = release_repo
    if failure == "final-model":
        path = root / "experiments/history_15min/final_assessment.json"
        final = json.loads(path.read_text())
        path.write_text(json.dumps({**final, "publication_run_id": "wrong-model"}))
    elif failure == "code":
        path = root / "src/steel_energy_mlops/forecast_inputs.py"
        path.write_text(path.read_text() + "\n# Changed final-evaluation behavior\n")
    elif failure == "required":
        (root / "compose.yaml").unlink()
    elif failure == "private":
        (root / "private.key").write_text("test-only private file")
        git(root, "add", "-f", "private.key")
    if failure != "count":
        commit(root)
    with pytest.raises(DataValidationError):
        release.build_package(root, expected_rows=5000 if failure == "count" else 160)


def test_archive_tampering_is_rejected(release_repo):
    result = release.build_package(release_repo, expected_rows=160)
    original = Path(result["archive"])
    corrupted = original.with_name("corrupted.zip")
    with zipfile.ZipFile(original) as before, zipfile.ZipFile(corrupted, "w") as after:
        for info in before.infolist():
            after.writestr(info, b"changed" if info.filename.endswith("/README.md") else before.read(info))
    with pytest.raises(DataValidationError, match="checksum"):
        release.verify_package(corrupted)


def test_package_cli_can_verify_an_existing_archive(release_repo, capsys):
    result = release.build_package(release_repo, expected_rows=160)
    release.main(["--verify", result["archive"]])
    assert json.loads(capsys.readouterr().out)["source_commit"] == result["source_commit"]
