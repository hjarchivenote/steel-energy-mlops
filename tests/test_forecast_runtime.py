from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import shutil

from fastapi.testclient import TestClient
from filelock import FileLock
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from steel_energy_mlops import forecast_models as models, forecast_runtime as runtime
from steel_energy_mlops.api import create_app
from steel_energy_mlops.cli import main
from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops.forecast_prediction import predict_forecast
from steel_energy_mlops.tracking import DEFAULT_MODEL, champion_version, store_client
from tests.forecast_helpers import make_forecast_pair
from tests.helpers import make_training_data


@pytest.fixture(scope="module")
def portable_pair(tmp_path_factory):
    session = make_forecast_pair(tmp_path_factory.mktemp("portable-forecast"))
    seed = session["workspace"].parent / "seed"
    manifest = runtime.export_forecast_pair(session["workspace"], seed)
    (session["directory"] / "test.csv").unlink()
    return {**session, "seed": seed, "manifest": manifest}


def restore(session, root, seed=None, directory=None, expected_rows=160):
    return runtime.initialize_forecast_runtime(directory or session["directory"], root / "tracking",
                                               seed or session["seed"], expected_rows=expected_rows)


def test_transfer_preserves_predictions_evidence_and_lineage_without_fitting(portable_pair, tmp_path, monkeypatch):
    def forbidden_fit(*args, **kwargs):
        pytest.fail("Restoring a saved forecast pair must not fit any estimator")
    monkeypatch.setattr(HistGradientBoostingRegressor, "fit", forbidden_fit)
    monkeypatch.setattr(RandomForestRegressor, "fit", forbidden_fit)
    result = restore(portable_pair, tmp_path)
    assert result["restored"] is True and result["training_performed"] is False
    assert result["restored_from"]["publication_run_id"] == portable_pair["published"]["run_id"]
    assert result["evidence_run_id"] == "a" * 32 and result["test_evaluated"] is False
    stamps = (datetime(2019, 1, 7, 10), datetime(2019, 1, 8))
    before = predict_forecast(stamps, (), portable_pair["workspace"])
    after = predict_forecast(stamps, (), tmp_path / "tracking")
    assert before["predictions"] == after["predictions"]
    assert after["restored_from"] == result["restored_from"]
    tracker = store_client(tmp_path / "tracking")
    version = champion_version(tracker, models.DEFAULT_FORECAST_MODEL)
    assert version.tags["initialization"] == "seed_restore"
    assert champion_version(tracker, DEFAULT_MODEL) is None
    record = json.loads(Path(tracker.download_artifacts(result["run_id"], "restoration_source.json")).read_text())
    assert record["training_performed"] is False
    assert tracker.get_run(result["run_id"]).data.tags["purpose"] == "forecast_pair_restoration"
    with TestClient(create_app(tmp_path / "tracking")) as client:
        assert client.get("/forecast/ready").json()["restored_from"] == result["restored_from"]
        output = client.post("/forecast", json={"timestamps": [stamp.isoformat() for stamp in stamps]}).json()
    assert output["restored_from"] == result["restored_from"]
    saved = Path(tracker.download_artifacts(output["run_id"], "response.json"))
    assert json.loads(saved.read_text()) == output
    repeat = restore(portable_pair, tmp_path, tmp_path / "missing-seed")
    assert repeat["restored"] is False and repeat["model_version"] == result["model_version"]
    assert len(tracker.search_model_versions(f"name='{models.DEFAULT_FORECAST_MODEL}'")) == 1


def test_forecast_export_and_restore_commands(portable_pair, tmp_path, capsys):
    seed = tmp_path / "seed"
    assert main(["export-forecast", "--workspace", str(portable_pair["workspace"]), "--output", str(seed)]) == 0
    assert json.loads(capsys.readouterr().out)["source_version"] == portable_pair["published"]["model_version"]
    assert main(["init-forecast-runtime", "--data", str(portable_pair["directory"]),
                 "--workspace", str(tmp_path / "tracking"), "--model-seed", str(seed),
                 "--expected-rows", "160"]) == 0
    assert json.loads(capsys.readouterr().out)["training_performed"] is False
    assert main(["export-forecast", "--model-name", "../bad", "--output", str(tmp_path / "other")]) == 2
    assert "Forecast export failed:" in capsys.readouterr().err
    assert main(["init-forecast-runtime", "--data", str(tmp_path / "missing"), "--workspace", str(tmp_path),
                 "--model-seed", str(seed)]) == 2
    assert "Forecast restoration failed:" in capsys.readouterr().err


def test_export_never_overwrites_or_invents_a_pair(portable_pair, tmp_path):
    before = (portable_pair["seed"] / "manifest.json").read_bytes()
    with pytest.raises(DataValidationError, match="already exists"):
        runtime.export_forecast_pair(portable_pair["workspace"], portable_pair["seed"])
    assert (portable_pair["seed"] / "manifest.json").read_bytes() == before
    with pytest.raises(DataValidationError, match="compatible"):
        runtime.export_forecast_pair(tmp_path / "empty", tmp_path / "new")
    with pytest.raises(DataValidationError, match="separate model name"):
        runtime.export_forecast_pair(portable_pair["workspace"], tmp_path / "calendar", DEFAULT_MODEL)


@pytest.mark.parametrize("failure", ["list", "format", "boolean-format", "name", "version", "value-type",
                                     "run", "empty-hashes", "file",
                                     "tags", "contract", "tag-type", "reference", "evidence", "archive"])
def test_bad_seeds_cannot_register_a_forecast_champion(portable_pair, tmp_path, failure):
    seed = tmp_path / "seed"
    shutil.copytree(portable_pair["seed"], seed)
    manifest = deepcopy(portable_pair["manifest"])
    if failure == "list":
        manifest = []
    elif failure in ("format", "boolean-format", "name", "version", "value-type", "run", "empty-hashes"):
        key, value = {"format": ("format_version", 99), "name": ("model_name", "different"),
                      "version": ("source_version", "0"), "run": ("source_run_id", "wrong"),
                      "empty-hashes": ("files_sha256", {}), "boolean-format": ("format_version", True),
                      "value-type": ("source_version", 1)}[failure]
        manifest[key] = value
    elif failure == "file":
        (seed / "payload/unexpected").write_text("changed")
    elif failure == "tags":
        manifest["source_tags"] = []
    elif failure == "contract":
        manifest["source_tags"]["feature_contract"] = "different"
    elif failure == "tag-type":
        manifest["source_tags"]["extra"] = True
    elif failure == "reference":
        manifest["source_model_uri"] = "models:/different"
    elif failure == "evidence":
        path = seed / "payload/frozen_validation.json"
        evidence = json.loads(path.read_text())
        evidence["scores"]["candidate"]["mae"] = 9999.
        path.write_text(json.dumps(evidence))
        path = seed / "payload/forecast_bundle.json"
        bundle = json.loads(path.read_text())
        bundle["evidence_sha256"] = models._digest(evidence)
        path.write_text(json.dumps(bundle))
        manifest["source_tags"]["bundle_sha256"] = models._digest(bundle)
        manifest["files_sha256"] = runtime._hashes(seed / "payload")
    else:
        (seed / "payload/history/model.skops").write_bytes(b"damaged model archive")
        manifest["files_sha256"] = runtime._hashes(seed / "payload")
    (seed / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(DataValidationError):
        restore(portable_pair, tmp_path, seed)
    assert champion_version(store_client(tmp_path / "tracking"), models.DEFAULT_FORECAST_MODEL) is None


def test_runtime_data_and_active_training_protect_existing_models(portable_pair, tmp_path):
    with pytest.raises(DataValidationError, match="row count"):
        restore(portable_pair, tmp_path, expected_rows=5000)
    other = make_training_data(tmp_path, 192)
    with pytest.raises(DataValidationError, match="provenance"):
        restore(portable_pair, tmp_path, directory=other, expected_rows=192)
    workspace = tmp_path / "tracking"
    workspace.mkdir(exist_ok=True)
    with FileLock(workspace / "training.lock"), pytest.raises(DataValidationError, match="workspace lock"):
        restore(portable_pair, tmp_path)
    result = restore(portable_pair, tmp_path)
    with pytest.raises(DataValidationError, match="provenance"):
        restore(portable_pair, tmp_path, directory=other, expected_rows=192)
    version = champion_version(store_client(workspace), models.DEFAULT_FORECAST_MODEL)
    assert str(version.version) == result["model_version"]


@pytest.mark.parametrize("failure", ["shape", "version", "run", "seed", "registry"])
def test_invalid_restoration_lineage_is_rejected(portable_pair, failure):
    _, bundle, evidence = runtime._seed(portable_pair["seed"], models.DEFAULT_FORECAST_MODEL)
    origin = {"model_version": "1", "publication_run_id": "b" * 32, "seed_sha256": "c" * 64}
    if failure == "shape":
        origin = {}
    elif failure in ("version", "run", "seed"):
        origin[{"version": "model_version", "run": "publication_run_id", "seed": "seed_sha256"}[failure]] = "wrong"
    bundle["restored_from"] = origin
    tags = {**portable_pair["manifest"]["source_tags"], "bundle_sha256": models._digest(bundle)}
    with pytest.raises(DataValidationError):
        models.require_forecast_bundle(bundle, evidence, tags)
