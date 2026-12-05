"""Synthetic-only checks of final assessment isolation, frozen provenance and score reuse."""

from datetime import datetime
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from experiments.history_15min import evaluate_final as final
from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops.forecast_runtime import export_forecast_pair
from steel_energy_mlops.tracking import store_client
from tests.forecast_helpers import make_forecast_pair


@pytest.fixture(scope="module")
def final_pair(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic-final")
    pair = make_forecast_pair(root, record_count=320)
    seed = root / "seed"
    export_forecast_pair(pair["workspace"], seed)
    return {**pair, "source": root / "training_source.csv", "seed": seed}


def freeze(pair, root, **kwargs):
    protocol = root / "protocol.json"
    result = final.freeze(pair["source"], pair["directory"], pair["seed"], protocol, expected_rows=320, **kwargs)
    return protocol, result


def evaluate(pair, protocol, root):
    return final.evaluate(pair["source"], pair["directory"], pair["seed"], protocol, root / "evaluation")


def test_freeze_cannot_open_validation_or_test_and_never_overwrites(final_pair, tmp_path, monkeypatch):
    original = Path.read_bytes

    def guarded(path):
        assert path.name not in ("validation.csv", "test.csv"), "Freezing must not open holdout labels"
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    protocol, plan = freeze(final_pair, tmp_path)
    assert plan["splits"]["test"]["row_count"] == 48
    assert plan["fit_or_tuning_permitted"] is False
    assert plan["publication_run_id"] == final_pair["published"]["run_id"]
    with pytest.raises(DataValidationError, match="already exists"):
        freeze(final_pair, tmp_path)
    with pytest.raises(DataValidationError, match="cohort"):
        final.freeze(final_pair["source"], final_pair["directory"], final_pair["seed"],
                     tmp_path / "wrong-count.json", expected_rows=5000)
    assert protocol.is_file()


def test_assessment_uses_saved_weights_causal_history_and_reuses_evidence(final_pair, tmp_path, monkeypatch):
    protocol, plan = freeze(final_pair, tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("Final assessment must never fit or tune models")

    monkeypatch.setattr(HistGradientBoostingRegressor, "fit", forbidden)
    monkeypatch.setattr(RandomForestRegressor, "fit", forbidden)
    result = evaluate(final_pair, protocol, tmp_path)
    assert result["target_rows"] == 48 and result["test_evaluated"] is True
    assert result["training_performed"] is False and result["registry_mutated"] is False
    assert sum(result["route_counts"].values()) == 48
    assert result["route_counts"]["midnight_target"] == 1
    assert set(result["checks"]) == {f"{model}_{metric}" for model in ("calendar", "persistence")
                                     for metric in ("mae", "rmse", "p95", "high_mae", "high_bias")}
    assert result["diagnostics"]["missing_history"] is None
    assert result["high_usage_cutoff"] == plan["high_usage_cutoff"]
    client = store_client(tmp_path / "evaluation/mlflow")
    assert client.search_registered_models() == []
    trace = json.loads(Path(client.download_artifacts(result["run_id"],
                                                      "final_predictions_and_availability.json")).read_text())["rows"]
    assert len(trace) == 48
    for row in trace:
        assert datetime.fromisoformat(row["origin"]) < datetime.fromisoformat(row["target"])
        if row["history_timestamp"] is not None:
            assert row["history_timestamp"] <= row["history_available_at"] <= row["origin"]
        else:
            assert row["candidate_kwh"] == row["calendar_kwh"] == row["persistence_kwh"]
    assert json.loads(Path(client.download_artifacts(result["run_id"], "final_summary.json")).read_text()) == result
    read = Path.read_bytes

    def no_second_assessment(path):
        assert path.name != "test.csv", "Completed final results must be reused without rescoring"
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", no_second_assessment)
    assert evaluate(final_pair, protocol, tmp_path) == result
    summary = tmp_path / "evaluation/summary.json"
    summary.write_text(json.dumps({**result, "target_rows": 999}))
    with pytest.raises(DataValidationError, match="different final assessment"):
        evaluate(final_pair, protocol, tmp_path)


@pytest.mark.parametrize("failure", ["source", "code", "threshold", "future-date", "cohort"])
def test_changed_protocol_or_inputs_fail_before_final_labels_open(final_pair, tmp_path, monkeypatch, failure):
    protocol, plan = freeze(final_pair, tmp_path)
    if failure == "source":
        source = tmp_path / "bad-source.csv"
        source.write_text("changed")
        pair = {**final_pair, "source": source}
    else:
        pair = final_pair
        key, value = {"code": ("source_sha256", {}), "threshold": ("high_usage_cutoff", 0.),
                      "future-date": ("frozen_at", "2099-01-01T00:00:00+00:00"),
                      "cohort": ("expected_rows", 999)}[failure]
        plan[key] = value
        protocol.write_text(json.dumps(plan))
    read = Path.read_bytes

    def guarded(path):
        assert path.name != "test.csv", "Reject incompatible final plans before reading target labels"
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    with pytest.raises(DataValidationError):
        evaluate(pair, protocol, tmp_path)
    assert not (tmp_path / "evaluation/assessment_started.json").exists()


def test_interrupted_assessment_is_not_silently_run_twice(final_pair, tmp_path):
    protocol, _ = freeze(final_pair, tmp_path)
    output = tmp_path / "evaluation"
    output.mkdir()
    (output / "assessment_started.json").write_text("{}")
    with pytest.raises(DataValidationError, match="already started"):
        evaluate(final_pair, protocol, tmp_path)


def test_checksum_tampering_is_rejected_before_assessment(final_pair, tmp_path):
    seed = tmp_path / "seed"
    shutil.copytree(final_pair["seed"], seed)
    pair = {**final_pair, "seed": seed}
    protocol, _ = freeze(pair, tmp_path)
    (seed / "payload/history/model.skops").write_bytes(b"corrupt")
    with pytest.raises(DataValidationError, match="checksums"):
        evaluate(pair, protocol, tmp_path)


def test_bad_predictions_are_not_saved_as_success(final_pair, tmp_path, monkeypatch):
    protocol, _ = freeze(final_pair, tmp_path)

    class Broken:
        def predict(self, features):
            return np.full(len(features), np.nan)

    monkeypatch.setattr(final, "load_checked_model", lambda *a: Broken())
    with pytest.raises(DataValidationError, match="finite non-negative"):
        evaluate(final_pair, protocol, tmp_path)
    assert not (tmp_path / "evaluation/summary.json").exists()
