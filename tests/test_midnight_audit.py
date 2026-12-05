"""Synthetic checks of disjoint supplementary targets and frozen, no-refit audit execution."""

import csv
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from experiments.history_15min import audit_midnight as audit
from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops.forecast_models import _digest, publish_forecast_pair
from steel_energy_mlops.forecast_runtime import export_forecast_pair
from steel_energy_mlops.tracking import store_client
from steel_energy_mlops.training_data import load_training_partition
from tests.forecast_helpers import make_forecast_pair
from tests.helpers import make_row


@pytest.fixture(scope="module")
def audit_pair(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic-midnight-audit")
    pair = make_forecast_pair(root)
    source, cohort = root / "training_source.csv", root / "cohort.csv"
    shutil.copyfile(source, cohort)
    with source.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        for day in range(3, 7):
            target = datetime(2018, 1, day)
            writer.writerow(make_row(target - timedelta(minutes=30), usage=3.))
            writer.writerow(make_row(target, usage=3.))
    evidence = json.loads(json.dumps(pair["evidence"]))
    evidence["plan"]["context_source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    publish_forecast_pair(pair["history"], pair["calendar"], pair["example"], evidence, root / "extended-store",
                          training_cutoff=pair["cutoff"])
    seed = root / "seed"
    manifest = export_forecast_pair(root / "extended-store", seed)
    train = load_training_partition(pair["directory"])
    mask = np.asarray([s.hour != 0 or s.minute != 0 for s in train.timestamps])
    candidate = root / "candidate.json"
    candidate.write_text(json.dumps({"method": "agreement_guarded_persistence", "agreement_fraction": .1,
                                     "cutoff": float(np.quantile(train.target[mask], .75)),
                                     "promoted": False, "validation_passed": False}))
    development = {"test_fixture_only": True,
                   "plan": {"seed_sha256": _digest(manifest),
                            "source_sha256": hashlib.sha256((audit.ROOT / audit.CODE[1]).read_bytes()).hexdigest()},
                   "validation": {"passed": False}}
    (root / "result.json").write_text(json.dumps(development))
    return {**pair, "source": source, "cohort": cohort, "seed": seed, "candidate": candidate}


def freeze(pair, root):
    protocol = root / "protocol.json"
    plan = audit.freeze(pair["source"], pair["cohort"], pair["directory"], pair["seed"],
                        pair["candidate"], protocol, expected_rows=4)
    return protocol, plan


def evaluate(pair, protocol, root):
    return audit.evaluate(pair["source"], pair["cohort"], pair["directory"], pair["seed"],
                          pair["candidate"], protocol, root / "audit")


def test_freeze_selects_only_disjoint_post_training_midnights_without_labels(audit_pair, tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "_labels", lambda *a: pytest.fail("Freezing must not inspect audit labels"))
    protocol, plan = freeze(audit_pair, tmp_path)
    assert plan["target_rows"] == 4 and plan["original_target_rows"] == 160
    assert plan["original_target_overlap"] == 0 and plan["promotion_permitted"] is False
    original = set(audit._dates(audit_pair["cohort"]))
    for stamp in map(datetime.fromisoformat, plan["target_timestamps"]):
        assert stamp not in original and stamp.hour == stamp.minute == 0
        assert stamp > datetime.fromisoformat(plan["train_last_timestamp"])
    with pytest.raises(DataValidationError, match="already exists"):
        freeze(audit_pair, tmp_path)
    assert protocol.is_file()


def test_audit_never_fits_reopens_original_partitions_or_promotes(audit_pair, tmp_path, monkeypatch):
    protocol, _ = freeze(audit_pair, tmp_path)
    original = Path.read_bytes

    def guarded(path):
        assert path.name not in ("validation.csv", "test.csv"), "Original final/validation data must not be rescored"
        return original(path)

    def no_fit(*args, **kwargs):
        pytest.fail("Supplementary audit must use the existing saved weights")

    monkeypatch.setattr(Path, "read_bytes", guarded)
    monkeypatch.setattr(HistGradientBoostingRegressor, "fit", no_fit)
    monkeypatch.setattr(RandomForestRegressor, "fit", no_fit)
    result = evaluate(audit_pair, protocol, tmp_path)
    assert result["target_rows"] == 4 and result["original_target_overlap"] == 0
    assert result["training_performed"] is False and result["original_final_evaluated"] is False
    assert result["promoted"] is False and result["prior_validation_passed"] is False
    assert result["reference_checks"]["high_usage_mae"] is None
    assert result["all_reference_checks_passed"] is False
    client = store_client(tmp_path / "audit/mlflow")
    assert client.search_registered_models() == []
    trace = json.loads(Path(client.download_artifacts(result["run_id"], "supplementary_predictions.json"))
                       .read_text())["rows"]
    assert len(trace) == 4
    for row in trace:
        assert row["history_timestamp"] <= row["history_available_at"] <= row["origin"] < row["target"]
    monkeypatch.setattr(audit, "_labels", lambda *a: pytest.fail("Completed audit must not reopen audit labels"))
    assert evaluate(audit_pair, protocol, tmp_path) == result
    path = tmp_path / "audit/summary.json"
    path.write_text(json.dumps({**result, "target_rows": 99}))
    with pytest.raises(DataValidationError, match="damaged"):
        evaluate(audit_pair, protocol, tmp_path)


@pytest.mark.parametrize("key,value", [
    ("source_code_sha256", {}), ("target_timestamps", []), ("frozen_at", "2099-01-01T00:00:00+00:00"),
])
def test_changed_protocol_is_rejected_before_target_labels(audit_pair, tmp_path, monkeypatch, key, value):
    protocol, plan = freeze(audit_pair, tmp_path)
    protocol.write_text(json.dumps({**plan, key: value}))
    monkeypatch.setattr(audit, "_labels", lambda *a: pytest.fail("Reject changes before reading audit labels"))
    with pytest.raises(DataValidationError):
        evaluate(audit_pair, protocol, tmp_path)
    assert not (tmp_path / "audit/audit_started.json").exists()


def test_interrupted_audit_is_not_silently_run_twice(audit_pair, tmp_path):
    protocol, _ = freeze(audit_pair, tmp_path)
    output = tmp_path / "audit"
    output.mkdir()
    (output / "audit_started.json").write_text("{}")
    with pytest.raises(DataValidationError, match="already started"):
        evaluate(audit_pair, protocol, tmp_path)
