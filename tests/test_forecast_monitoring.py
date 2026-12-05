"""Forecast monitoring checks synthetic requests, causal inputs and portable training provenance."""

from copy import deepcopy
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import shutil

from filelock import FileLock
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from steel_energy_mlops import cli, forecast_models, forecast_monitoring as monitor
from steel_energy_mlops import forecast_dashboard as dashboard, monitoring_worker as worker
from steel_energy_mlops.data import DataValidationError, ElectricalReadings, EnergyRecord
from steel_energy_mlops.forecast_inputs import AvailableObservation
from steel_energy_mlops.forecast_prediction import predict_forecast
from steel_energy_mlops.forecast_runtime import export_forecast_pair, initialize_forecast_runtime
from steel_energy_mlops.preparation import prepare_dataset
from steel_energy_mlops.tracking import store_client
from tests.forecast_helpers import make_forecast_pair
from tests.test_automatic_monitoring import StopAfter

MODEL = forecast_models.DEFAULT_FORECAST_MODEL


@pytest.fixture(scope="module")
def reference_pair(tmp_path_factory):
    root = tmp_path_factory.mktemp("forecast-monitor")
    pair = make_forecast_pair(root, record_count=512)
    seed, reference = root / "seed", root / "reference"
    export_forecast_pair(pair["workspace"], seed)
    # Export must not require validation or final test observations.
    (pair["directory"] / "validation.csv").unlink()
    (pair["directory"] / "test.csv").unlink()
    manifest = monitor.export_forecast_reference(root / "training_source.csv", pair["directory"],
                                                 pair["workspace"], reference)
    return {**pair, "seed": seed, "reference": reference, "manifest": manifest, "root": root}


@pytest.fixture
def monitored_store(reference_pair, tmp_path):
    workspace, reference = tmp_path / "tracking", tmp_path / "reference"
    # Runtime data checks need validation values, but the reference export above did not.
    directory = tmp_path / "prepared"
    source = reference_pair["root"] / "training_source.csv"
    prepare_dataset(source, directory, expected_rows=512)
    initialize_forecast_runtime(directory, workspace, reference_pair["seed"], expected_rows=512)
    shutil.copytree(reference_pair["reference"], reference)
    return workspace, reference, store_client(workspace)


def forecast_request(workspace, count=112, *, history=True, start=datetime(2019, 1, 7, 10)):
    stamps = tuple(start + timedelta(minutes=15 * i) for i in range(count))
    observations = tuple(AvailableObservation(
        EnergyRecord(stamp - timedelta(minutes=30), 20. + i % 13, ElectricalReadings(2., 1., 80., 90.)),
        stamp - timedelta(minutes=15)) for i, stamp in enumerate(stamps)) if history else ()
    return predict_forecast(stamps, observations, workspace)


def replace_artifact(client, run_id, name, value):
    path = Path(client.download_artifacts(run_id, name))
    path.write_text(json.dumps(value))
    client.log_artifact(run_id, str(path))


def test_reference_is_training_only_and_bound_to_source_pair(reference_pair, monkeypatch):
    pair = reference_pair
    frame = pd.read_csv(pair["reference"] / "reference.csv")
    manifest = pair["manifest"]
    assert len(frame) == manifest["reference_rows"] == 358
    assert frame.timestamp.iloc[-1] == pair["cutoff"]
    assert frame["history_available"].sum() == manifest["history_rows"]
    assert manifest["source_publication_run_id"] == pair["published"]["run_id"]
    assert manifest["training_performed"] is False and manifest["test_evaluated"] is False
    assert manifest["csv_sha256"] == hashlib.sha256((pair["reference"] / "reference.csv").read_bytes()).hexdigest()
    with pytest.raises(DataValidationError, match="already exists"):
        monitor.export_forecast_reference(pair["root"] / "training_source.csv", pair["directory"],
                                          pair["workspace"], pair["reference"])
    metadata = forecast_models.forecast_metadata(store_client(pair["workspace"]))
    monkeypatch.setattr(monitor, "load_forecast_pair", lambda *args: (None, None, {**metadata, "train_sha256": "bad"}))
    with pytest.raises(DataValidationError, match="provenance"):
        monitor.export_forecast_reference(pair["root"] / "training_source.csv", pair["directory"],
                                          pair["workspace"], pair["root"] / "wrong-reference")


def test_monitor_reports_two_scopes_deduplicates_and_does_not_load_models(monitored_store, monkeypatch):
    workspace, reference, client = monitored_store
    forecast_request(workspace)
    forecast_request(workspace)
    monkeypatch.setattr(forecast_models, "load_model", lambda *a, **kw: pytest.fail("Monitoring must not load models"))
    result = monitor.monitor_forecasts(reference, workspace, only_if_changed=True)
    assert (result["unique_rows"], result["raw_rows"], result["duplicate_rows_removed"]) == (112, 224, 112)
    assert result["reason_counts"] == dict(zip(monitor.REASONS, (111, 1, 0, 0), strict=True))
    assert result["fallback_share"] == 1 / 112
    for key, columns in (("all_routes", monitor.ALL_COLUMNS), ("history_inputs", monitor.HISTORY_COLUMNS)):
        section = result[key]
        assert set(section["column_scores"]) == set(columns)
        assert section["status"] in ("distribution_changed", "no_drift_detected")
    view = dashboard.load_forecast_dashboard(workspace)
    assert view.state == "ready" and len(view.reports) == 2
    assert all("<html" in html.lower() for html in view.reports.values())
    assert view.summary == result
    assert all(result[key] is False for key in ("performance_evaluated", "test_evaluated", "registry_mutated"))
    again = monitor.monitor_forecasts(reference, workspace, only_if_changed=True)
    assert again == {"status": "skipped_unchanged", "model_name": MODEL, "run_id": result["run_id"]}
    assert client.get_registered_model(MODEL).aliases["champion"] == 1


def test_reference_reexport_after_restoration_keeps_original_identity(monitored_store, reference_pair, tmp_path):
    workspace, _, _ = monitored_store
    output = tmp_path / "restored-reference"
    manifest = monitor.export_forecast_reference(reference_pair["root"] / "training_source.csv",
                                                 tmp_path / "prepared", workspace, output)
    assert manifest == reference_pair["manifest"]
    assert monitor.monitor_forecasts(output, workspace)["unique_rows"] == 0


def test_fallbacks_do_not_become_zero_sensor_values_or_a_history_verdict(monitored_store):
    workspace, reference, client = monitored_store
    forecast_request(workspace, history=False)
    result = monitor.monitor_forecasts(reference, workspace)
    assert result["fallback_rows"] == 112 and result["history_rows"] == 0
    assert result["all_routes"]["html_artifact"]
    assert result["history_inputs"]["status"] == "insufficient_data"
    current = pd.read_csv(client.download_artifacts(result["run_id"], "current_forecasts.csv"))
    assert current[list(monitor.HISTORY_COLUMNS[:-1])].isna().all().all()
    assert dashboard.load_forecast_dashboard(workspace).reports.keys() == {"all_routes"}
    # A later replay of a target replaces the earlier fallback for that same target.
    forecast_request(workspace, count=1)
    updated = monitor.monitor_forecasts(reference, workspace)
    assert updated["unique_rows"] == 112 and updated["history_rows"] == 1


def test_empty_or_small_batches_expose_counts_without_false_verdict(monitored_store):
    workspace, reference, client = monitored_store
    empty = monitor.monitor_forecasts(reference, workspace)
    assert empty["unique_rows"] == 0 and empty["fallback_share"] is None
    assert empty["all_routes"]["status"] == "insufficient_data"
    forecast_request(workspace, count=2)
    result = monitor.monitor_forecasts(reference, workspace)
    assert result["all_routes"]["html_artifact"] is None
    run = client.get_run(result["run_id"])
    orphan = client.create_run(run.info.experiment_id, tags={"operation": monitor.OPERATION})
    for name, value in run.data.params.items():
        client.log_param(orphan.info.run_id, name, value)
    restarted = monitor.monitor_forecasts(reference, workspace, only_if_changed=True)
    assert client.get_run(orphan.info.run_id).info.status == "KILLED"
    assert restarted["run_id"] != result["run_id"]
    with FileLock(workspace / "forecast_monitoring.lock", timeout=0):
        assert monitor.monitor_forecasts(reference, workspace)["status"] == "skipped_busy"


def test_reference_corruption_is_recorded_and_repaired_without_old_verdict(monitored_store):
    workspace, reference, client = monitored_store
    monitor.monitor_forecasts(reference, workspace, only_if_changed=True)
    csv = reference / "reference.csv"
    original = csv.read_bytes()
    csv.write_text("broken")
    with pytest.raises(DataValidationError, match="checksum"):
        monitor.monitor_forecasts(reference, workspace, only_if_changed=True)
    waiting = monitor.monitor_forecasts(reference, workspace, only_if_changed=True)
    assert waiting["status"] == "retry_wait" and client.get_run(waiting["run_id"]).info.status == "FAILED"
    assert dashboard.load_forecast_dashboard(workspace).state == "monitoring_failed"
    csv.write_bytes(original)
    assert monitor.monitor_forecasts(reference, workspace, only_if_changed=True)["unique_rows"] == 0
    csv.unlink()
    with pytest.raises(OSError):
        monitor.monitor_forecasts(reference, workspace, only_if_changed=True)


def test_causal_artifact_corruption_fails_instead_of_reporting_drift(monitored_store):
    workspace, reference, client = monitored_store
    result = forecast_request(workspace, count=3)
    run_id = result["run_id"]
    original = {name: json.loads(Path(client.download_artifacts(run_id, name)).read_text())
                for name in ("request.json", "inputs.json", "response.json")}
    changes = (("inputs.json", lambda d: d["rows"][0]["features"].__setitem__(7, 999.)),
               ("response.json", lambda d: d["predictions"][0].__setitem__("source_available_at", "2099-01-08")),
               ("response.json", lambda d: d.__setitem__("publication_run_id", "wrong")),
               ("request.json", lambda d: d["observations"][0].__setitem__("usage_kwh", True)))
    for name, change in changes:
        broken = deepcopy(original[name])
        change(broken)
        replace_artifact(client, run_id, name, broken)
        with pytest.raises(DataValidationError, match="Logged forecast"):
            monitor.monitor_forecasts(reference, workspace)
        replace_artifact(client, run_id, name, original[name])
    assert monitor.monitor_forecasts(reference, workspace)["unique_rows"] == 3
    client.set_tag(run_id, "publication_run_id", "different")
    assert monitor.monitor_forecasts(reference, workspace)["unique_rows"] == 0


def test_reference_contract_rejects_incompatible_provenance_and_bad_frames(reference_pair, tmp_path):
    reference = tmp_path / "reference"
    shutil.copytree(reference_pair["reference"], reference)
    metadata = forecast_models.forecast_metadata(store_client(reference_pair["workspace"]))
    original = reference_pair["manifest"]
    manifest_path = reference / "manifest.json"
    for key, value in (("source_publication_run_id", "bad"), ("performance_evaluated", True),
                       ("reference_rows", 1), ("history_rows", 0)):
        manifest_path.write_text(json.dumps({**original, key: value}))
        with pytest.raises(DataValidationError):
            monitor._reference(reference, metadata, original["context_source_sha256"])
    manifest_path.write_text(json.dumps(original))
    baseline = pd.read_csv(reference / "reference.csv")
    for modify in (lambda d: d.__setitem__("timestamp", 7),
                   lambda d: d.__setitem__("time_of_day_sin", 99.),
                   lambda d: d.__setitem__("prediction_kwh", -1.),
                   lambda d: d.__setitem__("history_available", 9),
                   lambda d: d.__setitem__("last_observed_usage_kwh", np.nan)):
        broken = baseline.copy()
        modify(broken)
        with pytest.raises(DataValidationError):
            monitor._check_frame(broken)
    with pytest.raises(DataValidationError):
        monitor._check_frame(baseline.iloc[::-1])
    with pytest.raises(DataValidationError):
        monitor._check_frame(baseline.iloc[:0])


def test_saved_summary_and_dashboard_reject_corruption(monitored_store):
    workspace, reference, client = monitored_store
    summary = monitor.monitor_forecasts(reference, workspace)
    metadata = forecast_models.forecast_metadata(client)
    for key, value in (("performance_evaluated", True), ("fallback_rows", 1),
                       ("as_of_request_time", "invalid"), ("reference_sha256", "bad")):
        with pytest.raises(DataValidationError):
            monitor.validate_forecast_summary({**summary, key: value}, metadata, summary["run_id"])
    broken = deepcopy(summary)
    broken["all_routes"]["column_scores"] = {"prediction_kwh": 1.}
    with pytest.raises(DataValidationError):
        monitor.validate_forecast_summary(broken, metadata, summary["run_id"])
    replace_artifact(client, summary["run_id"], "reference_manifest.json", {})
    with pytest.raises(DataValidationError, match="reference metadata"):
        dashboard.load_forecast_dashboard(workspace)


def test_read_only_forecast_panel_handles_empty_full_and_failed_snapshots(monitored_store, monkeypatch):
    workspace, reference, client = monitored_store
    monkeypatch.setenv("STEEL_ENERGY_WORKSPACE", str(workspace))
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "dashboard/app.py").run(timeout=60)
    app.selectbox[0].select("15-minute forecast").run(timeout=60)
    assert not app.exception and not app.error
    assert any("No forecast monitoring" in item.value for item in app.info)
    monitor.monitor_forecasts(reference, workspace)
    app.button[0].click().run(timeout=60)
    assert not app.exception and app.metric[0].value == "0" and not app.get("iframe")
    forecast_request(workspace)
    snapshot = monitor.monitor_forecasts(reference, workspace, max_runs=1)
    app.button[0].click().run(timeout=60)
    assert not app.exception and not app.error
    assert app.metric[0].value == "112" and len(app.get("iframe")) == 2
    assert any("newest 1" in item.value for item in app.warning)
    replace_artifact(client, snapshot["run_id"], "forecast_mix.html", "not-html")
    app.button[0].click().run(timeout=60)
    assert not app.exception and app.error and not app.get("iframe")


def test_missing_forecast_dashboard_states_are_read_only(tmp_path):
    assert dashboard.load_forecast_dashboard(tmp_path).state == "no_store"
    store_client(tmp_path)
    assert dashboard.load_forecast_dashboard(tmp_path).state == "no_model"


def test_forecast_worker_health_is_separate_and_recovers(tmp_path, monkeypatch):
    states = []
    write = worker._write_status

    def save(workspace, state):
        write(workspace, state)
        states.append((state["status"], worker.monitoring_service_healthy(workspace, forecast=True)))
        assert not worker.monitoring_service_healthy(workspace)

    def operation(*args, **kwargs):
        if not states:
            raise OSError("transient forecast artifact failure")
        return {"status": "updated", "run_id": "forecast-monitor"}

    monkeypatch.setattr(worker, "_write_status", save)
    monkeypatch.setattr(worker, "monitor_forecasts", operation)
    assert worker.watch_monitoring(tmp_path, tmp_path, MODEL, interval_seconds=1,
                                   stop=StopAfter(2), forecast=True) == {"status": "stopped"}
    assert states == [("error", False), ("updated", True), ("stopped", False)]
    invalid = {"updated_at": worker.time.time(), "status": "updated"}
    (tmp_path / "forecast_monitoring_service.json").write_text(json.dumps(invalid))
    assert not worker.monitoring_service_healthy(tmp_path, forecast=True)


def test_forecast_commands_and_configuration(reference_pair, tmp_path, monkeypatch, capsys):
    assert cli.main(["export-forecast-reference", "--source", str(reference_pair["root"] / "training_source.csv"),
                     "--data", str(reference_pair["directory"]), "--workspace", str(reference_pair["workspace"]),
                     "--output", str(tmp_path / "reference")]) == 0
    assert json.loads(capsys.readouterr().out)["reference_rows"] == 358
    assert cli.main(["monitor-forecast", "--reference", str(tmp_path / "reference"),
                     "--workspace", str(reference_pair["workspace"])]) == 0
    assert json.loads(capsys.readouterr().out)["unique_rows"] == 0
    monkeypatch.setattr(cli, "watch_monitoring", lambda *a, **kw: {"status": "stopped"})
    assert cli.main(["watch-forecast-monitoring"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "stopped"
    assert cli.main(["monitor-forecast", "--max-runs", "0"]) == 2
    assert "Forecast monitoring failed" in capsys.readouterr().err
    with pytest.raises(DataValidationError, match="boolean"):
        monitor.monitor_forecasts(tmp_path, tmp_path, only_if_changed=1)
    with pytest.raises(DataValidationError, match="No forecast champion"):
        monitor.monitor_forecasts(tmp_path, tmp_path)
