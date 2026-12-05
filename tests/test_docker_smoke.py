"""Exercise the shipped image and Compose stack with isolated, generated data and model state."""

import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4

import numpy as np
import pytest
from mlflow.sklearn import load_model

from steel_energy_mlops.data import ElectricalReadings, EnergyRecord
from steel_energy_mlops.features import calendar_features
from steel_energy_mlops.forecast_inputs import AvailableObservation
from steel_energy_mlops.forecast_monitoring import export_forecast_reference
from steel_energy_mlops.forecast_prediction import predict_forecast
from steel_energy_mlops.forecast_runtime import export_forecast_pair
from steel_energy_mlops.runtime import export_champion
from steel_energy_mlops.training import train_models
from tests.helpers import make_training_data
from tests.forecast_helpers import make_forecast_pair


def test_compose_build_restore_predict_and_train(tmp_path, pytestconfig, monkeypatch) -> None:
    if not pytestconfig.getoption("--run-docker"):
        pytest.skip("Run with --run-docker to build and check the Compose services.")
    for name in ("MLFLOW_RUN_ID", "MLFLOW_EXPERIMENT_ID", "MLFLOW_EXPERIMENT_NAME"):
        monkeypatch.delenv(name, raising=False)
    directory = make_training_data(tmp_path, record_count=5000)
    (directory / "test.csv").unlink()
    workspace = tmp_path / "tracking"
    assert train_models(directory, workspace, families=("ridge",))["promoted"]
    seeds = tmp_path / "seeds"
    export_champion(workspace, seeds / "champion")
    pair = make_forecast_pair(tmp_path / "forecast", record_count=5000)
    export_forecast_pair(pair["workspace"], seeds / "forecast")
    export_forecast_reference(tmp_path / "forecast/training_source.csv", pair["directory"],
                              pair["workspace"], seeds / "forecast-reference")
    observation = {"timestamp": "2019-01-07T09:30:00", "available_at": "2019-01-07T09:45:00", "usage_kwh": 20.,
                   "lagging_reactive_kvarh": 2., "leading_reactive_kvarh": 1.,
                   "lagging_power_factor_percent": 80., "leading_power_factor_percent": 90.}
    forecast_body = {"timestamps": ["2019-01-07T10:00:00", "2019-01-08T00:00:00"],
                     "observations": [observation]}
    reading = EnergyRecord(datetime(2019, 1, 7, 9, 30), 20., ElectricalReadings(2., 1., 80., 90.))
    readings = (AvailableObservation(reading, datetime(2019, 1, 7, 9, 45)),)
    forecast_times = tuple(datetime.fromisoformat(s) for s in forecast_body["timestamps"])
    forecast_expected = predict_forecast(forecast_times, readings, pair["workspace"])["predictions"]
    model = load_model(str(seeds / "champion/model"))
    stamps = [(datetime(2019, 1, 7, 10) + timedelta(minutes=15 * index)).isoformat() for index in range(100)]
    expected = model.predict(np.asarray([calendar_features(datetime.fromisoformat(stamp)) for stamp in stamps]))
    project = "steel-energy-smoke-" + uuid4().hex[:12]
    environment = {key: value for key, value in os.environ.items()
                   if key not in ("COMPOSE_FILE", "COMPOSE_PROJECT_NAME", "COMPOSE_PROFILES")}
    environment.update(STEEL_ENERGY_PREPARED_DATA=str(directory), STEEL_ENERGY_MODEL_SEEDS=str(seeds),
                       STEEL_ENERGY_API_PORT="0", STEEL_ENERGY_MLFLOW_PORT="0", STEEL_ENERGY_DASHBOARD_PORT="0",
                       STEEL_ENERGY_MONITOR_INTERVAL_SECONDS="2")

    def compose(*arguments, check=True):
        completed = subprocess.run(["docker", "compose", "-p", project, *arguments],
                                   cwd=Path(__file__).resolve().parents[1], env=environment,
                                   text=True, capture_output=True, timeout=600)
        if check:
            assert completed.returncode == 0, completed.stdout + completed.stderr
        return completed

    def request(url, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        with urlopen(Request(url, data=data, headers={"Content-Type": "application/json"}), timeout=20) as response:
            return response.status, json.load(response)

    def wait_for_job(admission):
        job = request(api + admission["status_url"])[1]
        deadline = time.monotonic() + 90
        while job["status"] == "running" and time.monotonic() < deadline:
            time.sleep(1)
            job = request(api + admission["status_url"])[1]
        assert job["status"] == "succeeded", job
        return job

    try:
        compose("up", "--build", "-d", "--wait", "--wait-timeout", "180")
        api = "http://" + compose("port", "api", "8000").stdout.strip()
        ui = "http://" + compose("port", "mlflow", "5000").stdout.strip()
        dashboard = "http://" + compose("port", "dashboard", "8501").stdout.strip()
        with urlopen(dashboard + "/_stcore/health", timeout=20) as response:
            assert response.status == 200
        assert request(api + "/health")[1]["status"] == "ok"
        ready = request(api + "/ready")[1]
        assert ready["model_version"] == "1" and ready["promotion_policy"] == "calendar-reference-v3"
        schema = request(api + "/openapi.json")[1]
        assert {"/forecast", "/forecast/ready"} <= set(schema["paths"])
        forecast_ready = request(api + "/forecast/ready")[1]
        assert forecast_ready["restored_from"]["publication_run_id"] == pair["published"]["run_id"]
        forecast = request(api + "/forecast", forecast_body)[1]
        assert [p["method"] for p in forecast["predictions"]] == ["history_forecast", "calendar_fallback"]
        np.testing.assert_allclose([p["usage_kwh"] for p in forecast["predictions"]],
                                   [p["usage_kwh"] for p in forecast_expected], rtol=0, atol=1e-8)
        forecast_stamps = [datetime(2019, 1, 7, 10) + timedelta(minutes=15 * i) for i in range(112)]
        forecast_batch = {"timestamps": [s.isoformat() for s in forecast_stamps],
                          "observations": [{**observation,
                                            "timestamp": (s - timedelta(minutes=30)).isoformat(),
                                            "available_at": (s - timedelta(minutes=15)).isoformat()}
                                           for s in forecast_stamps]}
        assert len(request(api + "/forecast", forecast_batch)[1]["predictions"]) == 112
        assert compose("exec", "-T", "api", "id", "-u").stdout.strip() == "10001"
        with urlopen(ui + "/health", timeout=20) as response:
            assert response.status == 200
        prediction = request(api + "/predict", {"timestamps": stamps})[1]
        np.testing.assert_allclose([point["usage_kwh"] for point in prediction["predictions"]], expected,
                                   rtol=0, atol=1e-8)
        artifact = ui + "/get-artifact?" + urlencode({"run_id": prediction["run_id"], "path": "response.json"})
        assert request(artifact)[1] == prediction
        read_snapshot = (
            "import json; from pathlib import Path; from steel_energy_mlops.dashboard import load_dashboard; "
            "v=load_dashboard(Path('/runtime/mlflow'),'steel-energy-calendar'); print(json.dumps(v.summary))"
        )
        deadline = time.monotonic() + 90
        monitored = json.loads(compose("exec", "-T", "api", "python", "-c", read_snapshot).stdout)
        while (monitored is None or monitored["unique_rows"] != 100) and time.monotonic() < deadline:
            time.sleep(2)
            monitored = json.loads(compose("exec", "-T", "api", "python", "-c", read_snapshot).stdout)
        assert monitored is not None, "Automatic monitoring did not publish a completed snapshot."
        assert monitored["unique_rows"] == 100 and monitored["html_artifact"]
        assert monitored["status"] in ("distribution_changed", "no_drift_detected")
        report_url = ui + "/get-artifact?" + urlencode({"run_id": monitored["run_id"], "path": "drift_report.html"})
        with urlopen(report_url, timeout=20) as response:
            assert response.status == 200 and b"<html" in response.read().lower()
        read_forecast = (
            "import json; from pathlib import Path; "
            "from steel_energy_mlops.forecast_dashboard import load_forecast_dashboard; "
            "print(json.dumps(load_forecast_dashboard(Path('/runtime/mlflow')).summary))"
        )
        deadline = time.monotonic() + 120
        forecast_monitor = None
        while time.monotonic() < deadline:
            forecast_monitor = json.loads(compose("exec", "-T", "api", "python", "-c", read_forecast).stdout)
            if forecast_monitor is not None and forecast_monitor["unique_rows"] == 112:
                break
            time.sleep(2)
        assert forecast_monitor is not None and forecast_monitor["unique_rows"] == 112
        assert forecast_monitor["history_rows"] == 111 and forecast_monitor["fallback_rows"] == 1
        assert forecast_monitor["performance_evaluated"] is False
        for filename in ("forecast_mix.html", "history_inputs.html"):
            report_url = ui + "/get-artifact?" + urlencode({"run_id": forecast_monitor["run_id"], "path": filename})
            with urlopen(report_url, timeout=20) as response:
                assert response.status == 200 and b"<html" in response.read().lower()
        dashboard_check = """
import errno
import os
from pathlib import Path
from streamlit.testing.v1 import AppTest
assert os.getuid() == 10001
app = AppTest.from_file('/app/dashboard/app.py').run(timeout=60)
assert not app.exception, app.exception
assert not app.error, app.error
assert app.metric[0].value == '100'
assert len(app.get('iframe')) == 1
app.selectbox[0].select('15-minute forecast').run(timeout=60)
assert not app.exception and not app.error, (app.exception, app.error)
assert app.metric[0].value == '112' and len(app.get('iframe')) == 2
try:
    Path('/runtime/dashboard-write-probe').touch()
except OSError as error:
    assert error.errno == errno.EROFS
else:
    raise AssertionError('Dashboard runtime volume must be read-only.')
"""
        compose("exec", "-T", "dashboard", "python", "-c", dashboard_check)
        status, admission = request(api + "/train", {"families": ["ridge"]})
        assert status == 202
        job = wait_for_job(admission)
        assert job["result"]["test_evaluated"] is False and job["result"]["promoted"] is False
        # Reproduce a legacy record left running with a live, unrelated PID after API loss.
        orphan_id = uuid4().hex
        seed_orphan = (
            "import json; from pathlib import Path; "
            f"p=Path('/runtime/mlflow/training_jobs/{job['job_id']}/job.json'); "
            f"d=p.parent.parent/'{orphan_id}'; d.mkdir(); "
            "r=json.loads(p.read_text()); "
            f"r.update(job_id='{orphan_id}',status='running',pid=1,result=None,error=None); "
            "r.pop('process_started_at',None); (d/'job.json').write_text(json.dumps(r)); "
            "(d/'result.json').write_bytes((p.parent/'result.json').read_bytes())"
        )
        compose("exec", "-T", "api", "python", "-c", seed_orphan)
        shutil.rmtree(seeds / "forecast")  # A restored pair survives without its original mounted export.
        compose("restart", "api", "monitor", "monitor-forecast")
        compose("up", "-d", "--wait", "--wait-timeout", "180")
        api = "http://" + compose("port", "api", "8000").stdout.strip()
        forecast_again = request(api + "/forecast/ready")[1]
        assert forecast_again["publication_run_id"] == forecast_ready["publication_run_id"]
        assert forecast_again["model_version"] == forecast_ready["model_version"]
        recovered = request(api + f"/train/{orphan_id}")[1]
        assert recovered["status"] == "succeeded" and recovered["result"] == job["result"]
        worker_state = json.loads(compose("exec", "-T", "monitor", "cat",
                                          "/runtime/mlflow/monitoring_service.json").stdout)
        assert worker_state["status"] == "skipped_unchanged" and worker_state["monitor_run_id"] == monitored["run_id"]
        forecast_worker = json.loads(compose("exec", "-T", "monitor-forecast", "cat",
                                             "/runtime/mlflow/forecast_monitoring_service.json").stdout)
        assert forecast_worker["kind"] == "forecast" and forecast_worker["status"] == "skipped_unchanged"
        assert forecast_worker["monitor_run_id"] == forecast_monitor["run_id"]
        status, retry = request(api + "/train", {"families": ["ridge"]})
        assert status == 202 and retry["job_id"] != job["job_id"]
        assert wait_for_job(retry)["result"]["promoted"] is False
        assert request(api + "/ready")[1]["model_version"] == ready["model_version"]
    finally:
        logs = compose("logs", "--no-color", "--tail", "100", check=False)
        print(logs.stdout, logs.stderr)
        cleanup = compose("down", "--volumes", "--rmi", "all", check=False)
        assert cleanup.returncode == 0, cleanup.stdout + cleanup.stderr
