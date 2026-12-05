import json
import subprocess

import pytest

from steel_energy_mlops import demo_monitoring as monitor
from steel_energy_mlops.data import DataValidationError
from tests.demo_helpers import installed_demo


def configure(tmp_path, monkeypatch):
    root = installed_demo(tmp_path)
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"kind": "historical_validation_replay", "source_commit": "a" * 40,
                                   "calendar_run_id": "c", "forecast_run_id": "f", "calendar_model_version": "1",
                                   "forecast_model_version": "2", "forecast_publication_run_id": "publication",
                                   "dashboard_url": "local"}))
    state = {"calendar": {"source_run_ids": ["c"], "model_version": "1", "performance_evaluated": False},
             "forecast": {"source_run_ids": ["f"], "model_version": "2", "publication_run_id": "publication",
                          "performance_evaluated": False}, "calendar_html": True,
             "forecast_reports": ["all_routes", "history_inputs"]}
    monkeypatch.setattr(monitor, "_command", lambda *a: ["docker", "compose", "-p", "fixture"])
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(state))

    monkeypatch.setattr(monitor.subprocess, "run", run)
    return root, receipt, state, calls


def test_waits_for_reports_containing_this_replay(tmp_path, monkeypatch):
    root, receipt, state, calls = configure(tmp_path, monkeypatch)
    assert monitor.wait_for_monitoring(root, receipt)["status"] == "ready"
    assert calls[0][-5:] == ["-T", "api", "python", "-c", monitor.SNAPSHOT]
    state["forecast"]["source_run_ids"] = ["old"]
    times = iter([0, 0, 2])
    monkeypatch.setattr(monitor.time, "monotonic", lambda: next(times))
    with pytest.raises(DataValidationError, match="not included"):
        monitor.wait_for_monitoring(root, receipt, 1)


def test_pending_reports_are_polled_then_returned(tmp_path, monkeypatch):
    root, receipt, state, _ = configure(tmp_path, monkeypatch)
    state["calendar_html"] = False

    def sleep(seconds):
        assert seconds > 0
        state["calendar_html"] = True

    monkeypatch.setattr(monitor.time, "sleep", sleep)
    assert monitor.wait_for_monitoring(root, receipt)["status"] == "ready"
    with pytest.raises(DataValidationError):
        monitor.wait_for_monitoring(root, receipt, 0)
    receipt.write_text('{"kind":"other"}')
    with pytest.raises(DataValidationError, match="different"):
        monitor.wait_for_monitoring(root, receipt)


def test_monitor_cli(tmp_path, monkeypatch, capsys):
    from steel_energy_mlops import demo_cli
    monkeypatch.setattr(demo_cli, "wait_for_monitoring", lambda *args: {"status": "ready"})
    assert demo_cli.main(["monitor", "--root", str(tmp_path), "--receipt", str(tmp_path / "r.json")]) == 0
    assert "ready" in capsys.readouterr().out
