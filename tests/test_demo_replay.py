import json

import pytest

from steel_energy_mlops import demo_replay
from steel_energy_mlops.data import DataValidationError


def configure(monkeypatch):
    ready = {"model_version": "1", "publication_run_id": "publication"}
    status = {"calendar": ready, "forecast": ready, "source_commit": "a" * 40,
              "api_url": "http://127.0.0.1:18010", "dashboard_url": "http://127.0.0.1:18511"}
    request = {"timestamps": ["2018-01-02T00:00:00"]}
    response = {**ready, "unit": "kWh", "run_id": "run", "request_id": "request",
                "predictions": [{"timestamp": request["timestamps"][0], "usage_kwh": 12.0,
                                 "method": "calendar_fallback"}]}
    monkeypatch.setattr(demo_replay, "readiness", lambda root: status)
    monkeypatch.setattr(demo_replay, "validation_requests", lambda root: (request, request))
    calls = []

    def post(url, payload):
        calls.append(url)
        assert payload == request
        return response

    monkeypatch.setattr(demo_replay, "local_json", post)
    return ready, request, response, calls


def test_replay_retains_request_receipts_without_training_or_accuracy_claims(tmp_path, monkeypatch):
    _, _, _, calls = configure(monkeypatch)
    result = demo_replay.replay(tmp_path)
    assert [url.rsplit("/", 1)[1] for url in calls] == ["predict", "forecast"]
    assert result["accuracy_evaluated"] is False and result["models_retrained"] is False
    assert result["final_test_evaluated"] is False
    assert result["routing_counts"] == {"calendar_fallback": 1}
    saved = list((tmp_path / "artifacts/demo-replays").glob("*.json"))
    assert len(saved) == 1
    assert json.loads(saved[0].read_text())["kind"] == "historical_validation_replay"


@pytest.mark.parametrize("change", [{"model_version": "other"}, {"unit": "MW"}, {"predictions": []},
                                    {"publication_run_id": "other"}])
def test_replay_rejects_changed_or_incomplete_responses(tmp_path, monkeypatch, change):
    ready, request, response, _ = configure(monkeypatch)
    with pytest.raises(DataValidationError):
        demo_replay._check({**response, **change}, request, ready, True)


@pytest.mark.parametrize("change", [{"timestamp": "2018-01-02T00:15:00"}, {"usage_kwh": -1},
                                    {"usage_kwh": float("nan")}, {"method": "unknown"}])
def test_replay_rejects_invalid_prediction_rows(monkeypatch, change):
    ready, request, response, _ = configure(monkeypatch)
    response["predictions"][0].update(change)
    with pytest.raises(DataValidationError):
        demo_replay._check(response, request, ready, True)


def test_replay_cli(tmp_path, monkeypatch, capsys):
    from steel_energy_mlops import demo_cli
    monkeypatch.setattr(demo_cli, "replay", lambda root: {"accuracy_evaluated": False})
    assert demo_cli.main(["replay", "--root", str(tmp_path)]) == 0
    assert "false" in capsys.readouterr().out
