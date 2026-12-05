import io
import json

import pytest

from steel_energy_mlops import demo_http as http
from steel_energy_mlops.data import DataValidationError
from tests.demo_helpers import installed_demo


def ready_fixture(tmp_path):
    root = installed_demo(tmp_path)
    path = root / "release-manifest.json"
    manifest = json.loads(path.read_text())
    manifest.update(forecast_source_run_id="source", forecast_seed_sha256="seed",
                    data_splits={"train": {"sha256": "train"}, "validation": {"sha256": "validation"}})
    path.write_text(json.dumps(manifest))
    calendar = {"status": "ready", "unit": "kWh", "model_version": "2"}
    forecast = {"status": "ready", "unit": "kWh", "availability_is_assumed": True,
                "train_sha256": "train", "validation_sha256": "validation", "model_version": "1",
                "restored_from": {"publication_run_id": "source", "seed_sha256": "seed"}}
    return root, calendar, forecast


def test_readiness_is_pinned_to_exported_source_not_container_version(tmp_path, monkeypatch):
    root, calendar, forecast = ready_fixture(tmp_path)
    monkeypatch.setattr(http, "local_json", lambda url: forecast if "/forecast/" in url else calendar)
    assert http.readiness(root)["forecast"]["model_version"] == "1"
    forecast["restored_from"]["seed_sha256"] = "other"
    with pytest.raises(DataValidationError, match="identity"):
        http.readiness(root)


def test_json_client_bounds_responses_and_cannot_train(monkeypatch):
    calls = []

    def open_request(request, timeout):
        calls.append((request, timeout))
        return io.BytesIO(b'{"status":"ready"}')

    monkeypatch.setattr(http, "_open_local", open_request)
    assert http.local_json("http://127.0.0.1:18010/ready")["status"] == "ready"
    assert http.local_json("http://127.0.0.1:18010/predict", {"timestamps": []})["status"] == "ready"
    assert calls[-1][0].get_method() == "POST"
    assert calls[-1][1] == 60
    for url in ("http://127.0.0.1:18010/train", "http://remote.test/ready", "https://127.0.0.1/ready",
                "http://user@127.0.0.1/ready", "http://127.0.0.1/ready?x=y"):
        with pytest.raises(DataValidationError):
            http.local_json(url)
    monkeypatch.setattr(http, "MAX_RESPONSE_BYTES", 2)
    with pytest.raises(DataValidationError, match="limit"):
        http.local_json("http://127.0.0.1/ready")
    monkeypatch.setattr(http, "MAX_RESPONSE_BYTES", 100)
    monkeypatch.setattr(http, "_open_local", lambda *a, **k: io.BytesIO(b"[]"))
    with pytest.raises(DataValidationError, match="object"):
        http.local_json("http://127.0.0.1/ready")


def test_ready_cli(tmp_path, monkeypatch, capsys):
    from steel_energy_mlops import demo_cli
    monkeypatch.setattr(demo_cli, "readiness", lambda root: {"source_commit": "fixture"})
    assert demo_cli.main(["ready", "--root", str(tmp_path)]) == 0
    assert "fixture" in capsys.readouterr().out


def test_local_api_cannot_redirect_prediction_requests(monkeypatch):
    from urllib.request import Request
    request = Request("http://127.0.0.1:18010/forecast", data=b"private fixture")
    with pytest.raises(DataValidationError, match="redirect"):
        http._NoRedirect().redirect_request(request, None, 302, "Found", {}, "https://remote.test/")
    calls = []

    class Opener:
        def open(self, request, timeout):
            calls.append((request, timeout))
            return io.BytesIO(b"{}")

    monkeypatch.setattr(http, "build_opener", lambda handler: Opener())
    assert http._open_local(request, 60).read() == b"{}"
    assert calls == [(request, 60)]
