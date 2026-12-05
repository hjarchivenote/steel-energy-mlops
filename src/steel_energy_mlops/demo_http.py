"""Bounded local API reads and exported forecast identity checks."""

import json
from pathlib import Path
from typing import Any, NoReturn
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, Request

from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops.demo_config import load_demo

MAX_RESPONSE_BYTES = 8 * 1024 * 1024


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req: Request, fp: Any, code: int, msg: str,
                         headers: Any, newurl: str) -> NoReturn:
        raise DataValidationError("The local demo API must not redirect requests.")


def _open_local(request: Request, timeout: int) -> Any:
    return build_opener(_NoRedirect()).open(request, timeout=timeout)


def local_json(url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    parts = urlsplit(url)
    allowed = ("/ready", "/forecast/ready") if payload is None else ("/predict", "/forecast")
    if (parts.scheme != "http" or parts.hostname != "127.0.0.1" or parts.path not in allowed
            or parts.username is not None or parts.query or parts.fragment):
        raise DataValidationError("Demo requests must use an allowed local prediction/readiness endpoint.")
    raw = None if payload is None else json.dumps(payload, allow_nan=False).encode()
    request = Request(url, data=raw, headers={"Content-Type": "application/json"})
    with _open_local(request, timeout=60) as response:
        body = response.read(MAX_RESPONSE_BYTES + 1)
    if len(body) > MAX_RESPONSE_BYTES:
        raise DataValidationError("The local API response exceeds the demo response limit.")
    value = json.loads(body)
    if not isinstance(value, dict):
        raise DataValidationError("The local API response must be a JSON object.")
    return value


def readiness(root: Path) -> dict[str, Any]:
    manifest, settings = load_demo(root)
    base = "http://127.0.0.1:" + settings["STEEL_ENERGY_API_PORT"]
    calendar = local_json(base + "/ready")
    forecast = local_json(base + "/forecast/ready")
    origin = forecast.get("restored_from")
    origin = origin if isinstance(origin, dict) else {}
    if (calendar.get("status") != "ready" or calendar.get("unit") != "kWh"
            or not calendar.get("model_version") or forecast.get("status") != "ready"
            or forecast.get("unit") != "kWh" or forecast.get("availability_is_assumed") is not True
            or origin.get("publication_run_id") != manifest["forecast_source_run_id"]
            or origin.get("seed_sha256") != manifest["forecast_seed_sha256"]
            or forecast.get("train_sha256") != manifest["data_splits"]["train"]["sha256"]
            or forecast.get("validation_sha256") != manifest["data_splits"]["validation"]["sha256"]):
        raise DataValidationError("The running API does not match this demo's exported forecast identity.")
    return {"source_commit": manifest["source_commit"], "calendar": calendar, "forecast": forecast,
            "api_url": base, "mlflow_url": "http://127.0.0.1:" + settings["STEEL_ENERGY_MLFLOW_PORT"],
            "dashboard_url": "http://127.0.0.1:" + settings["STEEL_ENERGY_DASHBOARD_PORT"]}
