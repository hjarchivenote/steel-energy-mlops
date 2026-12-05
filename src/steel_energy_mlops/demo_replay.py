"""Replay validation requests and retain receipts without refitting or scoring."""

from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any
from uuid import uuid4

from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops.demo_http import local_json, readiness
from steel_energy_mlops.demo_inputs import validation_requests


def _check(response: dict[str, Any], request: dict[str, Any], ready: dict[str, Any], forecast: bool) -> None:
    predictions = response.get("predictions", [])
    if (response.get("model_version") != ready["model_version"] or response.get("unit") != "kWh"
            or not response.get("run_id") or not response.get("request_id")
            or len(predictions) != len(request["timestamps"])
            or (forecast and response.get("publication_run_id") != ready["publication_run_id"])):
        raise DataValidationError("The replay response changed model identity or omitted requested predictions.")
    for row, timestamp in zip(predictions, request["timestamps"], strict=True):
        if (datetime.fromisoformat(row["timestamp"]) != datetime.fromisoformat(timestamp)
                or type(row.get("usage_kwh")) not in (int, float) or not math.isfinite(row["usage_kwh"])
                or row["usage_kwh"] < 0
                or (forecast and row.get("method") not in ("history_forecast", "calendar_fallback"))):
            raise DataValidationError("The replay response contains an invalid prediction.")


def replay(root: Path) -> dict[str, Any]:
    status = readiness(root)
    calendar_request, forecast_request = validation_requests(root)
    calendar = local_json(status["api_url"] + "/predict", calendar_request)
    _check(calendar, calendar_request, status["calendar"], False)
    forecast = local_json(status["api_url"] + "/forecast", forecast_request)
    _check(forecast, forecast_request, status["forecast"], True)
    counts = dict(Counter(point["method"] for point in forecast["predictions"]))
    receipt = {"kind": "historical_validation_replay", "source_commit": status["source_commit"],
               "calendar_run_id": calendar["run_id"], "forecast_run_id": forecast["run_id"],
               "calendar_model_version": calendar["model_version"], "forecast_model_version": forecast["model_version"],
               "forecast_publication_run_id": forecast["publication_run_id"], "routing_counts": counts,
               "calendar_rows": len(calendar_request["timestamps"]),
               "forecast_rows": len(forecast_request["timestamps"]),
               "accuracy_evaluated": False, "final_test_evaluated": False, "models_retrained": False,
               "availability_is_assumed": True, "dashboard_url": status["dashboard_url"]}
    target = root / "artifacts/demo-replays" / (uuid4().hex + ".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return {**receipt, "receipt": str(target.resolve())}
