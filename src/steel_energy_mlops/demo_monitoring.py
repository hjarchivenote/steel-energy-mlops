"""Wait for saved monitoring snapshots that include a particular replay's runs."""

import json
from pathlib import Path
import subprocess
import time
from typing import Any

from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops.demo_compose import (
    compose_command as _command,
)
from steel_energy_mlops.demo_config import compose_environment, load_demo

SNAPSHOT = """
import json
from pathlib import Path
from steel_energy_mlops.dashboard import load_dashboard
from steel_energy_mlops.forecast_dashboard import load_forecast_dashboard
w = Path('/runtime/mlflow')
a = load_dashboard(w, 'steel-energy-calendar')
b = load_forecast_dashboard(w)
print(json.dumps({'calendar': a.summary, 'forecast': b.summary,
                  'calendar_html': bool(a.report_html), 'forecast_reports': sorted((b.reports or {}).keys())}))
"""


def wait_for_monitoring(root: Path, receipt: Path, timeout: int = 180) -> dict[str, Any]:
    if type(timeout) is not int or not 1 <= timeout <= 600:
        raise DataValidationError("Monitoring timeout must be between 1 and 600 seconds.")
    manifest, settings = load_demo(root)
    replay = json.loads(receipt.read_text())
    if replay.get("source_commit") != manifest["source_commit"] or replay.get("kind") != "historical_validation_replay":
        raise DataValidationError("The replay receipt belongs to a different source revision.")
    deadline = time.monotonic() + timeout
    while True:
        result = subprocess.run(_command(root, settings) + ["exec", "-T", "api", "python", "-c", SNAPSHOT],
                                cwd=root, env=compose_environment(settings), capture_output=True, text=True,
                                timeout=max(1, min(30, deadline - time.monotonic())), check=True)
        state = json.loads(result.stdout)
        calendar, forecast = state.get("calendar"), state.get("forecast")
        if (calendar and forecast and replay["calendar_run_id"] in calendar.get("source_run_ids", [])
                and replay["forecast_run_id"] in forecast.get("source_run_ids", [])
                and calendar.get("model_version") == replay["calendar_model_version"]
                and forecast.get("model_version") == replay["forecast_model_version"]
                and forecast.get("publication_run_id") == replay["forecast_publication_run_id"]
                and calendar.get("performance_evaluated") is False and forecast.get("performance_evaluated") is False
                and state.get("calendar_html") is True
                and state.get("forecast_reports") == ["all_routes", "history_inputs"]):
            return {"status": "ready", "calendar": calendar, "forecast": forecast,
                    "accuracy_evaluated": False, "dashboard_url": replay["dashboard_url"]}
        if time.monotonic() >= deadline:
            raise DataValidationError("Monitoring has not included this replay yet; inspect demo status and retry.")
        time.sleep(min(3, max(0, deadline - time.monotonic())))
