"""Read worker heartbeats without importing the analytics or model-serving stack."""

import json
from pathlib import Path
import time


def monitoring_service_healthy(workspace: Path, interval_seconds: int = 60, forecast: bool = False) -> bool:
    try:
        name = "forecast_monitoring_service.json" if forecast else "monitoring_service.json"
        state = json.loads((workspace / name).read_text(encoding="utf-8"))
        age = time.time() - state["updated_at"]
        return (type(state["updated_at"]) in (int, float) and 0 <= age <= max(180, interval_seconds * 3)
                and state["status"] in ("updated", "skipped_unchanged", "skipped_busy")
                and (not forecast or state.get("kind") == "forecast"))
    except (OSError, ValueError, KeyError, TypeError):
        return False
