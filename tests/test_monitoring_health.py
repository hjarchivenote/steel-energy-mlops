"""Shipped health probes stay independent of model and reporting dependencies."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest


@pytest.mark.parametrize("forecast", [False, True])
def test_compose_probe_starts_without_analytics_and_still_rejects_failed_workers(tmp_path, forecast):
    root = Path(__file__).resolve().parents[1]
    probes = [json.loads(line.split("test:", 1)[1].strip()) for line in (root / "compose.yaml").read_text().splitlines()
              if "test:" in line and "monitoring_service_healthy" in line]
    assert len(probes) == 2
    command = next(p[3] for p in probes if ("forecast=True" in p[3]) == forecast)
    assert "Path('/runtime/mlflow')" in command
    command = command.replace("Path('/runtime/mlflow')", "Path(sys.argv[1])")
    guard = """
import importlib.abc
import sys
class NoAnalytics(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'mlflow', 'evidently', 'sklearn', 'numpy', 'pandas', 'sqlalchemy', 'git'}:
            raise AssertionError('Health probe imported analytics dependency: ' + fullname)
sys.meta_path.insert(0, NoAnalytics())
"""
    environment = {**os.environ, "STEEL_ENERGY_MONITOR_INTERVAL_SECONDS": "5",
                   "PYTHONPATH": str(root / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")}
    state = {"updated_at": time.time(), "status": "updated", **({"kind": "forecast"} if forecast else {})}
    filename = "forecast_monitoring_service.json" if forecast else "monitoring_service.json"
    for status, expected in (("updated", 0), ("error", 1)):
        (tmp_path / filename).write_text(json.dumps({**state, "status": status}))
        result = subprocess.run([sys.executable, "-c", guard + command, str(tmp_path)], env=environment,
                                capture_output=True, text=True, timeout=5)
        assert result.returncode == expected, result.stdout + result.stderr
