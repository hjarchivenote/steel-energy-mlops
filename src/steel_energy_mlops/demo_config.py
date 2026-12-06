"""Validate installed bytes and isolate demo Compose configuration."""

import os
from pathlib import Path
from typing import Any

from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops.release_archive import (
    validate_release_manifest as _manifest,
    is_safe_archive_path as _safe,
    sha256_bytes as _sha,
)

PORTS = ("STEEL_ENERGY_API_PORT", "STEEL_ENERGY_MLFLOW_PORT", "STEEL_ENERGY_DASHBOARD_PORT")


def load_demo(root: Path) -> tuple[dict[str, Any], dict[str, str]]:
    root = root.resolve()
    manifest = _manifest((root / "release-manifest.json").read_bytes())
    if (manifest.get("kind") != "runnable_demo_not_moodle_submission"
            or manifest.get("project_name") != "steel-energy-demo-" + manifest["source_commit"][:7]):
        raise DataValidationError("This directory is not a revision-bound runnable demo.")
    for name, record in manifest["files"].items():
        if name != ".env" and not _safe(name):
            raise DataValidationError("The installed manifest contains an unsafe path.")
        path = root / name
        if path.resolve() != path.absolute() or not path.is_file():
            raise DataValidationError("An installed file is missing or linked outside its original location.")
        raw = path.read_bytes()
        if len(raw) != record["bytes"] or _sha(raw) != record["sha256"]:
            raise DataValidationError("Installed files changed; install a fresh copy before running the demo.")
    settings = dict(line.split("=", 1) for line in (root / ".env").read_text().splitlines() if line)
    expected = {"COMPOSE_PROJECT_NAME", *PORTS, "STEEL_ENERGY_MONITOR_INTERVAL_SECONDS"}
    if (set(settings) != expected or settings["COMPOSE_PROJECT_NAME"] != manifest["project_name"]
            or any(not settings[key].isdecimal() or not 1024 <= int(settings[key]) <= 65535 for key in PORTS)
            or len({settings[key] for key in PORTS}) != 3
            or not settings["STEEL_ENERGY_MONITOR_INTERVAL_SECONDS"].isdecimal()
            or not 1 <= int(settings["STEEL_ENERGY_MONITOR_INTERVAL_SECONDS"]) <= 3600):
        raise DataValidationError("The demo environment has invalid or conflicting settings.")
    return manifest, settings


def compose_environment(settings: dict[str, str]) -> dict[str, str]:
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(("COMPOSE_", "STEEL_ENERGY_"))}
    return {**environment, **settings}
