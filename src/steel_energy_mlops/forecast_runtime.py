"""Transfer a verified fitted forecast pair between stores without fitting or rescoring."""

from datetime import datetime
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from typing import Any

from mlflow.artifacts import download_artifacts
from mlflow.sklearn import load_model
import numpy as np

from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops.features import calendar_features
from steel_energy_mlops.forecast_inputs import FORECAST_FEATURE_CONTRACT
from steel_energy_mlops.forecast_models import (
    DEFAULT_FORECAST_MODEL,
    forecast_digest as _digest,
    load_forecast_pair,
)
from steel_energy_mlops.forecast_models import publish_forecast_pair, require_forecast_bundle
from steel_energy_mlops.model_io import load_checked_model
from steel_energy_mlops.runtime import (
    artifact_hashes as _hashes,
    require_matching_data as _require_matching_data,
)
from steel_energy_mlops.tracking import DEFAULT_MODEL, champion_version, store_client, validate_model_name
from steel_energy_mlops.training_data import load_training_data


def _name(model_name: str) -> None:
    validate_model_name(model_name)
    if model_name == DEFAULT_MODEL:
        raise DataValidationError("Forecast restoration requires a separate model name from the calendar champion.")


def _seed(directory: Path, model_name: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    manifest = json.loads((directory / "manifest.json").read_text())
    if (not isinstance(manifest, dict) or type(manifest.get("format_version")) is not int
            or manifest.get("format_version") != 1
            or manifest.get("model_name") != model_name
            or any(not isinstance(manifest.get(key), str) for key in ("source_version", "source_run_id"))
            or re.fullmatch(r"[1-9][0-9]*", str(manifest.get("source_version"))) is None
            or re.fullmatch(r"[0-9a-f]{32}", str(manifest.get("source_run_id"))) is None):
        raise DataValidationError("Forecast seed has an incompatible identity or format.")
    expected = manifest.get("files_sha256")
    if not isinstance(expected, dict) or not expected or _hashes(directory / "payload") != expected:
        raise DataValidationError("Forecast seed files differ from the export checksums.")
    tags = manifest.get("source_tags")
    if (not isinstance(tags, dict) or tags.get("feature_contract") != FORECAST_FEATURE_CONTRACT
            or any(not isinstance(value, str) for value in tags.values())):
        raise DataValidationError("Forecast seed has incompatible source tags.")
    bundle = json.loads((directory / "payload/forecast_bundle.json").read_text())
    evidence = json.loads((directory / "payload/frozen_validation.json").read_text())
    models = require_forecast_bundle(bundle, evidence, tags)
    if models["history"] != manifest.get("source_model_uri") or models["history"] == models["calendar"]:
        raise DataValidationError("Forecast seed model references differ from the source registry.")
    return manifest, bundle, evidence


def export_forecast_pair(workspace: Path, output: Path,
                         model_name: str = DEFAULT_FORECAST_MODEL) -> dict[str, Any]:
    _name(model_name)
    if output.exists():
        raise DataValidationError("Forecast export output already exists; select a new directory.")
    _, _, metadata = load_forecast_pair(workspace, model_name)
    client = store_client(workspace)
    version = client.get_model_version(model_name, metadata["model_version"])
    run_id = metadata["publication_run_id"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".forecast-export-", dir=output.parent) as temporary:
        staging = Path(temporary) / "seed"
        payload = staging / "payload"
        payload.mkdir(parents=True)
        for name in ("forecast_bundle.json", "frozen_validation.json"):
            shutil.copyfile(client.download_artifacts(run_id, name), payload / name)
        bundle = json.loads((payload / "forecast_bundle.json").read_text())
        for role, uri in bundle["models"].items():
            downloaded = download_artifacts(uri, dst_path=str(Path(temporary) / role))
            shutil.copytree(downloaded, payload / role)
        manifest = {"format_version": 1, "model_name": model_name, "source_version": str(version.version),
                    "source_run_id": run_id, "source_model_uri": version.source,
                    "source_tags": dict(version.tags), "files_sha256": _hashes(payload)}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
        _seed(staging, model_name)
        staging.replace(output)
    return manifest


def initialize_forecast_runtime(
    directory: Path, workspace: Path, seed: Path, model_name: str = DEFAULT_FORECAST_MODEL, expected_rows: int = 5000,
) -> dict[str, Any]:
    """Retain a valid existing pair, or publish verified fitted pipelines with restoration provenance."""
    _name(model_name)
    data = load_training_data(directory)
    if data.manifest["source"].get("row_count") != expected_rows:
        raise DataValidationError("Forecast runtime source row count differs from the expected cohort.")
    if champion_version(store_client(workspace), model_name) is not None:
        _, _, metadata = load_forecast_pair(workspace, model_name)
        _require_matching_data(metadata, data)
        return {**metadata, "restored": False, "training_performed": False}
    manifest, bundle, evidence = _seed(seed, model_name)
    _require_matching_data(bundle, data)
    history = load_checked_model(load_model, str(seed / "payload/history"))
    calendar = load_checked_model(load_model, str(seed / "payload/calendar"))
    # Illustrative valid features check serialization parity; they are not an accuracy evaluation.
    example = np.asarray([calendar_features(datetime(2019, 1, 7, 10)) + (20., 2., 1., 80., 90., 15., 1.)])
    origin = {"model_version": manifest["source_version"], "publication_run_id": manifest["source_run_id"],
              "seed_sha256": _digest(manifest)}
    result = publish_forecast_pair(history, calendar, example, evidence, workspace, model_name,
                                   training_cutoff=bundle["train_last_timestamp"], restored_from=origin)
    return {**result, "restored": True, "training_performed": False, "restored_from": origin}


# Shared interfaces; retain the existing internal names for compatibility.
load_forecast_seed = _seed
