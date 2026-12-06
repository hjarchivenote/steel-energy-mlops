"""Monitor logged forecast inputs and fallback routes against a portable training-only reference."""

from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta, timezone
import hashlib
from importlib.metadata import version as package_version
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Any, TypedDict, cast

from filelock import FileLock, Timeout
import mlflow
from mlflow import MlflowClient
from mlflow.entities import Run
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from steel_energy_mlops.data import DataValidationError, ElectricalReadings, EnergyRecord
from steel_energy_mlops.features import FEATURE_NAMES, calendar_features
from steel_energy_mlops.forecast_context import context_observations
from steel_energy_mlops.forecast_inputs import AvailableObservation, FORECAST_FEATURE_NAMES
from steel_energy_mlops.forecast_models import DEFAULT_FORECAST_MODEL, forecast_metadata, load_forecast_pair
from steel_energy_mlops.forecast_routing import ForecastRoute, build_forecast_routes
from steel_energy_mlops.monitoring import MINIMUM_ROWS, DRIFT_THRESHOLD, REPORT_DECIMAL_PLACES
from steel_energy_mlops.monitoring import (
    build_drift_report as _drift_report,
    monitor_refresh_decision as _refresh_decision,
    validate_monitor_options,
)
from steel_energy_mlops.tracking import DEFAULT_WORKSPACE, champion_version, open_store, store_client
from steel_energy_mlops.training_data import load_training_partition

POLICY = "forecast-input-distributions-v1"
EXPERIMENT = "steel-energy-forecast-monitoring"
OPERATION = "forecast_distribution_monitoring"
REASONS = ("history_ready", "midnight_target", "missing_history", "stale_history")
ALL_COLUMNS = (*FEATURE_NAMES, "prediction_kwh", "routing_reason")
HISTORY_COLUMNS = (*FORECAST_FEATURE_NAMES[7:-1], "prediction_kwh")
FRAME_COLUMNS = ("timestamp", *FORECAST_FEATURE_NAMES, "prediction_kwh", "routing_reason")
INTERPRETATION = (
    "Logged forecast requests only. The all-route report describes calendar inputs, predictions and fallback mix. "
    "The history report describes only readings actually used by the history model. Missing or stale history uses "
    "the calendar fallback; midnight fallback is intentional. Reference inputs come only from the training period. "
    "Arrival times remain assumed. Observed target consumption is unavailable: accuracy, energy savings and "
    "statistical significance are not assessed. Drift requests investigation and never triggers training or promotion."
)


class _ModelOrigin(TypedDict):
    model_version: str
    publication_run_id: str


def _frame(routes: Sequence[ForecastRoute], predictions: Iterable[float]) -> pd.DataFrame:
    rows = []
    for route, prediction in zip(routes, predictions, strict=True):
        features = (route.history.values if route.history is not None
                    else (*route.calendar_values, *([np.nan] * 6), 0.))
        rows.append({"timestamp": route.target_timestamp.isoformat(),
                     **dict(zip(FORECAST_FEATURE_NAMES, features, strict=True)),
                     "prediction_kwh": float(prediction), "routing_reason": route.reason})
    return pd.DataFrame(rows, columns=pd.Index(FRAME_COLUMNS))


def _check_frame(frame: pd.DataFrame) -> None:
    if list(frame.columns) != list(FRAME_COLUMNS) or frame.empty:
        raise DataValidationError("Forecast reference has an incompatible schema or is empty.")
    if not all(isinstance(value, str) for value in frame["timestamp"]):
        raise DataValidationError("Forecast reference timestamps must be ISO strings.")
    stamps = tuple(datetime.fromisoformat(value) for value in frame["timestamp"])
    if (any(s.tzinfo is not None or s.minute % 15 or s.second or s.microsecond for s in stamps)
            or len(set(stamps)) != len(stamps) or tuple(sorted(stamps)) != stamps):
        raise DataValidationError("Forecast reference timestamps must be unique, sorted and on the naive grid.")
    calendar = frame[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    if not np.allclose(calendar, np.asarray([calendar_features(s) for s in stamps]), rtol=0, atol=1e-12):
        raise DataValidationError("Forecast reference calendar values differ from timestamps.")
    prediction = frame["prediction_kwh"].to_numpy(dtype=np.float64)
    reason = frame["routing_reason"]
    history = reason == "history_ready"
    if (not bool(reason.isin(REASONS).all()) or not np.isfinite(prediction).all() or np.any(prediction < 0)
            or not np.array_equal(frame["history_available"].to_numpy(), history.to_numpy(dtype=float))):
        raise DataValidationError("Forecast reference predictions or routing flags are invalid.")
    values = frame.loc[history, list(FORECAST_FEATURE_NAMES[7:-1])].to_numpy(dtype=np.float64)
    fallback = frame.loc[~history, list(FORECAST_FEATURE_NAMES[7:-1])].to_numpy(dtype=np.float64)
    if (not np.isfinite(values).all() or np.any(values < 0) or np.any(values[:, 3:5] > 100)
            or np.any(values[:, -1] < 15) or np.any(values[:, -1] > 30) or not np.isnan(fallback).all()):
        raise DataValidationError("Forecast reference historical fields are invalid or filled into fallback rows.")


def export_forecast_reference(
    source: Path, directory: Path, workspace: Path, output: Path,
    model_name: str = DEFAULT_FORECAST_MODEL,
) -> dict[str, Any]:
    if output.exists():
        raise DataValidationError("Forecast reference output already exists; choose a new directory.")
    history, calendar, metadata = load_forecast_pair(workspace, model_name)
    train = load_training_partition(directory)  # Validation and final test CSVs are never opened.
    preparation = json.loads((directory / "manifest.json").read_text())
    if (metadata["train_sha256"] != train.sha256
            or metadata["train_last_timestamp"] != train.timestamps[-1].isoformat()
            or metadata["validation_sha256"] != preparation["splits"]["validation"]["sha256"]):
        raise DataValidationError("Forecast reference must use the pinned model's training provenance.")
    client = store_client(workspace)
    # load_forecast_pair has validated the publication and its restoration provenance.
    publication_run_id = cast(str, metadata["publication_run_id"])
    evidence = json.loads(Path(client.download_artifacts(publication_run_id, "frozen_validation.json"))
                          .read_text())
    context_hash = evidence["plan"]["context_source_sha256"]
    observations = context_observations(source, (train,), context_hash)
    routes = build_forecast_routes(train.timestamps, observations)
    predictions = np.empty(len(routes))
    with threadpool_limits(limits=1):
        for use_history, model in ((True, history), (False, calendar)):
            indices = [i for i, row in enumerate(routes) if (row.history is not None) == use_history]
            if indices:
                selected = [routes[i] for i in indices]
                features = np.asarray([r.history.values if r.history is not None else r.calendar_values
                                       for r in selected])
                predictions[indices] = np.maximum(model.predict(features), 0.)
    frame = _frame(routes, predictions)
    _check_frame(frame)
    origin = cast(_ModelOrigin, metadata.get("restored_from") or {
        "model_version": metadata["model_version"], "publication_run_id": publication_run_id,
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".forecast-reference-", dir=output.parent) as temporary:
        staging = Path(temporary) / "reference"
        staging.mkdir()
        csv = staging / "reference.csv"
        frame.to_csv(csv, index=False)
        manifest = {"format_version": 1, "policy": POLICY, "model_name": model_name,
                    "source_model_version": origin["model_version"],
                    "source_publication_run_id": origin["publication_run_id"],
                    "evidence_run_id": metadata["evidence_run_id"], "train_sha256": train.sha256,
                    "train_last_timestamp": metadata["train_last_timestamp"],
                    "context_source_sha256": context_hash, "csv_sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
                    "reference_rows": len(frame), "history_rows": int((frame.routing_reason == "history_ready").sum()),
                    "availability_is_assumed": True, "performance_evaluated": False, "test_evaluated": False,
                    "training_performed": False}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
        staging.replace(output)
    return manifest


def _reference(directory: Path, metadata: dict[str, Any], context_hash: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    manifest = json.loads((directory / "manifest.json").read_text())
    origin = metadata.get("restored_from") or {"model_version": metadata["model_version"],
                                               "publication_run_id": metadata["publication_run_id"]}
    if (not isinstance(manifest, dict) or type(manifest.get("format_version")) is not int
            or manifest["format_version"] != 1 or manifest.get("policy") != POLICY
            or manifest.get("model_name") != metadata["model_name"]
            or manifest.get("source_model_version") != origin["model_version"]
            or manifest.get("source_publication_run_id") != origin["publication_run_id"]
            or manifest.get("evidence_run_id") != metadata["evidence_run_id"]
            or manifest.get("train_sha256") != metadata["train_sha256"]
            or manifest.get("train_last_timestamp") != metadata["train_last_timestamp"]
            or manifest.get("context_source_sha256") != context_hash
            or manifest.get("availability_is_assumed") is not True
            or any(manifest.get(k) is not False
                   for k in ("performance_evaluated", "test_evaluated", "training_performed"))):
        raise DataValidationError("Forecast monitoring reference has incompatible model or training provenance.")
    raw = (directory / "reference.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest.get("csv_sha256"):
        raise DataValidationError("Forecast monitoring reference checksum differs from its manifest.")
    frame = pd.read_csv(directory / "reference.csv", dtype={"timestamp": str})
    _check_frame(frame)
    if (manifest.get("reference_rows") != len(frame) or frame.timestamp.iloc[-1] != metadata["train_last_timestamp"]
            or manifest.get("history_rows") != int((frame.routing_reason == "history_ready").sum())):
        raise DataValidationError("Forecast monitoring reference counts or cutoff differ from its manifest.")
    return frame, manifest


def _logged_forecasts(client: MlflowClient, run: Run, metadata: dict[str, Any]) -> pd.DataFrame:
    try:
        def read(name: str) -> dict[str, Any]:
            return json.loads(Path(client.download_artifacts(run.info.run_id, name)).read_text())
        request, inputs, response = read("request.json"), read("inputs.json"), read("response.json")
        stamps = tuple(datetime.fromisoformat(s) for s in request["timestamps"])
        observations = []
        for row in request["observations"]:
            electrical = ElectricalReadings(**row["electrical"])
            if any(type(v) not in (int, float) for v in (row["usage_kwh"], *vars(electrical).values())):
                raise ValueError("Historical values must be numbers.")
            observations.append(AvailableObservation(
                EnergyRecord(datetime.fromisoformat(row["timestamp"]), row["usage_kwh"], electrical),
                datetime.fromisoformat(row["available_at"])))
        if not 1 <= len(stamps) <= 1000 or len(observations) > 10000:
            raise ValueError("Unbounded forecast artifact.")
        routes = build_forecast_routes(stamps, tuple(observations))
        keys = ("model_name", "model_version", "publication_run_id", "evidence_run_id", "feature_contract",
                "routing_policy", "publication_policy", "train_last_timestamp", "availability_is_assumed",
                "forecast_horizon_minutes", "minimum_history_delay_minutes", "maximum_history_age_at_origin_minutes")
        if (any(response[k] != metadata[k] for k in keys) or response["run_id"] != run.info.run_id
                or response["availability_is_assumed"] is not True
                or response.get("restored_from") != metadata.get("restored_from")
                or any(k in response and response[k] != metadata[k] for k in ("train_sha256", "validation_sha256"))
                or request["request_id"] != response["request_id"]
                or run.data.tags.get("http_request_id") != (response["request_id"] or "unavailable")
                or len(inputs["rows"]) != len(routes) or len(response["predictions"]) != len(routes)):
            raise ValueError("Inconsistent forecast identity or row counts.")
        predictions = []
        for route, logged, predicted in zip(routes, inputs["rows"], response["predictions"], strict=True):
            expected = route.history.values if route.history is not None else route.calendar_values
            source = route.history
            source_stamp = None if source is None else source.source_timestamp
            source_arrival = None if source is None else source.source_available_at
            expected_arrival = None if source_arrival is None else source_arrival.isoformat()
            if (route.forecast_origin < datetime.fromisoformat(metadata["train_last_timestamp"]) + timedelta(minutes=15)
                    or logged["timestamp"] != route.target_timestamp.isoformat()
                    or predicted["timestamp"] != logged["timestamp"]
                    or logged["method"] != route.method or predicted["method"] != route.method
                    or logged["reason"] != route.reason or predicted["reason"] != route.reason
                    or predicted["forecast_origin"] != route.forecast_origin.isoformat()
                    or predicted["source_timestamp"] != (None if source_stamp is None else source_stamp.isoformat())
                    or predicted["source_available_at"] != expected_arrival
                    or predicted["history_age_minutes"] != (None if source is None else source.values[-2])
                    or len(logged["features"]) != len(expected)
                    or not np.allclose(logged["features"], expected, rtol=0, atol=1e-12)
                    or type(predicted["usage_kwh"]) not in (int, float)
                    or not np.isfinite(predicted["usage_kwh"]) or predicted["usage_kwh"] < 0):
                raise ValueError("Forecast artifacts disagree with causal routing.")
            predictions.append(predicted["usage_kwh"])
        return _frame(routes, predictions)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise DataValidationError("Logged forecast artifacts are invalid or incompatible.") from exc


def _section(
    current: pd.DataFrame, reference: pd.DataFrame, columns: tuple[str, ...], categorical: tuple[str, ...],
    filename: str, run_id: str,
) -> dict[str, Any]:
    section = {"current_rows": len(current), "reference_rows": len(reference), "status": "insufficient_data",
               "column_scores": {}, "drifted_columns": [], "html_artifact": None, "methods": {}}
    if min(len(current), len(reference)) < MINIMUM_ROWS:
        return section
    methods = {name: ("jensenshannon" if name in categorical
                      or reference[name].round(REPORT_DECIMAL_PLACES).nunique() == 1 else "wasserstein")
               for name in columns}
    with TemporaryDirectory() as temporary:
        output = Path(temporary) / filename
        result = _drift_report(current, reference, output, columns, categorical, methods)
        mlflow.log_artifact(str(output))
    section.update(column_scores={r["config"]["column"]: float(r["value"]) for r in result["metrics"]},
                   drifted_columns=[r["metric_config"]["params"]["column"] for r in result["tests"]
                                    if r["status"] == "FAIL"],
                   html_artifact=f"runs:/{run_id}/{filename}", methods=methods)
    section["status"] = "distribution_changed" if section["drifted_columns"] else "no_drift_detected"
    mlflow.log_dict(result, filename.replace(".html", ".json"))
    return section


def monitor_forecasts(
    reference: Path, workspace: Path = DEFAULT_WORKSPACE, model_name: str = DEFAULT_FORECAST_MODEL,
    lookback_hours: int = 168, max_runs: int = 100, only_if_changed: bool = False,
) -> dict[str, Any]:
    validate_monitor_options(model_name, lookback_hours, max_runs)
    if type(only_if_changed) is not bool:
        raise DataValidationError("Monitoring change detection must be a boolean.")
    workspace.mkdir(parents=True, exist_ok=True)
    lease = FileLock(workspace / "forecast_monitoring.lock", timeout=0)
    try:
        lease.acquire()
    except Timeout:
        return {"status": "skipped_busy", "model_name": model_name}
    try:
        return _monitor_locked(reference, workspace, model_name, lookback_hours, max_runs, only_if_changed)
    finally:
        lease.release()


def _monitor_locked(
    reference: Path, workspace: Path, model_name: str, lookback_hours: int, max_runs: int, only_if_changed: bool,
) -> dict[str, Any]:
    client, experiment_id = open_store(workspace, EXPERIMENT)
    version = champion_version(client, model_name)
    if version is None:
        raise DataValidationError("No forecast champion is available for monitoring.")
    assert version.run_id is not None  # The pinned pair contract requires its publication run.
    now = datetime.now(timezone.utc)
    since = now - timedelta(hours=lookback_hours)
    experiment = client.get_experiment_by_name("steel-energy-forecast-prediction")
    runs = [] if experiment is None else list(client.search_runs(
        [experiment.experiment_id], max_results=max_runs,
        filter_string=f"tags.model_name = '{model_name}' AND tags.model_version = '{version.version}' "
                      f"AND tags.publication_run_id = '{version.run_id}' AND attributes.status = 'FINISHED' "
                      f"AND attributes.start_time >= {int(since.timestamp() * 1000)} "
                      f"AND attributes.start_time <= {int(now.timestamp() * 1000)}",
        order_by=["attributes.start_time DESC", "attributes.run_id ASC"]))
    hashes = {}
    for name in ("manifest.json", "reference.csv"):
        try:
            hashes[name] = hashlib.sha256((reference / name).read_bytes()).hexdigest()
        except OSError:
            hashes[name] = None
    fingerprint = hashlib.sha256(json.dumps({
        "model": model_name, "version": str(version.version), "publication": version.run_id,
        "bundle": version.tags.get("bundle_sha256"), "sources": sorted(r.info.run_id for r in runs),
        "reference": hashes, "lookback": lookback_hours, "limit": max_runs,
        "policy": [POLICY, MINIMUM_ROWS, DRIFT_THRESHOLD, REPORT_DECIMAL_PLACES, package_version("evidently")],
    }, sort_keys=True).encode()).hexdigest()
    previous = client.search_runs([experiment_id], max_results=1,
                                  filter_string=f"params.model_name = '{model_name}' "
                                                f"AND params.model_version = '{version.version}' "
                                                f"AND params.publication_run_id = '{version.run_id}' "
                                                f"AND tags.operation = '{OPERATION}'",
                                  order_by=["attributes.start_time DESC", "attributes.run_id ASC"])
    latest = previous[0] if previous else None
    if latest is not None and latest.info.status == "RUNNING":
        client.set_terminated(latest.info.run_id, status="KILLED")
        latest = None
    decision = _refresh_decision(latest, fingerprint, now) if only_if_changed else None
    if decision is not None and latest is not None:
        return {"status": decision, "model_name": model_name, "run_id": latest.info.run_id}
    with mlflow.start_run(experiment_id=experiment_id, run_name="forecast-input-monitoring") as run:
        mlflow.set_tag("operation", OPERATION)
        mlflow.log_params({"model_name": model_name, "model_version": str(version.version),
                           "publication_run_id": version.run_id, "monitor_fingerprint": fingerprint})
        metadata = forecast_metadata(client, model_name)
        if metadata["model_version"] != str(version.version) or metadata["publication_run_id"] != version.run_id:
            raise DataValidationError("Forecast champion changed while preparing monitoring; retry with one version.")
        evidence = json.loads(Path(client.download_artifacts(version.run_id, "frozen_validation.json")).read_text())
        baseline, manifest = _reference(reference, metadata, evidence["plan"]["context_source_sha256"])
        frames = [_logged_forecasts(client, source, metadata) for source in runs]
        current = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=pd.Index(FRAME_COLUMNS))
        raw_rows = len(current)
        current = current.drop_duplicates("timestamp", keep="first").sort_values("timestamp").reset_index(drop=True)
        counts = {reason: int((current.routing_reason == reason).sum()) for reason in REASONS}
        fallback_rows = len(current) - counts["history_ready"]
        summary = {"run_id": run.info.run_id, **metadata, "policy": POLICY, "status": "updated",
                   "reference_source_publication_run_id": manifest["source_publication_run_id"],
                   "reference_sha256": manifest["csv_sha256"],
                   "context_source_sha256": manifest["context_source_sha256"],
                   "since_request_time": since.isoformat(), "as_of_request_time": now.isoformat(),
                   "max_runs": max_runs, "run_limit_reached": len(runs) == max_runs,
                   "source_run_ids": [r.info.run_id for r in runs], "raw_rows": raw_rows, "unique_rows": len(current),
                   "duplicate_rows_removed": raw_rows - len(current), "reason_counts": counts,
                   "history_rows": counts["history_ready"], "fallback_rows": fallback_rows,
                   "fallback_share": (None if current.empty else fallback_rows / len(current)),
                   "minimum_rows_per_dataset": MINIMUM_ROWS, "drift_threshold": DRIFT_THRESHOLD,
                   "performance_evaluated": False, "test_evaluated": False, "registry_mutated": False,
                   "interpretation": INTERPRETATION}
        summary["all_routes"] = _section(current, baseline, ALL_COLUMNS, ("is_weekend", "routing_reason"),
                                         "forecast_mix.html", run.info.run_id)
        summary["history_inputs"] = _section(current.loc[current.routing_reason == "history_ready"],
                                             baseline.loc[baseline.routing_reason == "history_ready"],
                                             HISTORY_COLUMNS, ("history_age_minutes",),
                                             "history_inputs.html", run.info.run_id)
        validate_forecast_summary(summary, metadata, run.info.run_id)
        mlflow.log_params({"train_sha256": metadata["train_sha256"], "reference_sha256": manifest["csv_sha256"]})
        mlflow.log_metrics({"unique_rows": len(current), "history_rows": counts["history_ready"],
                            "fallback_rows": fallback_rows,
                            "duplicate_rows_removed": raw_rows - len(current)})
        mlflow.log_dict(summary, "monitoring_summary.json")
        mlflow.log_dict(manifest, "reference_manifest.json")
        mlflow.log_text(current.to_csv(index=False), "current_forecasts.csv")
    return summary


def validate_forecast_summary(summary: Any, metadata: dict[str, Any], run_id: str) -> datetime:
    try:
        if (not isinstance(summary, dict) or summary["run_id"] != run_id or summary["policy"] != POLICY
                or summary["status"] != "updated" or summary["availability_is_assumed"] is not True
                or summary["reference_source_publication_run_id"] != (
                    (metadata.get("restored_from") or {}).get("publication_run_id", metadata["publication_run_id"]))
                or any(summary[k] != value for k, value in metadata.items())
                or summary["minimum_rows_per_dataset"] != MINIMUM_ROWS
                or summary["drift_threshold"] != DRIFT_THRESHOLD
                or any(summary[k] is not False
                       for k in ("performance_evaluated", "test_evaluated", "registry_mutated"))):
            raise ValueError("Incompatible monitoring identity.")
        counts = summary["reason_counts"]
        if (not isinstance(counts, dict) or set(counts) != set(REASONS)
                or any(type(v) is not int or v < 0 for v in counts.values())
                or any(type(summary[k]) is not int or summary[k] < 0 for k in
                       ("raw_rows", "unique_rows", "duplicate_rows_removed", "history_rows", "fallback_rows"))
                or sum(counts.values()) != summary["unique_rows"]
                or summary["raw_rows"] != summary["unique_rows"] + summary["duplicate_rows_removed"]
                or summary["history_rows"] != counts["history_ready"]
                or summary["fallback_rows"] != summary["unique_rows"] - summary["history_rows"]
                or summary["fallback_share"] != (None if summary["unique_rows"] == 0
                                                 else summary["fallback_rows"] / summary["unique_rows"])):
            raise ValueError("Inconsistent forecast route counts.")
        for key, columns, filename, rows in (("all_routes", ALL_COLUMNS, "forecast_mix.html", summary["unique_rows"]),
                                             ("history_inputs", HISTORY_COLUMNS, "history_inputs.html",
                                              summary["history_rows"])):
            section = summary[key]
            if (type(section["reference_rows"]) is not int or section["reference_rows"] < 0
                    or type(section["current_rows"]) is not int or section["current_rows"] != rows):
                raise ValueError("Invalid monitoring sample sizes.")
            scores, drifted = section["column_scores"], section["drifted_columns"]
            if section["status"] == "insufficient_data":
                if (min(rows, section["reference_rows"]) >= MINIMUM_ROWS or scores != {} or drifted != []
                        or section["html_artifact"] is not None or section["methods"] != {}):
                    raise ValueError("An insufficient sample cannot have a drift verdict.")
            elif (min(rows, section["reference_rows"]) < MINIMUM_ROWS or set(scores) != set(columns)
                  or any(type(v) not in (int, float) or not np.isfinite(v) or v < 0 for v in scores.values())
                  or len(drifted) != len(set(drifted))
                  or set(drifted) != {k for k, v in scores.items() if v >= DRIFT_THRESHOLD}
                  or section["status"] != ("distribution_changed" if drifted else "no_drift_detected")
                  or section["html_artifact"] != f"runs:/{run_id}/{filename}"
                  or set(section["methods"]) != set(columns)
                  or any(v not in ("wasserstein", "jensenshannon") for v in section["methods"].values())):
                raise ValueError("Inconsistent forecast drift report.")
        since = datetime.fromisoformat(summary["since_request_time"])
        as_of = datetime.fromisoformat(summary["as_of_request_time"])
        if (since.tzinfo is None or as_of.tzinfo is None or since >= as_of
                or as_of > datetime.now(timezone.utc) + timedelta(minutes=5)
                or type(summary["run_limit_reached"]) is not bool
                or type(summary["max_runs"]) is not int or not 1 <= summary["max_runs"] <= 1000
                or any(re.fullmatch(r"[0-9a-f]{64}", str(summary[k])) is None
                       for k in ("reference_sha256", "context_source_sha256"))):
            raise ValueError("Invalid monitoring window or reference hashes.")
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise DataValidationError("Saved forecast monitoring summary is invalid or incompatible.") from exc
    return as_of


# Shared interfaces; retain the existing internal names for compatibility.
load_forecast_reference = _reference
