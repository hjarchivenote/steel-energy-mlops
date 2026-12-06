"""One fixed-weight final assessment, frozen before opening the reserved target labels."""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

from filelock import FileLock
import mlflow
from mlflow.sklearn import load_model
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.history_15min.replay_validation import acceptance_checks, metrics
from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops.forecast_context import context_observations, is_midnight
from steel_energy_mlops.forecast_models import DEFAULT_FORECAST_MODEL, _digest
from steel_energy_mlops.forecast_routing import build_forecast_routes
from steel_energy_mlops.forecast_runtime import _seed
from steel_energy_mlops.model_io import load_checked_model
from steel_energy_mlops.tracking import open_store
from steel_energy_mlops.training_data import _load_manifest, _load_partition, load_training_partition

ROOT = Path(__file__).resolve().parents[2]
CODE = ("experiments/history_15min/evaluate_final.py", "experiments/history_15min/replay_validation.py",
        *(f"src/steel_energy_mlops/{name}.py" for name in (
            "forecast_context", "forecast_inputs", "forecast_routing", "forecast_runtime", "forecast_models",
            "training_data", "features", "data", "model_io", "runtime", "tracking")))
REASONS = ("history_ready", "midnight_target", "missing_history", "stale_history")
RULES = {"mae_improvement_over_both_controls": 0.01, "rmse_and_p95_no_increase": True,
         "high_usage_mae_no_increase": True, "absolute_high_bias_reduction_over_both": 0.1}
INTERPRETATION = (
    "Reserved chronological targets; fixed training-only weights and training-only high-usage cutoff. "
    "Rolling observed-history forecasts: earlier test/validation measurements may become inputs only after "
    "their assumed arrival time. This is not an open-loop multiweek forecast. Arrival delay remains assumed, "
    "not measured. Midnight or unsupported history shares the same calendar fallback across controls. "
    "Descriptive errors and reference checks establish neither statistical significance nor energy savings. "
    "The final targets are now assessed and must not be used to tune this model or these criteria."
)


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _inputs(source, directory, seed, expected_rows):
    manifest, bundle, evidence = _seed(seed, DEFAULT_FORECAST_MODEL)
    data = _load_manifest(directory)
    train = load_training_partition(directory)
    splits = data["splits"]
    fit = np.asarray([not is_midnight(stamp) for stamp in train.timestamps])
    if (data["source"]["row_count"] != expected_rows
            or train.sha256 != bundle["train_sha256"]
            or splits["validation"]["sha256"] != bundle["validation_sha256"]
            or train.timestamps[-1].isoformat() != bundle["train_last_timestamp"]
            or int(fit.sum()) != evidence["fitted_label_rows"]
            or sum(splits[name]["row_count"] for name in ("train", "validation", "test")) != expected_rows
            or not train.timestamps[-1] < datetime.fromisoformat(splits["validation"]["first_timestamp"])
            or not datetime.fromisoformat(splits["validation"]["last_timestamp"])
            < datetime.fromisoformat(splits["test"]["first_timestamp"])
            or train.timestamps[-1] + timedelta(minutes=30)
            > datetime.fromisoformat(splits["test"]["first_timestamp"])):
        raise DataValidationError("Final assessment must retain the saved model's chronological target cohort.")
    context_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if context_hash != evidence["plan"]["context_source_sha256"]:
        raise DataValidationError("Final context source differs from the frozen validation source.")
    cutoff = float(np.quantile(train.target[fit], 0.75))
    if "high_usage_cutoff" in evidence and cutoff != evidence["high_usage_cutoff"]:
        raise DataValidationError("Final high-usage cutoff must equal the prior training-only cutoff.")
    return {"format_version": 1, "policy": "fixed-weights-rolling-final-v1",
            "model_name": manifest["model_name"], "model_version": manifest["source_version"],
            "publication_run_id": manifest["source_run_id"], "evidence_run_id": evidence["run_id"],
            "seed_sha256": _digest(manifest), "context_source_sha256": context_hash,
            "preparation_manifest_sha256": hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest(),
            "splits": splits, "expected_rows": expected_rows, "high_usage_cutoff": cutoff,
            "checks": RULES, "slices": ["first_half", "second_half", *REASONS],
            "forecast_horizon_minutes": 15, "assumed_arrival_delay_minutes": 15,
            "maximum_history_age_at_origin_minutes": 30, "availability_is_assumed": True,
            "fit_or_tuning_permitted": False, "registry_mutation_permitted": False,
            "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in CODE},
            "requirements_sha256": hashlib.sha256((ROOT / "requirements.txt").read_bytes()).hexdigest(),
            "interpretation": INTERPRETATION}


def freeze(source, directory, seed, protocol, expected_rows=5000):
    """Freeze provenance and decisions using manifests/training observations, never final labels."""
    if protocol.exists():
        raise DataValidationError("Final protocol already exists; it must not be overwritten.")
    inputs = _inputs(source, directory, seed, expected_rows)
    protocol.parent.mkdir(parents=True, exist_ok=True)
    with protocol.open("x") as stream:
        json.dump({**inputs, "frozen_at": datetime.now(timezone.utc).isoformat()}, stream,
                  indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return json.loads(protocol.read_text())


def evaluate(source, directory, seed, protocol, output):
    plan = json.loads(protocol.read_text())
    expected = _inputs(source, directory, seed, plan["expected_rows"])
    if {key: value for key, value in plan.items() if key != "frozen_at"} != expected:
        raise DataValidationError("Final protocol no longer matches the frozen code, models or input identities.")
    frozen_at = datetime.fromisoformat(plan["frozen_at"])
    if frozen_at.tzinfo is None or frozen_at > datetime.now(timezone.utc):
        raise DataValidationError("Final protocol must have been frozen before the assessment.")
    protocol_hash = hashlib.sha256(protocol.read_bytes()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / "evaluation.lock", timeout=0):
        summary_path, marker = output / "summary.json", output / "assessment_started.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            recorded = json.loads(marker.read_text())
            if (summary.get("protocol_sha256") != protocol_hash
                    or recorded.get("summary_sha256") != hashlib.sha256(summary_path.read_bytes()).hexdigest()):
                raise DataValidationError("A different final assessment already occupies this output.")
            return summary  # Reuse completed evidence without reopening test labels or rescoring.
        if marker.exists():
            raise DataValidationError("Final assessment already started; inspect its run before attempting a replay.")
        _, experiment = open_store(output / "mlflow", "steel-energy-final-evaluation")
        history = load_checked_model(load_model, str(seed / "payload/history"))
        calendar = load_checked_model(load_model, str(seed / "payload/calendar"))
        with threadpool_limits(limits=1), mlflow.start_run(
            experiment_id=experiment, run_name="fixed-weight-final-assessment"
        ) as run:
            _write(marker, {"run_id": run.info.run_id, "protocol_sha256": protocol_hash,
                            "started_at": datetime.now(timezone.utc).isoformat()})
            mlflow.log_artifact(str(protocol), "protocol")
            mlflow.log_dict(json.loads((seed / "manifest.json").read_text()), "model_seed_manifest.json")
            mlflow.set_tags({"purpose": "frozen_final_assessment", "protocol_sha256": protocol_hash,
                             "test_labels_opened": "false", "registry_mutated": "false"})
            for name in CODE:
                mlflow.log_artifact(str(ROOT / name), "source/" + str(Path(name).parent))
            train = load_training_partition(directory)
            mlflow.set_tag("test_labels_opened", "true")
            final = _load_partition(directory, "test", plan["splits"]["test"])
            observations = context_observations(source, (train, final), plan["context_source_sha256"])
            routes = build_forecast_routes(final.timestamps, observations)
            controls = np.maximum(np.asarray(calendar.predict(final.features), dtype=float), 0.)
            predictions = {"calendar": controls, "persistence": controls.copy(), "candidate": controls.copy()}
            supported = np.asarray([row.history is not None for row in routes])
            if supported.any():
                features = np.asarray([row.history.values for row in routes if row.history is not None])
                predictions["candidate"][supported] = np.maximum(history.predict(features), 0.)
                predictions["persistence"][supported] = features[:, 7]
            if any(values.shape != final.target.shape or not np.isfinite(values).all() or np.any(values < 0)
                   for values in predictions.values()):
                raise DataValidationError("Final model predictions must be finite non-negative vectors.")
            high = final.target > plan["high_usage_cutoff"]
            all_rows = np.ones(len(routes), dtype=bool)
            scores = {name: metrics(final.target, values, high, all_rows) for name, values in predictions.items()}
            checks = acceptance_checks(scores)
            midpoint = len(routes) // 2
            masks = {"first_half": np.arange(len(routes)) < midpoint,
                     "second_half": np.arange(len(routes)) >= midpoint,
                     **{reason: np.asarray([row.reason == reason for row in routes]) for reason in REASONS}}
            summary = {"run_id": run.info.run_id, "protocol_sha256": protocol_hash,
                       "frozen_at": plan["frozen_at"], "evaluated_at": datetime.now(timezone.utc).isoformat(),
                       "model_name": plan["model_name"], "model_version": plan["model_version"],
                       "publication_run_id": plan["publication_run_id"], "evidence_run_id": plan["evidence_run_id"],
                       "test_sha256": final.sha256, "target_rows": len(routes),
                       "high_usage_cutoff": plan["high_usage_cutoff"], "scores": scores, "checks": checks,
                       "meets_frozen_reference_checks": all(checks.values()),
                       "high_usage_evidence_available": bool(high.any()),
                       "route_counts": {reason: int(mask.sum()) for reason, mask in masks.items() if reason in REASONS},
                       "diagnostics": {label: ({name: metrics(final.target, values, high, mask)
                                                for name, values in predictions.items()} if mask.any() else None)
                                       for label, mask in masks.items()},
                       "training_performed": False, "test_evaluated": True, "registry_mutated": False,
                       "interpretation": INTERPRETATION}
            trace = [{"target": row.target_timestamp.isoformat(), "origin": row.forecast_origin.isoformat(),
                      "actual_kwh": float(final.target[index]), "reason": row.reason,
                      "history_timestamp": (None if row.history is None
                                            else row.history.source_timestamp.isoformat()),
                      "history_available_at": (None if row.history is None
                                               else row.history.source_available_at.isoformat()),
                      **{name + "_kwh": float(values[index]) for name, values in predictions.items()}}
                     for index, row in enumerate(routes)]
            mlflow.log_dict({"rows": trace}, "final_predictions_and_availability.json")
            mlflow.log_dict(summary, "final_summary.json")
            mlflow.log_metrics({f"{name}_{key}": value for name, row in scores.items()
                                for key, value in row.items() if value is not None})
        _write(summary_path, summary)
        _write(marker, {"run_id": summary["run_id"], "protocol_sha256": protocol_hash,
                        "summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest()})
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate"))
    parser.add_argument("--source", type=Path, default=Path("data/raw/Steel_industry_data.csv"))
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=Path, default=Path("artifacts/deployment/forecast"))
    parser.add_argument("--protocol", type=Path, default=Path("experiments/history_15min/final_protocol.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/final-evaluation"))
    args = parser.parse_args(argv)
    if args.action == "freeze":
        result = freeze(args.source, args.data, args.seed, args.protocol)
    else:
        result = evaluate(args.source, args.data, args.seed, args.protocol, args.output)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    main()
