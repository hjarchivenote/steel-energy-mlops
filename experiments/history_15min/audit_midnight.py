"""Frozen supplementary midnight audit, disjoint from all original coursework targets."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from filelock import FileLock
import mlflow
from mlflow.sklearn import load_model
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.history_15min.improve_midnight import score, write
from experiments.history_15min.midnight_agreement import correct, FRACTION
from steel_energy_mlops.data import DataValidationError, SOURCE_COLUMNS
from steel_energy_mlops.features import calendar_features
from steel_energy_mlops.forecast_context import context_inputs, is_midnight
from steel_energy_mlops.forecast_models import DEFAULT_FORECAST_MODEL, _digest
from steel_energy_mlops.forecast_runtime import _seed
from steel_energy_mlops.model_io import load_checked_model
from steel_energy_mlops.tracking import open_store
from steel_energy_mlops.training_data import _load_manifest, load_training_partition, Partition

ROOT = Path(__file__).resolve().parents[2]
CODE = ("experiments/history_15min/audit_midnight.py", "experiments/history_15min/midnight_agreement.py",
        "experiments/history_15min/improve_midnight.py",
        *(f"src/steel_energy_mlops/{name}.py" for name in (
            "forecast_context", "forecast_inputs", "forecast_models", "forecast_runtime", "model_io",
            "data", "features", "training_data", "tracking", "runtime")))
RULES = {"minimum_mae_improvement": .1, "rmse_no_increase": True, "p95_no_increase": True,
         "high_usage_mae_no_increase": True}
INTERPRETATION = (
    "Supplementary midnight-only audit after v1's final assessment. All audit targets are outside the original "
    "5000 targets and after the original training cutoff. No fitting, candidate selection, date shifting or "
    "automatic promotion is performed. The prior 9-target validation regression remains recorded. Passing "
    "supplementary reference checks does not override that failed development gate. The original 750-target "
    "final result remains a result of v1, not of this changed prediction rule. Midnight clock semantics "
    "remain unresolved, so this audit does not establish a physical 15-minute forecasting horizon."
)


def _digest_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dates(path):
    """Select dates only: no numerical target value is converted or examined here."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != list(SOURCE_COLUMNS):
            raise DataValidationError("The source/cohort must retain its original eleven-column schema.")
        return tuple(datetime.strptime(row[0], "%d/%m/%Y %H:%M") for row in reader)


def _inputs(source, cohort, directory, seed, candidate, expected_rows):
    manifest, bundle, evidence = _seed(seed, DEFAULT_FORECAST_MODEL)
    preparation = _load_manifest(directory)
    train = load_training_partition(directory)
    config = json.loads(candidate.read_text())
    development = candidate.with_name("result.json")
    prior = json.loads(development.read_text())
    if (train.sha256 != bundle["train_sha256"]
            or preparation["splits"]["validation"]["sha256"] != bundle["validation_sha256"]
            or _digest_file(cohort) != preparation["source"]["sha256"]
            or _digest_file(source) != evidence["plan"]["context_source_sha256"]):
        raise DataValidationError("Supplementary inputs must retain the original sample, context and model provenance.")
    non_midnight = np.asarray([not is_midnight(stamp) for stamp in train.timestamps])
    cutoff = float(np.quantile(train.target[non_midnight], .75))
    if (config.get("method") != "agreement_guarded_persistence" or config.get("agreement_fraction") != FRACTION
            or config.get("cutoff") != cutoff or config.get("promoted") is not False
            or prior["plan"]["seed_sha256"] != _digest(manifest)
            or prior["plan"]["source_sha256"] != _digest_file(ROOT / CODE[1])
            or prior["validation"]["passed"] != config["validation_passed"]):
        raise DataValidationError("The midnight candidate configuration differs from the already chosen rule.")
    original = _dates(cohort)
    raw = _dates(source)
    if (len(set(original)) != len(original) or len(original) != preparation["source"]["row_count"]
            or len(set(raw)) != len(raw) or not set(original).issubset(raw)):
        raise DataValidationError("Original target identities or raw timestamps are inconsistent.")
    original_set = set(original)
    selected = sorted(s for s in raw if is_midnight(s) and s > train.timestamps[-1] and s not in original_set)
    if len(selected) != expected_rows or expected_rows < 2:
        raise DataValidationError("The disjoint supplementary target count differs from the frozen proposal.")
    return {"format_version": 1, "policy": "supplementary-midnight-fixed-candidate-v1",
            "source_sha256": _digest_file(source), "original_cohort_sha256": _digest_file(cohort),
            "preparation_manifest_sha256": _digest_file(directory / "manifest.json"),
            "candidate_config_sha256": _digest_file(candidate), "seed_sha256": _digest(manifest),
            "development_result_sha256": _digest_file(development),
            "publication_run_id": manifest["source_run_id"], "model_version": manifest["source_version"],
            "train_sha256": train.sha256, "train_last_timestamp": train.timestamps[-1].isoformat(),
            "candidate": config, "high_usage_cutoff": cutoff,
            "target_timestamps": [s.isoformat() for s in selected], "target_rows": len(selected),
            "original_target_rows": len(original), "original_target_overlap": 0,
            "rules": RULES, "diagnostic_slices": ["first_half", "second_half", "replaced", "retained"],
            "source_code_sha256": {name: _digest_file(ROOT / name) for name in CODE},
            "requirements_sha256": _digest_file(ROOT / "requirements.txt"),
            "interpretation": INTERPRETATION, "promotion_permitted": False}


def freeze(source, cohort, directory, seed, candidate, protocol, expected_rows=88):
    if protocol.exists():
        raise DataValidationError("A supplementary protocol already exists; do not overwrite it.")
    inputs = _inputs(source, cohort, directory, seed, candidate, expected_rows)
    protocol.parent.mkdir(parents=True, exist_ok=True)
    with protocol.open("x") as stream:
        json.dump({**inputs, "frozen_at": datetime.now(timezone.utc).isoformat()}, stream,
                  indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return json.loads(protocol.read_text())


def _labels(source, stamps):
    wanted = set(stamps)
    values = {}
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        next(rows)
        for row in rows:
            stamp = datetime.strptime(row[0], "%d/%m/%Y %H:%M")
            if stamp in wanted:
                values[stamp] = float(row[1])
    target = np.asarray([values[s] for s in stamps], dtype=float)
    if not np.isfinite(target).all() or np.any(target < 0):
        raise DataValidationError("Supplementary targets must be finite and non-negative.")
    return Partition(np.asarray([calendar_features(s) for s in stamps]), target, stamps,
                     _digest({s.isoformat(): values[s] for s in stamps}))


def evaluate(source, cohort, directory, seed, candidate, protocol, output):
    plan = json.loads(protocol.read_text())
    current = _inputs(source, cohort, directory, seed, candidate, plan["target_rows"])
    if {k: v for k, v in plan.items() if k != "frozen_at"} != current:
        raise DataValidationError("The frozen supplementary protocol no longer matches the inputs or code.")
    frozen_at = datetime.fromisoformat(plan["frozen_at"])
    if frozen_at.tzinfo is None or frozen_at > datetime.now(timezone.utc):
        raise DataValidationError("The protocol must be frozen before examining supplementary labels.")
    digest = _digest_file(protocol)
    output.mkdir(parents=True, exist_ok=True)
    marker, summary = output / "audit_started.json", output / "summary.json"
    with FileLock(output / "audit.lock", timeout=0):
        if summary.exists():
            result = json.loads(summary.read_text())
            state = json.loads(marker.read_text())
            if result.get("protocol_sha256") != digest or state.get("summary_sha256") != _digest_file(summary):
                raise DataValidationError("The cached supplementary result is incompatible or damaged.")
            return result
        if marker.exists():
            raise DataValidationError("This supplementary audit already started; inspect its run before retrying.")
        _, experiment = open_store(output / "mlflow", "steel-energy-supplementary-midnight-audit")
        history = load_checked_model(load_model, str(seed / "payload/history"))
        calendar = load_checked_model(load_model, str(seed / "payload/calendar"))
        with threadpool_limits(limits=1), mlflow.start_run(
            experiment_id=experiment, run_name="frozen-88-midnight-audit"
        ) as run:
            write(marker, {"run_id": run.info.run_id, "protocol_sha256": digest})
            mlflow.log_artifact(str(protocol), "protocol")
            for name in CODE:
                mlflow.log_artifact(str(ROOT / name), "source/" + str(Path(name).parent))
            mlflow.set_tags({"purpose": "supplementary_midnight_audit", "protocol_sha256": digest,
                             "original_final_evaluated": "false", "registry_mutated": "false"})
            stamps = tuple(datetime.fromisoformat(s) for s in plan["target_timestamps"])
            target = _labels(source, stamps)
            train = load_training_partition(directory)
            rows = context_inputs(source, (train, target), plan["source_sha256"])[len(train.target):]
            features = np.asarray([row.values for row in rows])
            raw_control = np.asarray(calendar.predict(target.features), dtype=float)
            raw_history = np.asarray(history.predict(features), dtype=float)
            if any(v.shape != target.target.shape or not np.isfinite(v).all() for v in (raw_control, raw_history)):
                raise DataValidationError("Supplementary predictions must be finite vectors matching the target count.")
            control, proposed = np.maximum(raw_control, 0.), np.maximum(raw_history, 0.)
            changed, replaced = correct(control, proposed, features, plan["high_usage_cutoff"])
            high = target.target > plan["high_usage_cutoff"]
            before, after = score(target.target, control, high), score(target.target, changed, high)
            checks = {"mae": after["mae"] <= before["mae"] * .9, "rmse": after["rmse"] <= before["rmse"],
                      "p95": after["p95"] <= before["p95"],
                      "high_usage_mae": None if not high.any() else after["high_mae"] <= before["high_mae"]}
            index = np.arange(len(stamps))
            masks = {"first_half": index < len(stamps) // 2, "second_half": index >= len(stamps) // 2,
                     "replaced": replaced, "retained": ~replaced}
            result = {"run_id": run.info.run_id, "protocol_sha256": digest, "frozen_at": plan["frozen_at"],
                      "target_rows": len(stamps), "original_target_overlap": 0, "target_values_sha256": target.sha256,
                      "control": before, "candidate": after, "reference_checks": checks,
                      "all_reference_checks_passed": all(v is True for v in checks.values()),
                      "replaced_rows": int(replaced.sum()), "retained_rows": int((~replaced).sum()),
                      "diagnostics": {k: ({"control": score(target.target[m], control[m], high[m]),
                                           "candidate": score(target.target[m], changed[m], high[m])}
                                          if m.any() else None)
                                      for k, m in masks.items()},
                      "prior_validation_passed": plan["candidate"]["validation_passed"],
                      "training_performed": False, "original_final_evaluated": False,
                      "registry_mutated": False, "promoted": False, "interpretation": INTERPRETATION}
            trace = [{"target": row.target_timestamp.isoformat(), "origin": row.forecast_origin.isoformat(),
                      "history_timestamp": None if row.source_timestamp is None else row.source_timestamp.isoformat(),
                      "history_available_at": (None if row.source_available_at is None
                                               else row.source_available_at.isoformat()),
                      "actual_kwh": float(target.target[i]), "calendar_kwh": float(control[i]),
                      "history_kwh": float(proposed[i]), "candidate_kwh": float(changed[i]),
                      "replaced": bool(replaced[i])} for i, row in enumerate(rows)]
            mlflow.log_dict({"rows": trace}, "supplementary_predictions.json")
            mlflow.log_dict(result, "supplementary_summary.json")
        write(summary, result)
        write(marker, {"run_id": result["run_id"], "protocol_sha256": digest, "summary_sha256": _digest_file(summary)})
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate"))
    parser.add_argument("--source", type=Path, default=Path("data/raw/Steel_industry_data.csv"))
    parser.add_argument("--cohort", type=Path, default=Path("data/coursework/Steel_industry_data_5000.csv"))
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=Path, default=Path("artifacts/deployment/forecast"))
    parser.add_argument("--candidate", type=Path, default=Path("artifacts/midnight-agreement/candidate.json"))
    parser.add_argument("--protocol", type=Path, default=Path("experiments/history_15min/midnight_audit_protocol.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/midnight-supplementary"))
    args = parser.parse_args(argv)
    if args.action == "freeze":
        result = freeze(args.source, args.cohort, args.data, args.seed, args.candidate, args.protocol)
    else:
        result = evaluate(args.source, args.cohort, args.data, args.seed, args.candidate, args.protocol, args.output)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
