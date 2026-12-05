"""Bounded training-only midnight screen; preserve the already assessed v1 and its final results."""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

import mlflow
from mlflow.sklearn import load_model
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from threadpoolctl import threadpool_limits

from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops.forecast_context import context_inputs, is_midnight
from steel_energy_mlops.forecast_models import DEFAULT_FORECAST_MODEL, FROZEN_CALENDAR_PARAMETERS
from steel_energy_mlops.forecast_models import FROZEN_HISTORY_PARAMETERS, _digest
from steel_energy_mlops.forecast_runtime import _seed
from steel_energy_mlops.model_io import load_checked_model
from steel_energy_mlops.tracking import open_store
from steel_energy_mlops.training_data import _load_manifest, _load_partition, load_training_partition

NAMES = ("midnight_median", "midnight_mean", "daytype_shrunk_mean", "weekday_shrunk_mean",
         "available_usage", "fixed_history_estimator")
EMBARGO = timedelta(days=1, minutes=15)
RULES = {"minimum_midnight_targets_per_fold": 2, "minimum_mean_fold_mae_improvement": .1,
         "initial_midnight_training_labels": 8,
         "pooled_rmse_no_increase": True, "pooled_p95_no_increase": True,
         "pooled_high_usage_mae_no_increase": True,
         "validation_midnight_mae_improvement": .1, "validation_rmse_and_p95_no_increase": True,
         "validation_whole_cohort_no_regression": True}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def score(y, prediction, high):
    error = prediction - y
    return {"rows": len(y), "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(error**2))), "p95": float(np.quantile(np.abs(error), .95)),
            "bias": float(np.mean(error)), "high_rows": int(high.sum()),
            "high_mae": float(np.mean(np.abs(error[high]))) if high.any() else None}


def fit_profile(stamps, target, ready_by):
    indices = [i for i, stamp in enumerate(stamps) if is_midnight(stamp) and stamp + EMBARGO <= ready_by]
    if len(indices) < 2:
        raise DataValidationError("At least two safely available midnight training labels are required.")
    selected = [stamps[i] for i in indices]
    values = target[indices]
    mean = float(np.mean(values))

    def shrink(mask):
        group = values[np.asarray(mask)]
        return float((group.sum() + 5 * mean) / (len(group) + 5))

    return {"training_rows": len(indices), "latest_nominal_timestamp": selected[-1].isoformat(),
            "latest_possible_availability": (selected[-1] + EMBARGO).isoformat(),
            "median": float(np.median(values)), "mean": mean,
            "daytype": {str(group): shrink([(s.weekday() >= 5) == group for s in selected])
                        for group in (False, True)},
            "weekday": {str(day): shrink([s.weekday() == day for s in selected]) for day in range(7)}}


def profile_predict(profile, name, stamps):
    if name == "midnight_median":
        return np.full(len(stamps), profile["median"])
    if name == "midnight_mean":
        return np.full(len(stamps), profile["mean"])
    key = "daytype" if name == "daytype_shrunk_mean" else "weekday"
    return np.asarray([profile[key][str(s.weekday() >= 5 if key == "daytype" else s.weekday())] for s in stamps])


def eligible(candidate, control, fold_mae, control_fold_mae):
    return bool(np.mean(fold_mae) <= np.mean(control_fold_mae) * .9
                and candidate["rmse"] <= control["rmse"] and candidate["p95"] <= control["p95"]
                and candidate["high_mae"] is not None and candidate["high_mae"] <= control["high_mae"])


def midnight_folds(stamps):
    indices = [i for i, stamp in enumerate(stamps) if is_midnight(stamp)]
    if len(indices) < 14:
        raise DataValidationError("Midnight CV needs eight initial labels and at least two targets per fold.")
    return [(np.arange(int(chunk[0])), chunk) for chunk in np.array_split(indices[8:], 3)]


def improve(source, directory, seed, output):
    if output.exists():
        raise DataValidationError("A midnight experiment already occupies this output; do not overwrite its decisions.")
    manifest, bundle, evidence = _seed(seed, DEFAULT_FORECAST_MODEL)
    data = _load_manifest(directory)
    train = load_training_partition(directory)
    if (train.sha256 != bundle["train_sha256"]
            or data["splits"]["validation"]["sha256"] != bundle["validation_sha256"]):
        raise DataValidationError("Midnight development must retain the saved model's training/validation cohort.")
    context_hash = evidence["plan"]["context_source_sha256"]
    plan = {"created_at": datetime.now(timezone.utc).isoformat(), "candidates": NAMES, "rules": RULES,
            "train_sha256": train.sha256, "validation_sha256": bundle["validation_sha256"],
            "source_publication_run_id": manifest["source_run_id"], "seed_sha256": _digest(manifest),
            "context_source_sha256": context_hash, "midnight_label_maximum_delay_minutes": 1455,
            "shrinkage_pseudo_observations": 5,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "problem_identified_after_v1_final_assessment": True, "final_test_permitted": False,
            "interpretation": "Post-final development only: training CV chooses one candidate before validation. "
                              "Nominal midnight labels are embargoed for 24h15m, accounting for both dates. "
                              "No dates are shifted. Midnight output remains an estimate with unresolved timing; "
                              "v1 final MAE must never be attached to a changed model. "
                              "No serving alias is changed."}
    write(output / "plan.json", plan)
    _, experiment = open_store(output / "mlflow", "steel-energy-midnight-development")
    with threadpool_limits(limits=1), mlflow.start_run(
        experiment_id=experiment, run_name="training-only-midnight-screen"
    ) as run:
        mlflow.log_dict(plan, "plan_before_screen.json")
        mlflow.log_artifact(str(Path(__file__)), "source")
        inputs = context_inputs(source, (train,), context_hash)
        features = np.asarray([row.values for row in inputs])
        pooled = {name: [] for name in ("calendar", *NAMES)}
        folds, targets, highs = [], [], []
        for number, (left, right) in enumerate(midnight_folds(train.timestamps)):
            origin = train.timestamps[int(right[0])] - timedelta(minutes=15)
            fit = [int(i) for i in left if not is_midnight(train.timestamps[int(i)])
                   and train.timestamps[int(i)] + timedelta(minutes=15) <= origin]
            query = [int(i) for i in right if is_midnight(train.timestamps[int(i)])]
            if len(query) < RULES["minimum_midnight_targets_per_fold"]:
                raise DataValidationError("Each midnight CV window needs at least two targets.")
            profile = fit_profile(train.timestamps, train.target, origin)
            stamps = [train.timestamps[i] for i in query]
            forest = RandomForestRegressor(**FROZEN_CALENDAR_PARAMETERS).fit(train.features[fit], train.target[fit])
            history = HistGradientBoostingRegressor(**FROZEN_HISTORY_PARAMETERS).fit(features[fit], train.target[fit])
            prediction = {"calendar": np.maximum(forest.predict(train.features[query]), 0.)}
            prediction.update({name: profile_predict(profile, name, stamps) for name in NAMES[:4]})
            prediction["available_usage"] = np.where(features[query, -1] == 1, features[query, 7],
                                                     prediction["calendar"])
            prediction["fixed_history_estimator"] = np.where(features[query, -1] == 1,
                                                             np.maximum(history.predict(features[query]), 0.),
                                                             prediction["calendar"])
            y = train.target[query]
            high = y > float(np.quantile(train.target[fit], .75))
            scores = {name: score(y, values, high) for name, values in prediction.items()}
            folds.append({"number": number, "origin": origin.isoformat(), "profile": profile, "scores": scores})
            targets.append(y)
            highs.append(high)
            for name, values in prediction.items():
                pooled[name].append(values)
        summaries = {name: score(np.concatenate(targets), np.concatenate(values), np.concatenate(highs))
                     for name, values in pooled.items()}
        control_mae = [fold["scores"]["calendar"]["mae"] for fold in folds]
        trials = {name: {"scores": summaries[name],
                         "mean_fold_mae": float(np.mean([f["scores"][name]["mae"] for f in folds])),
                         "eligible": eligible(summaries[name], summaries["calendar"],
                                              [f["scores"][name]["mae"] for f in folds], control_mae)}
                  for name in NAMES}
        choices = [name for name, trial in trials.items() if trial["eligible"]]
        selected = min(choices, key=lambda n: trials[n]["mean_fold_mae"]) if choices else None
        result = {"run_id": run.info.run_id, "plan": plan, "folds": folds, "control": summaries["calendar"],
                  "trials": trials, "selected_by_training_cv": selected, "validation": None,
                  "validation_evaluated": False, "final_test_evaluated": False, "registry_mutated": False}
        write(output / "selection.json", result)
        mlflow.log_dict(result, "selection_before_validation.json")
        if selected is not None:
            result["validation"] = validate(source, directory, seed, train, data, context_hash, selected, output)
            result["validation_evaluated"] = True
        mlflow.log_dict(result, "development_result.json")
    write(output / "result.json", result)
    return result


def validate(source, directory, seed, train, data, context_hash, selected, output):
    validation = _load_partition(directory, "validation", data["splits"]["validation"])
    all_inputs = context_inputs(source, (train, validation), context_hash)
    inputs = all_inputs[len(train.target):]
    features = np.asarray([row.values for row in inputs])
    midnight = np.asarray([is_midnight(stamp) for stamp in validation.timestamps])
    if midnight.sum() < 2:
        raise DataValidationError("Midnight validation needs at least two targets.")
    profile = fit_profile(train.timestamps, train.target, train.timestamps[-1])
    calendar = load_checked_model(load_model, str(seed / "payload/calendar"))
    history = load_checked_model(load_model, str(seed / "payload/history"))
    control = np.maximum(calendar.predict(validation.features), 0.)
    before = np.maximum(history.predict(features), 0.)
    before[midnight] = control[midnight]
    after = before.copy()
    if selected in NAMES[:4]:
        replacement = profile_predict(profile, selected, [s for s in validation.timestamps if is_midnight(s)])
    elif selected == "available_usage":
        replacement = np.where(features[midnight, -1] == 1, features[midnight, 7], control[midnight])
    else:
        replacement = np.where(features[midnight, -1] == 1, np.maximum(history.predict(features[midnight]), 0.),
                               control[midnight])
    after[midnight] = replacement
    if not np.array_equal(before[~midnight], after[~midnight]):
        raise DataValidationError("Midnight changes must preserve all non-midnight predictions.")
    high = validation.target > float(np.quantile(train.target[[not is_midnight(s) for s in train.timestamps]], .75))
    old, new = (score(validation.target[midnight], values[midnight], high[midnight]) for values in (before, after))
    overall_old, overall_new = (score(validation.target, values, high) for values in (before, after))
    passed = (new["mae"] <= old["mae"] * .9 and new["rmse"] <= old["rmse"] and new["p95"] <= old["p95"]
              and all(overall_new[k] <= overall_old[k] for k in ("mae", "rmse", "p95")))
    export = {"method": selected, "profile": profile, "selected_by": "training_cv_only",
              "validation_passed": bool(passed), "short_horizon_claim_for_midnight": False,
              "test_evaluated": False, "promoted": False}
    write(output / "candidate.json", export)
    return {"before": old, "after": new, "whole_before": overall_old, "whole_after": overall_new,
            "passed": bool(passed), "non_midnight_predictions_unchanged": True,
            "independent_evaluation": False, "profile": profile}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/raw/Steel_industry_data.csv"))
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=Path, default=Path("artifacts/deployment/forecast"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/midnight-development"))
    args = parser.parse_args(argv)
    print(json.dumps(improve(args.source, args.data, args.seed, args.output), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
