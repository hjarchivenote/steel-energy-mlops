"""One follow-up midnight candidate: require history/recent-reading agreement before replacement."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import mlflow
from mlflow.sklearn import load_model
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from threadpoolctl import threadpool_limits

from experiments.history_15min.improve_midnight import eligible, midnight_folds, score, write
from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops.forecast_context import context_inputs, is_midnight
from steel_energy_mlops.forecast_models import DEFAULT_FORECAST_MODEL, FROZEN_CALENDAR_PARAMETERS
from steel_energy_mlops.forecast_models import FROZEN_HISTORY_PARAMETERS, _digest
from steel_energy_mlops.forecast_runtime import _seed
from steel_energy_mlops.model_io import load_checked_model
from steel_energy_mlops.tracking import open_store
from steel_energy_mlops.training_data import _load_manifest, _load_partition, load_training_partition

FRACTION = .1


def correct(calendar, history, features, cutoff):
    """Use only already available inputs; disagreement and unsupported ages retain the calendar estimate."""
    safe = ((features[:, -1] == 1) & (features[:, -2] >= 15) & (features[:, -2] <= 30)
            & (np.abs(history - features[:, 7]) <= FRACTION * cutoff))
    return np.where(safe, features[:, 7], calendar), safe


def screen(source, directory, seed, previous, output):
    if output.exists():
        raise DataValidationError("The agreement experiment output already exists.")
    earlier = json.loads(previous.read_text())
    if earlier["selected_by_training_cv"] is not None or earlier["validation_evaluated"]:
        raise DataValidationError("This extension follows the failed training-only screen, before validation.")
    manifest, bundle, evidence = _seed(seed, DEFAULT_FORECAST_MODEL)
    data = _load_manifest(directory)
    train = load_training_partition(directory)
    if (train.sha256 != earlier["plan"]["train_sha256"] or train.sha256 != bundle["train_sha256"]
            or _digest(manifest) != earlier["plan"]["seed_sha256"]
            or data["splits"]["validation"]["sha256"] != bundle["validation_sha256"]):
        raise DataValidationError("Agreement development must retain the original training and validation cohort.")
    context_hash = evidence["plan"]["context_source_sha256"]
    plan = {"created_at": datetime.now(timezone.utc).isoformat(), "agreement_fraction_of_train_q75": FRACTION,
            "previous_screen_run_id": earlier["run_id"],
            "previous_screen_sha256": hashlib.sha256(previous.read_bytes()).hexdigest(),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "train_sha256": train.sha256, "seed_sha256": _digest(manifest),
            "candidate_count": 1, "criteria_unchanged_from_previous_screen": earlier["plan"]["rules"],
            "selection": "training_cv_only; validation opened only if the existing CV guards pass",
            "interpretation": "Post-final development. The six-candidate training screen suggested a history estimate "
                              "but its one high-usage error worsened. Stable-window recent usage had smaller errors "
                              "than the history estimate. Repeat recent usage only when the history estimate agrees "
                              "within 10% of the training-only Q75; otherwise retain the calendar estimate. "
                              "No midnight dates are shifted; no short-horizon midnight claim is made. "
                              "This rule is developed using training data, not the previously assessed final cohort.",
            "final_test_permitted": False, "registry_mutation_permitted": False}
    write(output / "plan.json", plan)
    _, experiment = open_store(output / "mlflow", "steel-energy-midnight-development")
    with threadpool_limits(limits=1), mlflow.start_run(
        experiment_id=experiment, run_name="midnight-agreement-training-screen"
    ) as run:
        mlflow.log_dict(plan, "plan_before_screen.json")
        mlflow.log_artifact(str(Path(__file__)), "source")
        mlflow.log_artifact(str(Path(__file__).with_name("improve_midnight.py")), "source")
        rows = context_inputs(source, (train,), context_hash)
        features = np.asarray([row.values for row in rows])
        observed, high_masks, old_values, new_values, folds = [], [], [], [], []
        for number, (left, right) in enumerate(midnight_folds(train.timestamps)):
            origin = rows[int(right[0])].forecast_origin
            fit = [int(i) for i in left if not is_midnight(train.timestamps[int(i)])
                   and train.timestamps[int(i)] < origin]
            forest = RandomForestRegressor(**FROZEN_CALENDAR_PARAMETERS).fit(train.features[fit], train.target[fit])
            history = HistGradientBoostingRegressor(**FROZEN_HISTORY_PARAMETERS).fit(features[fit], train.target[fit])
            control = np.maximum(forest.predict(train.features[right]), 0.)
            proposed = np.maximum(history.predict(features[right]), 0.)
            cutoff = float(np.quantile(train.target[fit], .75))
            changed, mask = correct(control, proposed, features[right], cutoff)
            y, high = train.target[right], train.target[right] > cutoff
            folds.append({"number": number, "cutoff": cutoff, "origin": origin.isoformat(),
                          "replaced": int(mask.sum()), "control": score(y, control, high),
                          "candidate": score(y, changed, high)})
            observed.append(y)
            high_masks.append(high)
            old_values.append(control)
            new_values.append(changed)
        y, high = np.concatenate(observed), np.concatenate(high_masks)
        control = score(y, np.concatenate(old_values), high)
        candidate = score(y, np.concatenate(new_values), high)
        if abs(control["mae"] - earlier["control"]["mae"]) > 1e-12:
            raise DataValidationError("The extension must reproduce the original CV control exactly.")
        passed = eligible(candidate, control, [f["candidate"]["mae"] for f in folds],
                          [f["control"]["mae"] for f in folds])
        result = {"run_id": run.info.run_id, "plan": plan, "folds": folds, "control": control,
                  "candidate": candidate, "eligible": passed, "validation": None,
                  "final_test_evaluated": False, "registry_mutated": False}
        write(output / "selection.json", result)
        mlflow.log_dict(result, "selection_before_validation.json")
        if passed:
            result["validation"] = validate(source, directory, seed, train, data, context_hash, output)
        mlflow.log_dict(result, "development_result.json")
    write(output / "result.json", result)
    return result


def validate(source, directory, seed, train, data, context_hash, output):
    validation = _load_partition(directory, "validation", data["splits"]["validation"])
    rows = context_inputs(source, (train, validation), context_hash)[len(train.target):]
    features = np.asarray([row.values for row in rows])
    midnight = np.asarray([is_midnight(stamp) for stamp in validation.timestamps])
    if midnight.sum() < 2:
        raise DataValidationError("At least two midnight validation targets are required.")
    calendar = load_checked_model(load_model, str(seed / "payload/calendar"))
    history = load_checked_model(load_model, str(seed / "payload/history"))
    control = np.maximum(calendar.predict(validation.features), 0.)
    proposed = np.maximum(history.predict(features), 0.)
    before = np.where(midnight, control, proposed)
    after = before.copy()
    fit_mask = np.asarray([not is_midnight(s) for s in train.timestamps])
    cutoff = float(np.quantile(train.target[fit_mask], .75))
    after[midnight], replaced = correct(control[midnight], proposed[midnight], features[midnight], cutoff)
    high = validation.target > cutoff
    old, new = (score(validation.target[midnight], v[midnight], high[midnight]) for v in (before, after))
    whole_old, whole_new = (score(validation.target, v, high) for v in (before, after))
    passed = (new["mae"] <= old["mae"] * .9 and new["rmse"] <= old["rmse"] and new["p95"] <= old["p95"]
              and all(whole_new[k] <= whole_old[k] for k in ("mae", "rmse", "p95")))
    result = {"before": old, "after": new, "replaced": int(replaced.sum()),
              "whole_before": whole_old, "whole_after": whole_new, "passed": bool(passed),
              "non_midnight_predictions_unchanged": bool(np.array_equal(before[~midnight], after[~midnight])),
              "independent_evaluation": False}
    write(output / "candidate.json", {"method": "agreement_guarded_persistence", "cutoff": cutoff,
                                      "agreement_fraction": FRACTION, "seed": str(seed),
                                      "validation_passed": bool(passed), "promoted": False,
                                      "short_horizon_claim_for_midnight": False, "test_evaluated": False})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/raw/Steel_industry_data.csv"))
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=Path, default=Path("artifacts/deployment/forecast"))
    parser.add_argument("--previous", type=Path, default=Path("artifacts/midnight-development/result.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/midnight-agreement"))
    args = parser.parse_args(argv)
    print(json.dumps(screen(args.source, args.data, args.seed, args.previous, args.output), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
