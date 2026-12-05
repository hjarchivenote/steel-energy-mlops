"""Synthetic forecast bundles for transport tests; saved pass scores are contract fixtures only."""

from datetime import timedelta
import hashlib
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from steel_energy_mlops import forecast_models as models
from steel_energy_mlops.data import load_dataset
from steel_energy_mlops.forecast_inputs import AvailableObservation, build_forecast_inputs
from steel_energy_mlops.training_data import load_training_data
from tests.helpers import make_training_data


def make_forecast_pair(root: Path, record_count: int = 160):
    root.mkdir(parents=True, exist_ok=True)
    directory = make_training_data(root, record_count)
    data = load_training_data(directory)
    source = root / "training_source.csv"
    observations = tuple(AvailableObservation(row, row.timestamp + timedelta(minutes=15))
                         for row in load_dataset(source, record_count).records
                         if row.timestamp.hour or row.timestamp.minute)
    features = np.asarray([row.values for row in build_forecast_inputs(data.train.timestamps, observations)])
    mask = np.asarray([stamp.hour != 0 or stamp.minute != 0 for stamp in data.train.timestamps])
    history = Pipeline([("model", HistGradientBoostingRegressor(**models.FROZEN_HISTORY_PARAMETERS))])
    calendar = Pipeline([("model", RandomForestRegressor(**models.FROZEN_CALENDAR_PARAMETERS))])
    with threadpool_limits(limits=1):
        history.fit(features[mask], data.train.target[mask])
        calendar.fit(data.train.features[mask], data.train.target[mask])
    # Stand-in scores exercise the publication contract; no real experiment numbers are borrowed.
    scores = {}
    for name, mae, rmse, p95, high_mae, bias in (
        ("candidate", 1., 2., 3., 2., -1.), ("calendar", 2., 3., 5., 4., -3.),
        ("persistence", 3., 4., 6., 5., -4.),
    ):
        scores[name] = {"rows": 750, "high_usage_rows": 140, "mae": mae, "rmse": rmse,
                        "p95_absolute_error": p95, "high_usage_mae": high_mae, "high_usage_bias": bias}
    checks = {f"{control}_{metric}": True for control in ("calendar", "persistence")
              for metric in ("mae", "rmse", "p95", "high_mae", "high_bias")}
    evidence = {"run_id": "a" * 32, "test_fixture_only": True, "scores": scores, "checks": checks,
                "eligible_for_further_development": True, "final_test_evaluated": False,
                "validation_sha256": data.validation.sha256, "fitted_label_rows": int(mask.sum()),
                "plan": {"candidate": dict(models.FROZEN_HISTORY_PARAMETERS), "reporting_delay_minutes": 15,
                         "forecast_horizon_minutes": 15, "availability_is_simulated": True,
                         "train_sha256": data.train.sha256,
                         "context_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}}
    workspace = root / "tracking"
    cutoff = data.train.timestamps[-1].isoformat()
    published = models.publish_forecast_pair(history, calendar, features[mask][:3], evidence, workspace,
                                             training_cutoff=cutoff)
    return {"workspace": workspace, "history": history, "calendar": calendar, "example": features[mask][:3],
            "evidence": evidence, "published": published, "cutoff": cutoff, "directory": directory}
