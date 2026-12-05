"""Build historical demo requests from validation timestamps and causal source context."""

import csv
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from steel_energy_mlops.data import DataValidationError, load_dataset
from steel_energy_mlops.demo_config import load_demo


def validation_requests(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Never read reserved test labels, fit a model, or calculate an accuracy score."""
    load_demo(root)
    with (root / "data/processed/validation.csv").open(newline="") as stream:
        timestamps = [row["timestamp"] for row in csv.DictReader(stream)]
    targets = [datetime.fromisoformat(value) for value in timestamps]
    if (not 1 <= len(targets) <= 1000 or targets != sorted(set(targets))
            or any(t.tzinfo is not None or t.minute % 15 or t.second or t.microsecond for t in targets)):
        raise DataValidationError("Demo validation timestamps must be chronological unique 15-minute slots.")
    source = load_dataset(root / "data/raw/Steel_industry_data.csv")
    lower, upper = targets[0] - timedelta(minutes=45), targets[-1] - timedelta(minutes=30)
    observations = []
    for row in sorted(source.records, key=lambda row: row.timestamp):
        if lower <= row.timestamp <= upper and row.timestamp.time().isoformat() != "00:00:00":
            fields = row.electrical
            if fields is None:
                raise DataValidationError("Historical demo measurements lack electrical readings.")
            observations.append({"timestamp": row.timestamp.isoformat(),
                                 "available_at": (row.timestamp + timedelta(minutes=15)).isoformat(),
                                 "usage_kwh": row.usage_kwh,
                                 "lagging_reactive_kvarh": fields.lagging_reactive_kvarh,
                                 "leading_reactive_kvarh": fields.leading_reactive_kvarh,
                                 "lagging_power_factor_percent": fields.lagging_power_factor_percent,
                                 "leading_power_factor_percent": fields.leading_power_factor_percent})
    if len(observations) > 10000:
        raise DataValidationError("Demo context exceeds the API observation limit.")
    return {"timestamps": timestamps[:100]}, {"timestamps": timestamps, "observations": observations}
