"""Read-only presentation of version-pinned forecast input monitoring snapshots."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
from typing import Any

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sqlalchemy.exc import SQLAlchemyError
import streamlit as st

from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops.forecast_models import DEFAULT_FORECAST_MODEL, forecast_metadata
from steel_energy_mlops.forecast_monitoring import EXPERIMENT, OPERATION, REASONS, validate_forecast_summary
from steel_energy_mlops.tracking import champion_version, validate_model_name

LOGGER = logging.getLogger(__name__)
LABELS = {
    "time_of_day_sin": "Time of day · sine", "time_of_day_cos": "Time of day · cosine",
    "day_of_week_sin": "Weekday · sine", "day_of_week_cos": "Weekday · cosine",
    "month_sin": "Month · sine", "month_cos": "Month · cosine", "is_weekend": "Weekend",
    "prediction_kwh": "Predicted consumption (kWh)", "routing_reason": "History / fallback reason",
    "last_observed_usage_kwh": "Past consumption (kWh)",
    "last_observed_lagging_reactive_kvarh": "Past lagging reactive energy (kVarh)",
    "last_observed_leading_reactive_kvarh": "Past leading reactive energy (kVarh)",
    "last_observed_lagging_power_factor_percent": "Past lagging power factor (%)",
    "last_observed_leading_power_factor_percent": "Past leading power factor (%)",
    "history_age_minutes": "Measurement age at forecast origin (minutes)",
}
REASON_LABELS = dict(zip(REASONS, ("History model used", "Midnight fallback", "Missing history", "Stale history"),
                         strict=True))


@dataclass(frozen=True)
class ForecastView:
    model_name: str
    model_version: str | None
    state: str
    summary: dict[str, Any] | None = None
    reports: dict[str, str] | None = None
    stale: bool = False


def load_forecast_dashboard(workspace: Path, model_name: str = DEFAULT_FORECAST_MODEL) -> ForecastView:
    validate_model_name(model_name)
    database = workspace.resolve() / "mlflow.db"
    if not database.is_file():
        return ForecastView(model_name, None, "no_store")
    uri = "sqlite:///" + str(database)
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    if champion_version(client, model_name) is None:
        return ForecastView(model_name, None, "no_model")
    metadata = forecast_metadata(client, model_name)
    version = metadata["model_version"]
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        return ForecastView(model_name, version, "no_snapshot")
    runs = client.search_runs([experiment.experiment_id], max_results=1,
                              filter_string=f"params.model_name = '{model_name}' "
                                            f"AND params.model_version = '{version}' "
                                            f"AND params.publication_run_id = '{metadata['publication_run_id']}' "
                                            f"AND tags.operation = '{OPERATION}'",
                              order_by=["attributes.start_time DESC", "attributes.run_id ASC"])
    if not runs:
        return ForecastView(model_name, version, "no_snapshot")
    run = runs[0]
    if run.info.status != "FINISHED":
        return ForecastView(model_name, version, "monitoring_running" if run.info.status == "RUNNING"
                            else "monitoring_failed")
    summary = json.loads(Path(client.download_artifacts(run.info.run_id, "monitoring_summary.json")).read_text())
    as_of = validate_forecast_summary(summary, metadata, run.info.run_id)
    try:
        reference = json.loads(Path(client.download_artifacts(run.info.run_id, "reference_manifest.json")).read_text())
        evidence = json.loads(Path(client.download_artifacts(metadata["publication_run_id"],
                                                             "frozen_validation.json")).read_text())
        if (reference["csv_sha256"] != summary["reference_sha256"]
                or reference["context_source_sha256"] != summary["context_source_sha256"]
                or reference["context_source_sha256"] != evidence["plan"]["context_source_sha256"]
                or reference["train_sha256"] != metadata["train_sha256"]
                or reference["source_publication_run_id"] != summary["reference_source_publication_run_id"]
                or reference["reference_rows"] != summary["all_routes"]["reference_rows"]
                or reference["history_rows"] != summary["history_inputs"]["reference_rows"]):
            raise ValueError("Mismatched forecast reference identity.")
    except (KeyError, TypeError, ValueError) as exc:
        raise DataValidationError("Saved forecast reference metadata is inconsistent.") from exc
    reports = {}
    for key, filename in (("all_routes", "forecast_mix.html"), ("history_inputs", "history_inputs.html")):
        if summary[key]["html_artifact"] is not None:
            html = Path(client.download_artifacts(run.info.run_id, filename)).read_text(encoding="utf-8")
            if "<html" not in html.lower():
                raise DataValidationError("Saved forecast report is not a complete HTML document.")
            reports[key] = html
    return ForecastView(model_name, version, "ready", summary, reports,
                        datetime.now(timezone.utc) - as_of > timedelta(hours=24))


def render_forecast_panel(workspace: Path, model_name: str = DEFAULT_FORECAST_MODEL) -> None:
    st.subheader("15-minute forecast · Input monitoring")
    st.button("Refresh saved results", key="forecast_refresh")
    try:
        view = load_forecast_dashboard(workspace, model_name)
    except (OSError, ValueError, MlflowException, SQLAlchemyError):
        LOGGER.exception("Could not load saved forecast monitoring")
        st.error("Forecast monitoring results are unavailable. Check the forecast monitoring service.")
        return
    st.caption(f"Model: {view.model_name} · Version: {view.model_version or 'unavailable'}")
    if view.summary is None:
        messages = {"no_store": "No saved project results are available yet.",
                    "no_model": "No saved forecast model is available yet.",
                    "no_snapshot": "No forecast monitoring snapshot is available yet.",
                    "monitoring_running": "A forecast monitoring snapshot is being generated.",
                    "monitoring_failed": "The latest forecast monitoring attempt failed; "
                                         "earlier results are not current."}
        (st.error if view.state == "monitoring_failed" else st.info)(messages[view.state])
        return
    summary = view.summary
    as_of = datetime.fromisoformat(summary["as_of_request_time"]).astimezone(timezone.utc)
    st.caption(f"Saved snapshot · {as_of:%Y-%m-%d %H:%M UTC} · Refresh reads saved results.")
    if view.stale:
        st.warning("This snapshot is more than 24 hours old. Generate a fresh monitoring snapshot.")
    if summary["run_limit_reached"]:
        st.warning(f"Only the newest {summary['max_runs']} matching requests are included.")
    share = summary["fallback_share"]
    values = (summary["unique_rows"], summary["history_rows"], summary["fallback_rows"],
              "N/A" if share is None else f"{share:.1%}")
    labels = ("Distinct forecast times", "History forecasts", "Fallbacks", "Fallback share")
    for column, label, value in zip(st.columns(4), labels, values, strict=True):
        column.metric(label, value, border=True)
    st.dataframe({"Route": [REASON_LABELS[r] for r in REASONS],
                  "Forecasts": [summary["reason_counts"][r] for r in REASONS]}, hide_index=True, width="stretch")
    st.info("Midnight fallback is intentional. Missing or stale history uses the calendar model. "
            "These reports assess input and prediction distributions; observed target consumption is unavailable, "
            "so forecast accuracy is not assessed. Arrival times remain an assumption.")
    for key, title in (("all_routes", "Request schedule, predictions and fallback mix"),
                       ("history_inputs", "Past readings used by the history model")):
        section = summary[key]
        st.subheader(title)
        st.caption(f"Distinct current times: {section['current_rows']} · "
                   f"Training reference: {section['reference_rows']}")
        if section["status"] == "insufficient_data":
            st.info(f"At least {summary['minimum_rows_per_dataset']} rows in each dataset are needed for this scope. "
                    "No drift verdict is available.")
            continue
        if section["status"] == "distribution_changed":
            st.warning("Distribution change detected in this scope. Review the flagged inputs.")
        else:
            st.info("No distribution change detected in this checked scope.")
        scores = section["column_scores"]
        st.dataframe({"Input": [LABELS[name] for name in scores], "Distance": list(scores.values()),
                      "Review": ["Yes" if name in section["drifted_columns"] else "No" for name in scores]},
                     hide_index=True, width="stretch")
        st.iframe((view.reports or {})[key], height=750, alt=f"Evidently forecast report: {key}")
    with st.expander("Snapshot details"):
        st.write({"Monitoring run": summary["run_id"], "Publication": summary["publication_run_id"],
                  "Validation evidence": summary["evidence_run_id"], "Training checksum": summary["train_sha256"],
                  "Repeated rows removed": summary["duplicate_rows_removed"],
                  "Request window start": summary["since_request_time"],
                  "Request window end": summary["as_of_request_time"]})
