"""Synthetic checks of post-final midnight development and explicit no-promotion guards."""

from datetime import datetime, timedelta
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.history_15min import improve_midnight as screen, midnight_agreement as agreement
from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops.forecast_runtime import export_forecast_pair
from steel_energy_mlops.training_data import _load_manifest, load_training_partition
from tests.forecast_helpers import make_forecast_pair


def test_ambiguous_midnight_labels_are_embargoed_for_the_later_possible_date():
    stamps = tuple(datetime(2018, 1, 1) + timedelta(days=i) for i in range(3))
    target = np.array([2., 4., 999.])
    origin = datetime(2018, 1, 3, 0, 15)
    profile = screen.fit_profile(stamps, target, origin)
    assert profile["training_rows"] == 2 and profile["median"] == 3.
    assert datetime.fromisoformat(profile["latest_possible_availability"]) <= origin
    target[-1] = 1000000.
    assert screen.fit_profile(stamps, target, origin) == profile
    for name in screen.NAMES[:4]:
        assert np.isfinite(screen.profile_predict(profile, name, [datetime(2018, 1, 7)])).all()
    with pytest.raises(DataValidationError, match="two safely"):
        screen.fit_profile(stamps, target, origin - timedelta(minutes=1))


def test_midnight_folds_preserve_chronology_and_leave_warmup_labels_out():
    stamps = tuple(datetime(2018, 1, 1) + timedelta(hours=i) for i in range(24 * 24))
    folds = screen.midnight_folds(stamps)
    assert len(folds) == 3
    targets = []
    for left, right in folds:
        assert stamps[int(left[-1])] < stamps[int(right[0])]
        assert all(stamps[int(i)].hour == 0 for i in right)
        targets.extend(right)
    assert len(targets) == 16 and len(set(targets)) == 16
    with pytest.raises(DataValidationError, match="eight initial"):
        screen.midnight_folds(stamps[:24 * 13])


def test_average_improvement_cannot_hide_worse_peak_errors():
    y = np.array([2., 3., 100.])
    high = y > 50
    control = screen.score(y, np.array([30., 30., 80.]), high)
    improved = screen.score(y, np.array([2., 3., 90.]), high)
    unsafe = screen.score(y, np.array([2., 3., 50.]), high)
    assert screen.eligible(improved, control, [improved["mae"]] * 3, [control["mae"]] * 3)
    assert not screen.eligible(unsafe, control, [unsafe["mae"]] * 3, [control["mae"]] * 3)
    unavailable = screen.score(y, y, np.zeros(3, dtype=bool))
    assert unavailable["high_mae"] is None
    assert not screen.eligible(unavailable, control, [0.] * 3, [control["mae"]] * 3)


def test_agreement_rule_keeps_the_control_when_history_is_unavailable_stale_or_disagrees():
    features = np.zeros((6, 14))
    features[:, 7] = [3., 3., 3., 3., 3., 10.]
    features[:, -2] = [15., 30., 31., 14., 15., 15.]
    features[:, -1] = [1., 1., 1., 1., 0., 1.]
    history = np.array([3.1, 3.3, 3., 3., 3., 30.])
    prediction, safe = agreement.correct(np.full(6, 20.), history, features, 50.)
    np.testing.assert_array_equal(safe, [True, True, False, False, False, False])
    np.testing.assert_array_equal(prediction, [3., 3., 20., 20., 20., 20.])


@pytest.fixture(scope="module")
def midnight_pair(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic-midnight")
    pair = make_forecast_pair(root, record_count=3200)
    seed = root / "seed"
    export_forecast_pair(pair["workspace"], seed)
    return {**pair, "source": root / "training_source.csv", "seed": seed, "root": root}


@pytest.fixture(scope="module")
def midnight_screen(midnight_pair):
    p = midnight_pair
    output = p["root"] / "screen"
    result = screen.improve(p["source"], p["directory"], p["seed"], output)
    return output, result


def test_training_only_screen_does_not_promote_unsupported_peak_evidence(midnight_pair, midnight_screen):
    output, result = midnight_screen
    assert result["control"]["high_rows"] == 0
    assert result["selected_by_training_cv"] is None and not result["validation_evaluated"]
    assert result["final_test_evaluated"] is False and result["registry_mutated"] is False
    assert len(result["trials"]) == 6
    with pytest.raises(DataValidationError, match="already occupies"):
        screen.improve(midnight_pair["source"], midnight_pair["directory"], midnight_pair["seed"], output)


def test_agreement_extension_cannot_open_final_targets(midnight_pair, midnight_screen, tmp_path, monkeypatch):
    p = midnight_pair
    output, _ = midnight_screen
    original = Path.read_bytes

    def guarded(path):
        assert path.name != "test.csv", "Post-final development must not reuse final targets"
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    result = agreement.screen(p["source"], p["directory"], p["seed"], output / "result.json", tmp_path / "agreement")
    assert result["eligible"] is False and result["validation"] is None
    assert result["final_test_evaluated"] is False


def test_validation_retains_other_predictions_and_records_a_failed_candidate(midnight_pair, tmp_path, monkeypatch):
    p = midnight_pair
    original = Path.read_bytes

    def guarded(path):
        assert path.name != "test.csv"
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    data = _load_manifest(p["directory"])
    train = load_training_partition(p["directory"])
    context_hash = p["evidence"]["plan"]["context_source_sha256"]
    result = agreement.validate(p["source"], p["directory"], p["seed"], train, data, context_hash, tmp_path)
    assert result["non_midnight_predictions_unchanged"] is True
    assert result["passed"] is False
    candidate = json.loads((tmp_path / "candidate.json").read_text())
    assert candidate["promoted"] is False and candidate["test_evaluated"] is False
