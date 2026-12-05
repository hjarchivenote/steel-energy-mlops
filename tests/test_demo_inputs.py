from datetime import datetime
import io

import pytest

from steel_energy_mlops import demo_inputs
from steel_energy_mlops.data import DataValidationError
from tests.demo_helpers import installed_demo
from tests.helpers import make_row, write_csv


def request_fixture(tmp_path, timestamps=None):
    raw = tmp_path / "source.csv"
    rows = [make_row(datetime(2018, 1, 1, 23, 45)), make_row(datetime(2018, 1, 2)),
            make_row(datetime(2018, 1, 2, 0, 15)), make_row(datetime(2018, 1, 2, 0, 30))]
    write_csv(raw, rows)
    stamps = timestamps or ["2018-01-02T00:00:00", "2018-01-02T00:30:00", "2018-01-02T00:45:00"]
    validation = ("timestamp,Usage_kWh\n" + "".join(t + ",999999\n" for t in stamps)).encode()
    payload = {"data/raw/Steel_industry_data.csv": raw.read_bytes(), "data/processed/validation.csv": validation}
    return installed_demo(tmp_path, payload=payload)


def test_demo_uses_validation_timestamps_and_never_opens_test_labels(tmp_path, monkeypatch):
    root = request_fixture(tmp_path)
    original = io.open

    def audited_open(path, *args, **kwargs):
        assert not str(path).endswith("test.csv")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(io, "open", audited_open)
    calendar, history = demo_inputs.validation_requests(root)
    assert calendar["timestamps"] == history["timestamps"]
    assert all("999999" not in str(row) for row in history["observations"])
    assert [row["timestamp"] for row in history["observations"]] == ["2018-01-01T23:45:00", "2018-01-02T00:15:00"]
    assert history["observations"][0]["available_at"] == "2018-01-02T00:00:00"


@pytest.mark.parametrize("timestamps", [["2018-01-02T00:01:00"], ["2018-01-02T00:00:00Z"],
                                        ["2018-01-02T00:30:00", "2018-01-02T00:00:00"],
                                        ["2018-01-02T00:00:00", "2018-01-02T00:00:00"]])
def test_invalid_replay_targets_are_rejected(tmp_path, timestamps):
    root = request_fixture(tmp_path, timestamps)
    with pytest.raises(DataValidationError):
        demo_inputs.validation_requests(root)
