import json

import pytest

from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops.demo_config import compose_environment, load_demo
from tests.demo_helpers import installed_demo


def test_configuration_ignores_shell_overrides_and_retains_docker_access(tmp_path, monkeypatch):
    root = installed_demo(tmp_path)
    manifest, settings = load_demo(root)
    assert manifest["project_name"] == settings["COMPOSE_PROJECT_NAME"]
    monkeypatch.setenv("STEEL_ENERGY_MODEL_SEEDS", "/unrelated/models")
    monkeypatch.setenv("COMPOSE_FILE", "/unrelated/compose.yaml")
    monkeypatch.setenv("DOCKER_HOST", "unix:///fixture.sock")
    environment = compose_environment(settings)
    assert "STEEL_ENERGY_MODEL_SEEDS" not in environment
    assert "COMPOSE_FILE" not in environment
    assert environment["DOCKER_HOST"] == "unix:///fixture.sock"
    assert environment["STEEL_ENERGY_API_PORT"] == "18010"


@pytest.mark.parametrize("changes", [{"STEEL_ENERGY_API_PORT": "80"}, {"STEEL_ENERGY_API_PORT": "x"},
                                     {"STEEL_ENERGY_API_PORT": "15011"}, {"COMPOSE_PROJECT_NAME": "other-app"},
                                     {"STEEL_ENERGY_MONITOR_INTERVAL_SECONDS": "0"}, {"UNEXPECTED": "value"}])
def test_invalid_demo_settings_are_rejected(tmp_path, changes):
    with pytest.raises(DataValidationError):
        load_demo(installed_demo(tmp_path, changes))


def test_modified_missing_and_linked_installed_files_are_rejected(tmp_path):
    root = installed_demo(tmp_path)
    path = root / "compose.yaml"
    path.write_text("modified")
    with pytest.raises(DataValidationError):
        load_demo(root)
    path.unlink()
    with pytest.raises(DataValidationError):
        load_demo(root)
    path.symlink_to(tmp_path / "outside")
    with pytest.raises(DataValidationError):
        load_demo(root)


def test_manifest_must_identify_the_runnable_demo(tmp_path):
    root = installed_demo(tmp_path)
    path = root / "release-manifest.json"
    value = json.loads(path.read_text())
    value["project_name"] = "other-app"
    path.write_text(json.dumps(value))
    with pytest.raises(DataValidationError):
        load_demo(root)
