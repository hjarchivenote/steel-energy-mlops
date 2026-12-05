import hashlib

from steel_energy_mlops.release_install import install_package
from tests.archive_helpers import make_archive


def installed_demo(tmp_path, changes=None, payload=None):
    settings = {"COMPOSE_PROJECT_NAME": "steel-energy-demo-aaaaaaa", "STEEL_ENERGY_API_PORT": "18010",
                "STEEL_ENERGY_MLFLOW_PORT": "15011", "STEEL_ENERGY_DASHBOARD_PORT": "18511",
                "STEEL_ENERGY_MONITOR_INTERVAL_SECONDS": "5", **(changes or {})}
    raw = "".join(f"{key}={value}\n" for key, value in settings.items()).encode()
    archive = tmp_path / "demo.zip"
    make_archive(archive, {".env": raw, "compose.yaml": b"# fixture", **(payload or {})},
                 {"kind": "runnable_demo_not_moodle_submission", "project_name": "steel-energy-demo-aaaaaaa"})
    root = tmp_path / "installed"
    install_package(archive, root, hashlib.sha256(archive.read_bytes()).hexdigest())
    return root
