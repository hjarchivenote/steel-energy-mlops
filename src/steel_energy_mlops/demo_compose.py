"""Operate only the verified demo's Compose namespace and retain runtime volumes."""

from pathlib import Path
import shutil
import socket
import subprocess
from typing import Any

from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops.demo_config import PORTS, compose_environment, load_demo


def _command(root: Path, settings: dict[str, str]) -> list[str]:
    root = root.resolve()
    docker = shutil.which("docker")
    if docker is None:
        raise DataValidationError("Docker was not found. Install and start Docker Desktop first.")
    return [docker, "compose", "--project-directory", str(root.resolve()), "--env-file", str(root / ".env"),
            "-p", settings["COMPOSE_PROJECT_NAME"], "-f", str(root / "compose.yaml")]


def preflight(root: Path) -> dict[str, Any]:
    manifest, settings = load_demo(root)
    command = _command(root, settings)
    environment = compose_environment(settings)
    subprocess.run([command[0], "info", "--format", "{{json .ServerVersion}}"], env=environment,
                   capture_output=True, text=True, timeout=30, check=True)
    subprocess.run(command + ["version"], env=environment, capture_output=True, text=True, timeout=30, check=True)
    for key in PORTS:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", int(settings[key])))
            except OSError as error:
                raise DataValidationError(
                    f"Port {settings[key]} is already in use. Close the conflicting demo.") from error
    return {"source_commit": manifest["source_commit"], "project_name": manifest["project_name"],
            "docker_available": True, "ports_available": True}


def compose_action(root: Path, action: str) -> dict[str, Any]:
    actions = {"up": ["up", "--build", "-d", "--wait", "--wait-timeout", "180"],
               "down": ["down"], "status": ["ps", "--all", "--format", "json"]}
    if action not in actions:
        raise DataValidationError("Unsupported demo action.")
    manifest, settings = load_demo(root)
    result = subprocess.run(_command(root, settings) + actions[action], cwd=root,
                            env=compose_environment(settings), capture_output=True, text=True,
                            timeout=1200 if action == "up" else 180, check=True)
    return {"project_name": manifest["project_name"], "action": action, "output": result.stdout,
            "runtime_volume_retained": True}


# Shared interfaces; retain the existing internal names for compatibility.
compose_command = _command
