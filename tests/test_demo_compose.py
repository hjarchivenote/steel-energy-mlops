import subprocess
from pathlib import Path

import pytest

from steel_energy_mlops import demo_compose as compose
from steel_energy_mlops.data import DataValidationError
from tests.demo_helpers import installed_demo


def fake_docker(monkeypatch):
    calls = []
    monkeypatch.setattr(compose.shutil, "which", lambda name: "/fixture/docker")

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr(compose.subprocess, "run", run)
    return calls


def test_compose_commands_are_scoped_and_never_delete_volumes(tmp_path, monkeypatch):
    root = installed_demo(tmp_path)
    calls = fake_docker(monkeypatch)
    for action in ("up", "status", "down"):
        result = compose.compose_action(root, action)
        assert result["runtime_volume_retained"] is True
        command, kwargs = calls[-1]
        assert command[command.index("-p") + 1] == "steel-energy-demo-aaaaaaa"
        assert command[command.index("-f") + 1] == str(root / "compose.yaml")
        assert "-v" not in command and "--volumes" not in command
        assert kwargs["cwd"] == root
    with pytest.raises(DataValidationError):
        compose.compose_action(root, "prune")
    monkeypatch.setattr(compose.shutil, "which", lambda name: None)
    with pytest.raises(DataValidationError, match="Docker"):
        compose.compose_action(root, "status")


def test_preflight_reports_docker_failure_and_port_conflicts(tmp_path, monkeypatch):
    root = installed_demo(tmp_path)
    calls = fake_docker(monkeypatch)

    class Socket:
        fail = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def bind(self, address):
            assert address[0] == "127.0.0.1"
            if self.fail:
                raise OSError("occupied")

    monkeypatch.setattr(compose.socket, "socket", lambda *args: Socket())
    assert compose.preflight(root)["ports_available"] is True
    assert len(calls) == 2
    Socket.fail = True
    with pytest.raises(DataValidationError, match="already in use"):
        compose.preflight(root)


def test_cli_exposes_scoped_operations(tmp_path, monkeypatch, capsys):
    from steel_energy_mlops import demo_cli
    monkeypatch.setattr(demo_cli, "preflight", lambda root: {"ports_available": True})
    monkeypatch.setattr(demo_cli, "compose_action", lambda root, action: {"action": action})
    assert demo_cli.main(["doctor", "--root", str(tmp_path)]) == 0
    assert "ports_available" in capsys.readouterr().out
    assert demo_cli.main(["down", "--root", str(tmp_path)]) == 0
    assert "down" in capsys.readouterr().out

    def failure(root, action):
        raise subprocess.CalledProcessError(1, ["docker", "compose"])

    monkeypatch.setattr(demo_cli, "compose_action", failure)
    assert demo_cli.main(["status", "--root", str(tmp_path)]) == 1
    assert "failed" in capsys.readouterr().out


@pytest.mark.parametrize("action", ["up", "status", "down"])
def test_relative_installation_path_remains_valid_after_changing_child_directory(tmp_path, monkeypatch, action):
    root = installed_demo(tmp_path)
    calls = fake_docker(monkeypatch)
    monkeypatch.chdir(tmp_path)
    compose.compose_action(Path(root.name), action)
    command, kwargs = calls[-1]
    assert command[command.index("--project-directory") + 1] == str(root)
    assert command[command.index("--env-file") + 1] == str(root / ".env")
    assert command[command.index("-f") + 1] == str(root / "compose.yaml")
    assert kwargs["cwd"].resolve() == root
