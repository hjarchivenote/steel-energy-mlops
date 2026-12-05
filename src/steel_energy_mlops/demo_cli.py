"""Dependency-free commands for installing and inspecting the runnable demo."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.parse import urlsplit

from steel_energy_mlops.demo_compose import compose_action, preflight
from steel_energy_mlops.demo_http import readiness
from steel_energy_mlops.demo_replay import replay
from steel_energy_mlops.demo_monitoring import wait_for_monitoring
from steel_energy_mlops.release_archive import verify_package
from steel_energy_mlops.release_download import fetch_package
from steel_energy_mlops.release_install import install_package
from steel_energy_mlops.release_integrity import checksum_sidecar, verify_sha256


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="Check a local archive against a trusted digest and manifest")
    verify.add_argument("archive", type=Path)
    verify_digest = verify.add_mutually_exclusive_group(required=True)
    verify_digest.add_argument("--sha256")
    verify_digest.add_argument("--checksum-file", type=Path)
    install = commands.add_parser("install", help="Install verified assets into a fresh directory")
    source = install.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--url")
    install_digest = install.add_mutually_exclusive_group(required=True)
    install_digest.add_argument("--sha256")
    install_digest.add_argument("--checksum-file", type=Path)
    install.add_argument("--destination", type=Path, required=True)
    for action in ("doctor", "up", "down", "status", "ready", "replay"):
        operation = commands.add_parser(action)
        operation.add_argument("--root", type=Path, default=Path.cwd())
    monitor = commands.add_parser("monitor", help="Wait for saved drift reports containing a replay")
    monitor.add_argument("--root", type=Path, default=Path.cwd())
    monitor.add_argument("--receipt", type=Path, required=True)
    monitor.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args(argv)
    try:
        digest = ""
        if args.command in ("verify", "install"):
            digest = args.sha256
            if args.checksum_file:
                name = (args.archive or Path(urlsplit(args.url).path)).name
                digest = checksum_sidecar(args.checksum_file, name)
        if args.command == "verify":
            verify_sha256(args.archive, digest)
            result = verify_package(args.archive)
        elif args.command == "monitor":
            result = wait_for_monitoring(args.root, args.receipt, args.timeout)
        elif args.command == "replay":
            result = replay(args.root)
        elif args.command == "ready":
            result = readiness(args.root)
        elif args.command in ("doctor", "up", "down", "status"):
            result = preflight(args.root) if args.command == "doctor" else compose_action(args.root, args.command)
        else:
            with TemporaryDirectory(prefix="steel-demo-download-") as temporary:
                archive = args.archive or fetch_package(args.url, Path(temporary) / "demo.zip", digest)
                result = install_package(archive, args.destination, digest)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (ValueError, OSError, URLError, subprocess.SubprocessError) as error:
        print(f"Demo setup failed: {error}")
        return 1
