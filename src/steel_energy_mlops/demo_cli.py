"""Dependency-free commands for installing and inspecting the runnable demo."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.parse import urlsplit

from steel_energy_mlops.data import DataValidationError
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
    args = parser.parse_args(argv)
    try:
        digest = args.sha256
        if args.checksum_file:
            name = (args.archive or Path(urlsplit(args.url).path)).name
            digest = checksum_sidecar(args.checksum_file, name)
        if args.command == "verify":
            verify_sha256(args.archive, digest)
            result = verify_package(args.archive)
        else:
            with TemporaryDirectory(prefix="steel-demo-download-") as temporary:
                archive = args.archive or fetch_package(args.url, Path(temporary) / "demo.zip", digest)
                result = install_package(archive, args.destination, digest)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (DataValidationError, OSError, URLError) as error:
        print(f"Demo setup failed: {error}")
        return 1
