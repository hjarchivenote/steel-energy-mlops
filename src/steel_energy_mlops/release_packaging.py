"""Build a checksummed runnable demo from one clean Git revision and verified model/data exports."""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
from tempfile import TemporaryDirectory
from typing import Any
import zipfile

from steel_energy_mlops.data import DataValidationError
from steel_energy_mlops.forecast_models import DEFAULT_FORECAST_MODEL, _digest
from steel_energy_mlops.forecast_monitoring import _reference
from steel_energy_mlops.forecast_runtime import _seed
from steel_energy_mlops.runtime import _require_matching_data, _seed_manifest
from steel_energy_mlops.tracking import DEFAULT_MODEL
from steel_energy_mlops.training_data import load_training_data

PREFIX = "steel-energy-mlops/"
REQUIRED = ("Dockerfile", "compose.yaml", "README.md", "pyproject.toml", "requirements.txt",
            "dashboard/app.py", "src/steel_energy_mlops/cli.py",
            "src/steel_energy_mlops/release_packaging.py",
            "experiments/history_15min/final_protocol.json", "experiments/history_15min/final_assessment.json")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe(name: str) -> bool:
    path = PurePosixPath(name)
    return (str(path) == name and not path.is_absolute() and ".." not in path.parts and "\\" not in name
            and not set(path.parts) & {".git", ".venv", "__pycache__", "mlruns", "mlartifacts"}
            and path.suffix not in (".db", ".sqlite", ".sqlite3", ".pem", ".key")
            and (not path.name.startswith(".env") or path.name == ".env.example"))


def _snapshot(root: Path) -> tuple[str, dict[str, bytes]]:
    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", *args], cwd=root)
    if Path(git("rev-parse", "--show-toplevel").decode().strip()).resolve() != root:
        raise DataValidationError("Build the demo from the Git checkout root, not an extracted or nested directory.")
    if git("status", "--porcelain", "--untracked-files=normal").strip():
        raise DataValidationError("Commit or set aside source changes before building a revision-bound demo.")
    revision = git("rev-parse", "HEAD").decode().strip()
    payload = {}
    with zipfile.ZipFile(io.BytesIO(git("archive", "--format=zip", "HEAD"))) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            if not _safe(info.filename) or stat.S_ISLNK(info.external_attr >> 16):
                raise DataValidationError("Tracked source contains a private, unsafe or linked path.")
            payload[info.filename] = archive.read(info)
    if any(name not in payload for name in REQUIRED):
        raise DataValidationError("The source revision lacks required runtime or final-evaluation files.")
    return revision, payload


def _tree(directory: Path) -> dict[str, bytes]:
    if directory.is_symlink() or not directory.is_dir():
        raise DataValidationError("Model exports must be real directories, not links.")
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise DataValidationError("Model exports must not contain links to outside files.")
        if path.is_file():
            name = path.relative_to(directory).as_posix()
            if not _safe(name):
                raise DataValidationError("A model export contains a private or unsafe path.")
            files[name] = path.read_bytes()
    return files


def _inputs(root: Path, payload: dict[str, bytes], expected_rows: int) -> dict[str, Any]:
    prepared = root / "data/processed"
    data = load_training_data(prepared)
    if data.manifest["source"]["row_count"] != expected_rows:
        raise DataValidationError("Release data must retain the expected original target cohort.")
    for name in ("train", "validation", "test"):
        raw = (prepared / f"{name}.csv").read_bytes()
        if _sha(raw) != data.manifest["splits"][name]["sha256"]:
            raise DataValidationError("A prepared release partition differs from its manifest.")
        payload[f"data/processed/{name}.csv"] = raw
    payload["data/processed/manifest.json"] = (prepared / "manifest.json").read_bytes()
    seeds = root / "artifacts/deployment"
    for name in ("champion", "forecast", "forecast-reference"):
        payload.update({f"artifacts/deployment/{name}/{key}": value for key, value in _tree(seeds / name).items()})
    calendar = _seed_manifest(seeds / "champion", DEFAULT_MODEL)
    forecast, bundle, evidence = _seed(seeds / "forecast", DEFAULT_FORECAST_MODEL)
    _require_matching_data(calendar["tags"], data)
    _require_matching_data(bundle, data)
    context_hash = evidence["plan"]["context_source_sha256"]
    metadata = {**bundle, "model_name": forecast["model_name"], "model_version": forecast["source_version"],
                "publication_run_id": forecast["source_run_id"]}
    _, reference = _reference(seeds / "forecast-reference", metadata, context_hash)
    raw_source = (root / "data/raw/Steel_industry_data.csv").read_bytes()
    sample = (root / "data/coursework/Steel_industry_data_5000.csv").read_bytes()
    if _sha(raw_source) != context_hash or _sha(sample) != data.manifest["source"]["sha256"]:
        raise DataValidationError("Release source data differs from the frozen context or original cohort.")
    payload["data/raw/Steel_industry_data.csv"] = raw_source
    payload["data/coursework/Steel_industry_data_5000.csv"] = sample
    final = json.loads(payload["experiments/history_15min/final_assessment.json"])
    protocol_bytes = payload["experiments/history_15min/final_protocol.json"]
    protocol = json.loads(protocol_bytes)
    if (final["protocol_sha256"] != _sha(protocol_bytes) or protocol["seed_sha256"] != _digest(forecast)
            or final["publication_run_id"] != forecast["source_run_id"]
            or final["model_version"] != forecast["source_version"]
            or final["evidence_run_id"] != bundle["evidence_run_id"]
            or final["test_sha256"] != data.manifest["splits"]["test"]["sha256"]
            or final["target_rows"] != data.manifest["splits"]["test"]["row_count"]
            or final["test_evaluated"] is not True or final["training_performed"] is not False
            or final["registry_mutated"] is not False
            or not math.isfinite(final["scores"]["candidate"]["mae"])
            or protocol["splits"] != data.manifest["splits"]
            or protocol["expected_rows"] != expected_rows
            or protocol["splits"]["train"]["sha256"] != data.train.sha256
            or protocol["context_source_sha256"] != context_hash
            or protocol["publication_run_id"] != forecast["source_run_id"]
            or protocol["model_version"] != forecast["source_version"]
            or protocol["evidence_run_id"] != bundle["evidence_run_id"]
            or protocol["preparation_manifest_sha256"] != _sha(payload["data/processed/manifest.json"])
            or not protocol["source_sha256"]
            or any(name not in payload or _sha(payload[name]) != digest
                   for name, digest in protocol["source_sha256"].items())
            or protocol["requirements_sha256"] != _sha(payload["requirements.txt"])):
        raise DataValidationError("The packaged weights, source or data do not support the stated final result.")
    return {"calendar_source_version": calendar["source_version"],
            "calendar_source_run_id": calendar["source_run_id"],
            "forecast_source_version": forecast["source_version"],
            "forecast_source_run_id": forecast["source_run_id"],
            "forecast_seed_sha256": _digest(forecast),
            "forecast_evidence_run_id": bundle["evidence_run_id"], "target_rows": expected_rows,
            "data_splits": data.manifest["splits"], "forecast_reference_rows": reference["reference_rows"],
            "final_assessment_run_id": final["run_id"],
            "final_forecast_mae_kwh": final["scores"]["candidate"]["mae"],
            "test_fixture_only": final.get("test_fixture_only", False),
            "midnight_development_candidate_deployed": False}


def verify_package(path: Path) -> dict[str, Any]:
    """Verify complete membership and hashes before extracting or starting a demo."""
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if (len(set(names)) != len(names) or any(not name.startswith(PREFIX) for name in names)
                or any(stat.S_ISLNK(info.external_attr >> 16) for info in archive.infolist())):
            raise DataValidationError("The demo archive has duplicate entries or an unexpected root.")
        manifest = json.loads(archive.read(PREFIX + "release-manifest.json"))
        files = manifest["files"]
        if (manifest.get("format_version") != 1 or not isinstance(files, dict) or not files
                or re.fullmatch(r"[0-9a-f]{40}", str(manifest.get("source_commit"))) is None
                or set(names) != {PREFIX + name for name in (*files, "release-manifest.json")}):
            raise DataValidationError("The demo archive manifest is incomplete or incompatible.")
        for name, record in files.items():
            if name != ".env" and not _safe(name):
                raise DataValidationError("The demo contains an unsafe archive path.")
            info = archive.getinfo(PREFIX + name)
            content = archive.read(info)
            if (stat.S_ISLNK(info.external_attr >> 16) or _sha(content) != record["sha256"]
                    or len(content) != record["bytes"]):
                raise DataValidationError("A demo file differs from its recorded checksum or type.")
    return manifest


def build_package(root: Path, output: Path | None = None, expected_rows: int = 5000) -> dict[str, Any]:
    root = root.resolve()
    revision, payload = _snapshot(root)
    target = output or root / f"artifacts/releases/steel-energy-mlops-demo-{revision[:7]}.zip"
    if target.exists() or target.with_suffix(".zip.sha256").exists():
        raise DataValidationError("A release already exists at this path; refusing to overwrite it.")
    identity = _inputs(root, payload, expected_rows)
    project = f"steel-energy-demo-{revision[:7]}"
    payload[".env"] = (f"COMPOSE_PROJECT_NAME={project}\nSTEEL_ENERGY_API_PORT=18010\n"
                       "STEEL_ENERGY_MLFLOW_PORT=15011\nSTEEL_ENERGY_DASHBOARD_PORT=18511\n"
                       "STEEL_ENERGY_MONITOR_INTERVAL_SECONDS=5\n").encode()
    manifest = {"format_version": 1, "kind": "runnable_demo_not_moodle_submission", "source_commit": revision,
                "project_name": project, **identity,
                "files": {name: {"sha256": _sha(raw), "bytes": len(raw)} for name, raw in sorted(payload.items())}}
    payload["release-manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".release-", dir=target.parent) as temporary:
        staging = Path(temporary) / "demo.zip"
        with zipfile.ZipFile(staging, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for name, raw in sorted(payload.items()):
                info = zipfile.ZipInfo(PREFIX + name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = (stat.S_IFREG | 0o644) << 16
                archive.writestr(info, raw, compresslevel=9)
        verify_package(staging)
        digest = _sha(staging.read_bytes())
        staging.replace(target)
        target.with_suffix(".zip.sha256").write_text(f"{digest}  {target.name}\n")
    return {"archive": str(target.resolve()), "sha256": digest, "source_commit": revision,
            "project_name": project, "file_count": len(payload), **identity}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    result = verify_package(args.verify) if args.verify else build_package(args.root, args.output)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
