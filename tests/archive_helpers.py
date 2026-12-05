"""Small archive fixtures contain no trained model or real performance claims."""

import hashlib
import json
import zipfile

PREFIX = "steel-energy-mlops/"


def make_archive(path, payload=None, manifest_changes=None):
    payload = {"README.md": b"Synthetic installer fixture\n"} if payload is None else payload
    manifest = {"format_version": 1, "source_commit": "a" * 40, "test_fixture_only": True,
                "files": {name: {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
                          for name, raw in payload.items()}, **(manifest_changes or {})}
    with zipfile.ZipFile(path, "w") as archive:
        for name, raw in payload.items():
            archive.writestr(PREFIX + name, raw)
        archive.writestr(PREFIX + "release-manifest.json", json.dumps(manifest))
    return manifest
