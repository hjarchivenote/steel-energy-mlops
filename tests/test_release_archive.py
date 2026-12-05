import os
from pathlib import Path
import subprocess
import sys

from steel_energy_mlops.release_archive import verify_package
from tests.archive_helpers import make_archive


def test_archive_checksums_can_be_verified_without_model_dependencies(tmp_path):
    path = tmp_path / "fixture.zip"
    manifest = make_archive(path)
    assert verify_package(path) == manifest
    script = """
import importlib.abc
import sys
class NoAnalytics(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'mlflow', 'evidently', 'sklearn', 'numpy', 'pandas', 'sqlalchemy'}:
            raise AssertionError('Archive verification imported analytics: ' + fullname)
sys.meta_path.insert(0, NoAnalytics())
from pathlib import Path
from steel_energy_mlops.release_archive import verify_package
assert verify_package(Path(sys.argv[1]))['source_commit'] == 'a' * 40
"""
    root = Path(__file__).resolve().parents[1]
    environment = {**os.environ, "PYTHONPATH": str(root / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")}
    result = subprocess.run([sys.executable, "-c", script, str(path)], env=environment,
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stdout + result.stderr
