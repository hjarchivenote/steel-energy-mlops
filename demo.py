"""Thin standard-library launcher; application logic lives in src/."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from steel_energy_mlops.demo_cli import main  # noqa: E402 -- load the bundled source without installing analytics.

if __name__ == "__main__":
    raise SystemExit(main())
