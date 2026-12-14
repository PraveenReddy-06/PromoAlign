"""Prepare the synthetic demo on the first launch of a clean checkout."""

import os
import subprocess
import sys
import threading
from pathlib import Path
from tempfile import TemporaryDirectory

from config import ROOT

_REQUIRED = (
    "raw/products.csv", "raw/stores.csv", "inventory.csv", "forecast.csv",
    "profiles.csv.gz", "contacts.csv", "repeat.csv", "panel.csv.gz",
    "quality.json", "models.joblib",
)
_STEPS = ("data.py", "preprocess.py", "models.py")
_LOCK = threading.Lock()


def _demo_ready(path):
    return all((path / name).is_file() for name in _REQUIRED)


def prepare_demo(path):
    """Reuse an existing demo, or build a complete one before installing it."""
    path = Path(path).resolve()
    with _LOCK:
        if _demo_ready(path):
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="promoalign-build-", dir=path.parent) as directory:
            staging = Path(directory) / "workspace"
            # Separate processes release memory after each preparation step.
            for script in _STEPS:
                print(f"Preparing PromoAlign demo: {script}", flush=True)
                subprocess.run(
                    [sys.executable, "-u", str(ROOT / script), "--path", str(staging)],
                    cwd=ROOT, check=True,
                )
            if not _demo_ready(staging):
                raise RuntimeError("The demo preparation did not produce the required files.")
            if not path.exists():
                staging.replace(path)
            else:
                # An incomplete install may already contain saved campaigns.
                for source in sorted(staging.rglob("*"), key=lambda file: file.name == "models.joblib"):
                    if source.is_file():
                        destination = path / source.relative_to(staging)
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(source, destination)
