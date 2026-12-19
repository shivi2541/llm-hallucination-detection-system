"""Pytest path configuration so backend modules and dataset helpers import cleanly."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
DATASETS_DIR = PROJECT_ROOT / "datasets"

for path in (BACKEND_DIR, DATASETS_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)
