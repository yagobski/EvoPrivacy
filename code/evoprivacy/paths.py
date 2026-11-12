"""Shared artifact locations; legacy evidence is never mixed with current runs."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(os.environ.get("EVOPRIVACY_RESULTS", ROOT / "results/current"))
CACHE = Path(os.environ.get("EVOPRIVACY_CACHE", ROOT / "data/cache"))
RESULTS.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
