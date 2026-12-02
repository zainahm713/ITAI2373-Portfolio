"""Paths and reproducible defaults for the offline demonstration."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "data/models"
RESULTS = ROOT / "data/results"
ARCHIVE = ROOT / "data/raw/briefs.json"
SEED = 42
TOPICS = 4
