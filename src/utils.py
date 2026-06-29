"""
utils.py — shared helpers used across all pipeline stages.
"""

import os
import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pranag")


# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW       = ROOT / "data" / "raw"
DATA_EXTERNAL  = ROOT / "data" / "external"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_VERSIONED = ROOT / "data" / "versioned"
MODELS_DIR     = ROOT / "models"
INDEX_DIR      = ROOT / "index"
REPORTS_DIR    = ROOT / "reports"
FIGURES_DIR    = REPORTS_DIR / "figures"

for _p in [DATA_RAW, DATA_EXTERNAL, DATA_PROCESSED, DATA_VERSIONED,
           MODELS_DIR, INDEX_DIR, REPORTS_DIR, FIGURES_DIR]:
    _p.mkdir(parents=True, exist_ok=True)


# ── Data versioning ───────────────────────────────────────────────────────────

def save_snapshot(df: pd.DataFrame, name: str) -> Path:
    """Save a timestamped snapshot of a DataFrame to data/versioned/."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = DATA_VERSIONED / f"{name}_{ts}.csv"
    df.to_csv(path, index=False)
    logger.info(f"Snapshot saved → {path.name}")
    return path


def load_latest_snapshot(name: str) -> pd.DataFrame | None:
    """Load the most recent snapshot matching a name prefix."""
    snapshots = sorted(DATA_VERSIONED.glob(f"{name}_*.csv"))
    if not snapshots:
        logger.warning(f"No snapshots found for '{name}'")
        return None
    path = snapshots[-1]
    logger.info(f"Loading snapshot → {path.name}")
    return pd.read_csv(path)


# ── Generic I/O ───────────────────────────────────────────────────────────────

def load_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    logger.info(f"Loaded CSV  {Path(path).name}  →  {df.shape}")
    return df


def load_json(path: str | Path) -> list[dict]:
    with open(path) as f:
        data = json.load(f)
    logger.info(f"Loaded JSON {Path(path).name}  →  {len(data)} records")
    return data


def save_csv(df: pd.DataFrame, path: str | Path) -> None:
    df.to_csv(path, index=False)
    logger.info(f"Saved  CSV  {Path(path).name}  →  {df.shape}")


# ── Misc helpers ──────────────────────────────────────────────────────────────

def summarise(df: pd.DataFrame, label: str = "") -> None:
    """Print a quick shape / null / dtype summary."""
    tag = f"[{label}] " if label else ""
    print(f"\n{tag}shape      : {df.shape}")
    print(f"{tag}nulls      :\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    print(f"{tag}dtypes     :\n{df.dtypes}\n")