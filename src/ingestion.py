"""
ingestion.py
"""

import json
from pathlib import Path

import pandas as pd
import requests

from src.utils import DATA_RAW, logger, save_snapshot

# ==========================================================
# CONFIG
# ==========================================================

USE_LOCAL_FILES = True

CROPS_URL = "https://your-url/crops.csv"
MATERIALS_URL = "https://your-url/materials.json"

# ==========================================================
# CROPS
# ==========================================================

def ingest_crops() -> pd.DataFrame:
    path = DATA_RAW / "crops.csv"

    if USE_LOCAL_FILES:
        logger.info("Loading crops.csv from local file")
        df = pd.read_csv(path)

    else:
        logger.info("Downloading crops.csv from URL")

        response = requests.get(CROPS_URL, timeout=30)
        response.raise_for_status()

        with open(path, "wb") as f:
            f.write(response.content)

        df = pd.read_csv(path)

    save_snapshot(df, "crops_raw")
    logger.info(f"Crops shape: {df.shape}")

    return df

# ==========================================================
# MATERIALS
# ==========================================================

def ingest_materials() -> pd.DataFrame:
    path = DATA_RAW / "materials.json"

    if USE_LOCAL_FILES:
        logger.info("Loading materials.json from local file")

        with open(path, "r") as f:
            records = json.load(f)

    else:
        logger.info("Downloading materials.json from URL")

        response = requests.get(MATERIALS_URL, timeout=30)
        response.raise_for_status()

        records = response.json()

        with open(path, "w") as f:
            json.dump(records, f, indent=2)

    df = pd.DataFrame(records)

    save_snapshot(df, "materials_raw")
    logger.info(f"Materials shape: {df.shape}")

    return df

# ==========================================================
# ENTRYPOINT
# ==========================================================

def run():
    logger.info("=== STAGE 1: Ingestion ===")

    crops = ingest_crops()
    materials = ingest_materials()

    return crops, materials


if __name__ == "__main__":
    crops, materials = run()

    print(crops.head())
    print(materials.head())