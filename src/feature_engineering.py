"""
feature_engineering.py — derive domain-specific features.

Crops (≥5 new features)
-----------------------
1.  yield_per_water          : yield_tons_per_ha / water_requirement_mm
2.  heat_tolerance_index     : heat_tolerance_C / growing_days  (heat stress per day)
3.  water_use_efficiency     : yield_tons_per_ha / (water_requirement_mm / 1000)
4.  growth_rate_index        : yield_tons_per_ha / growing_days
5.  climate_stress_score     : composite aridity + heat stress normalised to 0-1
6.  log_water_requirement    : log1p transform (reduces skew for ML)
7.  is_short_season          : binary flag, growing_days < 90

Materials (≥5 new features)
----------------------------
1.  strength_to_weight_ratio  : proxy via formation_energy_per_atom / density
2.  thermal_stability_score   : 1 / (1 + energy_above_hull)   → 1 = most stable
3.  electronic_character      : categorical — metal / semiconductor / insulator
4.  atom_density              : nsites / density
5.  stability_band_gap_product: thermal_stability_score * band_gap
6.  log_density               : log1p(density)
"""

import numpy as np
import pandas as pd

from src.utils import logger


# ── Crop features ─────────────────────────────────────────────────────────────

def engineer_crop_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    eps = 1e-6   # avoid div-by-zero

    df["yield_per_water"] = (
        df["yield_tons_per_ha"] / (df["water_requirement_mm"] + eps)
    ).round(6)

    df["heat_tolerance_index"] = (
        df["heat_tolerance_C"] / (df["growing_days"] + eps)
    ).round(6)

    df["water_use_efficiency"] = (
        df["yield_tons_per_ha"] / ((df["water_requirement_mm"] / 1000) + eps)
    ).round(4)

    df["growth_rate_index"] = (
        df["yield_tons_per_ha"] / (df["growing_days"] + eps)
    ).round(6)

    # climate stress: normalise heat_tolerance_C (higher = more heat tolerant = lower stress)
    # and water_requirement_mm (higher water need = higher stress in arid conditions)
    ht_norm   = (df["heat_tolerance_C"]    - df["heat_tolerance_C"].min()) / \
                (df["heat_tolerance_C"].max() - df["heat_tolerance_C"].min() + eps)
    wr_norm   = (df["water_requirement_mm"] - df["water_requirement_mm"].min()) / \
                (df["water_requirement_mm"].max() - df["water_requirement_mm"].min() + eps)
    df["climate_stress_score"] = ((1 - ht_norm) * 0.5 + wr_norm * 0.5).round(4)

    df["log_water_requirement"] = np.log1p(df["water_requirement_mm"]).round(4)

    df["is_short_season"] = (df["growing_days"] < 90).astype(int)

    new_cols = ["yield_per_water", "heat_tolerance_index", "water_use_efficiency",
                "growth_rate_index", "climate_stress_score",
                "log_water_requirement", "is_short_season"]
    logger.info(f"[crops] engineered {len(new_cols)} new features: {new_cols}")
    return df


# ── Materials features ────────────────────────────────────────────────────────

def _electronic_character(band_gap: float) -> str:
    if pd.isna(band_gap):
        return "unknown"
    if band_gap < 0.1:
        return "metal"
    elif band_gap < 3.0:
        return "semiconductor"
    else:
        return "insulator"


def engineer_materials_features(df: pd.DataFrame) -> pd.DataFrame:
    df  = df.copy()
    eps = 1e-6

    df["strength_to_weight_ratio"] = (
        df["formation_energy_per_atom"].abs() / (df["density"] + eps)
    ).round(6)

    df["thermal_stability_score"] = (
        1.0 / (1.0 + df["energy_above_hull"].fillna(1.0))
    ).round(6)

    df["electronic_character"] = df["band_gap"].apply(_electronic_character)

    df["atom_density"] = (
        df["nsites"] / (df["density"] + eps)
    ).round(6)

    df["stability_band_gap_product"] = (
        df["thermal_stability_score"] * df["band_gap"].fillna(0)
    ).round(6)

    df["log_density"] = np.log1p(df["density"].fillna(0)).round(4)

    new_cols = ["strength_to_weight_ratio", "thermal_stability_score",
                "electronic_character", "atom_density",
                "stability_band_gap_product", "log_density"]
    logger.info(f"[materials] engineered {len(new_cols)} new features: {new_cols}")
    return df


# ── Entrypoint ────────────────────────────────────────────────────────────────

def run(crops: pd.DataFrame,
        materials: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("=== STAGE 4: Feature Engineering ===")
    crops     = engineer_crop_features(crops)
    materials = engineer_materials_features(materials)
    return crops, materials


if __name__ == "__main__":
    from src.ingestion         import run as ingest
    from src.validation        import run as validate
    from src.imputation        import run as impute
    c, m      = ingest()
    c, m      = validate(c, m)
    c, m, *_  = impute(c, m)
    c, m      = run(c, m)
    print(c[["name", "yield_per_water", "heat_tolerance_index",
             "climate_stress_score"]].head())
    print(m[["formula_pretty", "thermal_stability_score",
             "electronic_character"]].head())