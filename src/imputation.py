"""
imputation.py — missing value imputation with benchmarking.

Methods
-------
Statistical : mean / median per column
ML-based    : KNN imputation, RandomForest imputation

Benchmark   : artificially mask 10% of values, impute, compare RMSE.
              Best method is applied to the real dataset.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import LabelEncoder

from src.utils import logger, save_csv, DATA_PROCESSED

# columns to impute per domain
# NOTE: drought_tolerance_score and nutrient_use_efficiency are intentionally
# excluded here — they are handled exclusively by enrichment.py (Stage 5)
# which trains a supervised RF model to predict them. Including them here
# would cause both stages to fill the same columns, making enrichment redundant.
CROP_TARGETS      = ["yield_tons_per_ha", "water_requirement_mm",
                     "heat_tolerance_C", "growing_days"]
MATERIALS_TARGETS = ["band_gap", "density", "formation_energy_per_atom",
                     "nsites", "energy_above_hull"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _numeric_only(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Return sub-DataFrame of the target columns (must all be numeric)."""
    present = [c for c in cols if c in df.columns]
    return df[present].apply(pd.to_numeric, errors="coerce")
  


# ── Statistical imputers ──────────────────────────────────────────────────────

def impute_mean(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    sub = _numeric_only(df, cols)
    imp = SimpleImputer(strategy="mean")
    df[sub.columns] = imp.fit_transform(sub)
    return df


def impute_median(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    sub = _numeric_only(df, cols)
    imp = SimpleImputer(strategy="median")
    df[sub.columns] = imp.fit_transform(sub)
    return df


# ── ML imputers ───────────────────────────────────────────────────────────────

def impute_knn(df: pd.DataFrame, cols: list[str], k: int = 5) -> pd.DataFrame:
    sub = _numeric_only(df, cols)
    imp = KNNImputer(n_neighbors=k)
    df[sub.columns] = imp.fit_transform(sub)
    return df


def impute_random_forest(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """
    Iterative RF imputation:
    For each column with nulls, train an RF on the other columns and predict.
    """
    sub    = _numeric_only(df, cols)
    filled = sub.copy()

    # initial fill with median so we can train
    med_imp = SimpleImputer(strategy="median")
    filled_init = pd.DataFrame(med_imp.fit_transform(filled),
                               columns=filled.columns, index=filled.index)

    for col in filled.columns:
        null_mask = sub[col].isna()
        if null_mask.sum() == 0:
            continue

        feature_cols = [c for c in filled.columns if c != col]
        X_train = filled_init.loc[~null_mask, feature_cols]
        y_train = filled_init.loc[~null_mask, col]
        X_pred  = filled_init.loc[null_mask,  feature_cols]

        rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train)
        filled.loc[null_mask, col] = rf.predict(X_pred)

    df[filled.columns] = filled
    return df


# ── Benchmark ─────────────────────────────────────────────────────────────────

def benchmark_imputers(df: pd.DataFrame, cols: list[str],
                       mask_frac: float = 0.10) -> dict[str, float]:
    """
    Artificially mask mask_frac of values, impute with each method, report RMSE.
    Returns dict {method_name: rmse}.
    """
    sub   = _numeric_only(df, cols).dropna()   # ground truth: complete rows only
    if len(sub) < 20:
        logger.warning("Too few complete rows to benchmark — skipping")
        return {}

    rng  = np.random.default_rng(0)
    mask = rng.random(sub.shape) < mask_frac
    masked = sub.copy().astype(float)
    masked[mask] = np.nan

    results = {}

    def _rmse(original, imputed):
        orig_vals = original.values[mask]
        imp_vals  = imputed.values[mask]
        return np.sqrt(mean_squared_error(orig_vals, imp_vals))

    def _try(name, fn, *args, **kwargs):
        tmp = masked.copy()
        tmp = fn(pd.DataFrame(tmp, columns=sub.columns), list(sub.columns), *args, **kwargs)
        rmse = _rmse(sub, tmp[sub.columns])
        results[name] = round(rmse, 4)
        logger.info(f"  {name:<25} RMSE = {rmse:.4f}")

    logger.info("Benchmarking imputers ...")
    _try("mean",          impute_mean)
    _try("median",        impute_median)
    _try("knn_k5",        impute_knn,           k=5)
    _try("random_forest", impute_random_forest)

    best = min(results, key=results.get)
    logger.info(f"Best imputer: {best}  (RMSE={results[best]})")
    return results


# ── Apply best imputer ────────────────────────────────────────────────────────

def apply_best_imputer(df: pd.DataFrame, cols: list[str],
                       benchmark_results: dict) -> pd.DataFrame:
    """Apply whichever method won the benchmark."""
    if not benchmark_results:
        return impute_median(df, cols)

    best = min(benchmark_results, key=benchmark_results.get)
    logger.info(f"Applying best imputer: {best}")

    if best == "mean":
        return impute_mean(df, cols)
    elif best == "median":
        return impute_median(df, cols)
    elif best.startswith("knn"):
        return impute_knn(df, cols)
    else:
        return impute_random_forest(df, cols)


# ── Entrypoint ────────────────────────────────────────────────────────────────

def run(crops: pd.DataFrame, materials: pd.DataFrame,
        ) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    logger.info("=== STAGE 3: Imputation ===")

    # Crops
    logger.info("--- Crops ---")
    crop_bench = benchmark_imputers(crops, CROP_TARGETS)
    crops      = apply_best_imputer(crops, CROP_TARGETS, crop_bench)

    # Materials
    logger.info("--- Materials ---")
    mat_bench  = benchmark_imputers(materials, MATERIALS_TARGETS)
    materials  = apply_best_imputer(materials, MATERIALS_TARGETS, mat_bench)

    present_crop = [c for c in CROP_TARGETS if c in crops.columns]
    present_mat  = [c for c in MATERIALS_TARGETS if c in materials.columns]
    logger.info(f"Crops    nulls after imputation: {crops[present_crop].isna().sum().sum()}")
    logger.info(f"Materials nulls after imputation: {materials[present_mat].isna().sum().sum()}")
    logger.info("Note: drought_tolerance_score & nutrient_use_efficiency "
                "are reserved for enrichment.py (Stage 5) to predict.")

    return crops, materials, crop_bench, mat_bench


if __name__ == "__main__":
    from src.ingestion  import run as ingest
    from src.validation import run as validate
    c, m = ingest()
    c, m = validate(c, m)
    c, m, cb, mb = run(c, m)
    print("Crop benchmark    :", cb)
    print("Materials benchmark:", mb)