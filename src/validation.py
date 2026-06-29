"""
validation.py — automated data quality validation (gate-then-grade).

Two-tier design
---------------
TIER 1 — Hard validity gate (NEW)
    Physically/logically impossible values (e.g. heat_tolerance_C = -3,
    band_gap < 0, density <= 0) are REJECTED and quarantined with a
    per-row reason. They never reach the scorer, so an impossible record
    can no longer earn a high quality_score.

TIER 2 — Soft quality grade (unchanged scoring)
    Only records that pass the gate are graded on:
      1. Missing values      → completeness_score
      2. Schema / dtype      → schema_compliance_score
      3. Outliers            → modified-Z, IQR, Isolation Forest → outlier_score
      4. Cross-field rules   → consistency_score

Final per-record quality_score (0-1) for valid rows:
    0.25 * completeness + 0.25 * outlier + 0.25 * schema + 0.25 * consistency
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.utils import logger, save_csv, DATA_PROCESSED

# ── Schema definitions ────────────────────────────────────────────────────────

CROP_SCHEMA = {
    "id":                    str,
    "name":                  str,
    "species":               str,
    "yield_tons_per_ha":     float,
    "water_requirement_mm":  float,
    "heat_tolerance_C":      float,
    "growing_days":          float,
    "soil_type":             str,
    "region":                str,
    "description":           str,
    "drought_tolerance_score": float,
    "nutrient_use_efficiency": float,
}

MATERIALS_SCHEMA = {
    "material_id":               str,
    "formula_pretty":            str,
    "band_gap":                  float,
    "density":                   float,
    "formation_energy_per_atom": float,
    "crystal_system":            str,
    "nsites":                    float,
    "energy_above_hull":         float,
    "is_stable":                 object,
}

CROP_NUMERIC      = ["yield_tons_per_ha", "water_requirement_mm",
                     "heat_tolerance_C", "growing_days"]
MATERIALS_NUMERIC = ["band_gap", "density", "formation_energy_per_atom",
                     "nsites", "energy_above_hull"]


# ── TIER 1: Hard validity constraints ─────────────────────────────────────────
# A constraint may declare:
#   "min" / "max"                  inclusive numeric bounds
#   "exclusive_min" / "exclusive_max"  make the bound strict (> / <)
#   "allowed"                      set of permitted categorical values
# A row failing ANY active constraint is rejected (quarantined), not scored.

CROP_CONSTRAINTS = {
    "yield_tons_per_ha":       {"min": 0,   "max": 30},
    "water_requirement_mm":    {"min": 0,   "max": 4000},
    "heat_tolerance_C":        {"min": 5,   "max": 60},
    "growing_days":            {"min": 20,  "max": 400},
    "drought_tolerance_score": {"min": 0,   "max": 1},
    "nutrient_use_efficiency": {"min": 0,   "max": 1},
    # Categorical gate — the mechanism is ready, but populate the vocabulary
    # from YOUR data before enabling, or you may reject valid rows:
    # "soil_type": {"allowed": {"loam", "clay", "sandy", "silt", "peat", "chalk"}},
}

MATERIALS_CONSTRAINTS = {
    "band_gap":          {"min": 0},                          # eV, non-negative
    "density":           {"min": 0, "exclusive_min": True},   # must be > 0
    "energy_above_hull": {"min": 0},                          # >= 0 by definition
    "nsites":            {"min": 1},                          # at least one site
    "crystal_system":    {"allowed": {                        # the 7 crystal systems
        "triclinic", "monoclinic", "orthorhombic", "tetragonal",
        "trigonal", "hexagonal", "cubic",
    }},
}


def hard_validity(df: pd.DataFrame, constraints: dict, label: str = ""
                  ) -> tuple[pd.Series, pd.Series]:
    """
    Apply impossibility constraints.

    Returns
    -------
    is_valid : bool Series   True = row passes every active constraint
    reasons  : str  Series   "; "-joined names of the columns that failed
    """
    viol = pd.DataFrame(False, index=df.index, columns=list(constraints))

    for col, rule in constraints.items():
        if col not in df.columns:
            continue
        raw = df[col]
        bad = pd.Series(False, index=df.index)

        if "min" in rule or "max" in rule:
            num = pd.to_numeric(raw, errors="coerce")   # non-numeric -> NaN -> ignored here
            present = num.notna()
            if "min" in rule:
                op = (num <= rule["min"]) if rule.get("exclusive_min") else (num < rule["min"])
                bad |= present & op
            if "max" in rule:
                op = (num >= rule["max"]) if rule.get("exclusive_max") else (num > rule["max"])
                bad |= present & op

        if "allowed" in rule:
            present_c = raw.notna()
            bad |= present_c & ~raw.isin(rule["allowed"])

        viol[col] = bad

    is_valid = ~viol.any(axis=1)
    reasons  = viol.apply(lambda r: "; ".join(viol.columns[r.values]), axis=1)

    n_bad = int((~is_valid).sum())
    pct   = (n_bad / len(df) * 100) if len(df) else 0.0
    logger.info(f"[{label}] hard validity — {n_bad}/{len(df)} rejected ({pct:.1f}%)")
    return is_valid, reasons


# ── TIER 2: Individual scorers ────────────────────────────────────────────────

def completeness_score(df: pd.DataFrame) -> pd.Series:
    """Fraction of non-null fields per row (0-1)."""
    return df.notna().mean(axis=1)


def schema_compliance_score(df: pd.DataFrame, schema: dict) -> pd.Series:
    """
    Fraction of schema columns whose value is castable to the expected type.
    Vectorised (no iterrows). Nulls count as compatible; missing columns
    lower the score (denominator stays len(schema)).

    NOTE: for `str`-typed columns this is necessarily a no-op — anything is
    castable to str — which is exactly why bad string values are caught by the
    categorical "allowed" sets in the hard-validity gate, not here.
    """
    total = len(schema)
    if total == 0:
        return pd.Series(1.0, index=df.index)

    ok_sum = pd.Series(0.0, index=df.index)
    for col, expected in schema.items():
        if col not in df.columns:
            continue
        s = df[col]
        notna = s.notna()
        if expected in (float, int):
            castable = pd.to_numeric(s, errors="coerce").notna()
            compatible = (~notna) | castable
        else:
            compatible = pd.Series(True, index=df.index)   # str/object: always castable
        ok_sum += compatible.astype(float)

    return ok_sum / total


def _numeric_frame(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """
    Coerce numeric_cols to real floats for statistical scoring.

    The source columns may be object-dtype because the raw data contains
    type-violating junk (e.g. 'hello' in water_requirement_mm). Such values
    become NaN here and are filled with the column median, so the outlier
    math never sees strings. The ORIGINAL df is untouched, so datatype_report
    and schema_compliance_score still see and flag those bad values.
    """
    sub = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    sub = sub.fillna(sub.median())
    return sub.fillna(0.0)          # guard: an all-junk column has NaN median


def zscore_outlier_flags(df: pd.DataFrame, numeric_cols: list[str],
                         threshold: float = 3.5) -> pd.Series:
    """
    1 = outlier, 0 = clean, using the MODIFIED z-score (median + MAD).
    Robust: mean/std are themselves distorted by outliers, so this replaces
    the classic z-score. Constant columns (MAD = 0) flag nothing.
    """
    sub = _numeric_frame(df, numeric_cols)
    med = sub.median()
    mad = (sub - med).abs().median().replace(0, np.nan)
    modified_z = 0.6745 * (sub - med).abs() / mad          # 0.6745 = Iglewicz–Hoaglin const
    flags = (modified_z > threshold).any(axis=1)
    return pd.Series(flags.fillna(False).astype(int), index=df.index)


def iqr_outlier_flags(df: pd.DataFrame, numeric_cols: list[str]) -> pd.Series:
    """1 = outlier by IQR fence, 0 = clean."""
    sub   = _numeric_frame(df, numeric_cols)
    flags = pd.Series(0, index=df.index)
    for col in numeric_cols:
        q1, q3 = sub[col].quantile(0.25), sub[col].quantile(0.75)
        iqr = q3 - q1
        flags |= ((sub[col] < q1 - 1.5 * iqr) | (sub[col] > q3 + 1.5 * iqr)).astype(int)
    return flags


def isolation_forest_flags(df: pd.DataFrame, numeric_cols: list[str],
                            contamination: float = 0.05) -> pd.Series:
    """1 = outlier by Isolation Forest, 0 = clean."""
    sub = _numeric_frame(df, numeric_cols)
    preds = IsolationForest(contamination=contamination, random_state=42).fit_predict(sub)
    return pd.Series((preds == -1).astype(int), index=df.index)


def outlier_score(df: pd.DataFrame, numeric_cols: list[str]) -> pd.Series:
    """
    Combined outlier score: 1.0 = no outlier detected (good), 0.0 = all methods agree.
    Severity = mean of three method votes; outlier_score = 1 - severity.
    """
    z   = zscore_outlier_flags(df, numeric_cols)
    iqr = iqr_outlier_flags(df, numeric_cols)
    iso = isolation_forest_flags(df, numeric_cols)
    severity = (z + iqr + iso) / 3.0
    return 1.0 - severity


def consistency_score_crops(df: pd.DataFrame) -> pd.Series:
    """
    Soft cross-field consistency for crops.

    Hard impossibilities (out-of-range temps/yields/days) are already removed by
    the gate, so this now mainly grades borderline / softer cues among survivors.
    """
    scores = pd.Series(1.0, index=df.index)

    def col(name):
        return pd.to_numeric(df[name], errors="coerce")

    if "yield_tons_per_ha" in df.columns:
        y = col("yield_tons_per_ha")
        bad_yield = y.notna() & ((y < 0) | (y > 30))
        scores -= bad_yield.astype(float) * 0.4

    if "growing_days" in df.columns:
        d = col("growing_days")
        bad_days = d.notna() & ((d < 20) | (d > 400))
        scores -= bad_days.astype(float) * 0.3

    if "heat_tolerance_C" in df.columns:
        h = col("heat_tolerance_C")
        bad_heat = h.notna() & ((h < 5) | (h > 60))
        scores -= bad_heat.astype(float) * 0.3

    return scores.clip(0, 1)


def consistency_score_materials(df: pd.DataFrame) -> pd.Series:
    """Soft cross-field consistency for materials."""
    scores = pd.Series(1.0, index=df.index)

    if "band_gap" in df.columns:
        bg = pd.to_numeric(df["band_gap"], errors="coerce")
        bad_bg = bg.notna() & (bg < 0)
        scores -= bad_bg.astype(float) * 0.5

    if "density" in df.columns:
        d = pd.to_numeric(df["density"], errors="coerce")
        bad_d = d.notna() & (d <= 0)
        scores -= bad_d.astype(float) * 0.5

    return scores.clip(0, 1)


# ── Datatype report ───────────────────────────────────────────────────────────
# Defined ABOVE run()/__main__ so running this file directly no longer NameErrors.

def datatype_report(df: pd.DataFrame, schema: dict, label: str) -> pd.DataFrame:
    """
    For every column in the schema, count non-null values that cannot be cast
    to the expected type.

    Columns: column | expected_type | actual_dtype | bad_count | bad_pct | examples
    """
    rows = []
    for col, expected in schema.items():
        if col not in df.columns:
            rows.append({
                "column":        col,
                "expected_type": expected.__name__,
                "actual_dtype":  "MISSING COLUMN",
                "bad_count":     len(df),
                "bad_pct":       1.0,
                "examples":      "column absent",
            })
            continue

        actual_dtype = str(df[col].dtype)
        non_null     = df[col].dropna()
        bad_vals     = []
        for val in non_null:
            try:
                expected(val)
            except (ValueError, TypeError):
                bad_vals.append(val)

        bad_count = len(bad_vals)
        bad_pct   = bad_count / len(df) if len(df) > 0 else 0.0
        examples  = ", ".join(str(v) for v in bad_vals[:3]) if bad_vals else "—"

        rows.append({
            "column":        col,
            "expected_type": expected.__name__,
            "actual_dtype":  actual_dtype,
            "bad_count":     bad_count,
            "bad_pct":       round(bad_pct, 4),
            "examples":      examples,
        })

    report = pd.DataFrame(rows)
    total_bad = int(report["bad_count"].sum())
    logger.info(f"[{label}] datatype violations: {total_bad} across "
                f"{int((report['bad_count'] > 0).sum())} columns")
    return report


# ── Master quality scorer (grades survivors only) ─────────────────────────────

_SCORE_COLS = ["_completeness", "_schema", "_outlier", "_consistency", "quality_score"]


def compute_quality_scores(df: pd.DataFrame, domain: str) -> pd.DataFrame:
    """Add per-record quality_score and component columns. domain: 'crops'|'materials'."""
    df = df.copy()

    if len(df) == 0:   # nothing survived the gate — return empty, typed columns
        for c in _SCORE_COLS:
            df[c] = pd.Series(dtype=float)
        df["is_outlier"] = pd.Series(dtype=int)
        return df

    schema      = CROP_SCHEMA      if domain == "crops" else MATERIALS_SCHEMA
    numeric_col = CROP_NUMERIC     if domain == "crops" else MATERIALS_NUMERIC
    cons_fn     = consistency_score_crops if domain == "crops" else consistency_score_materials

    df["_completeness"] = completeness_score(df)
    df["_schema"]       = schema_compliance_score(df, schema)
    df["_outlier"]      = outlier_score(df, numeric_col)
    df["_consistency"]  = cons_fn(df)

    df["quality_score"] = (
        0.25 * df["_completeness"] +
        0.25 * df["_outlier"]      +
        0.25 * df["_schema"]       +
        0.25 * df["_consistency"]
    ).round(4)

    df["is_outlier"] = (df["_outlier"] < 0.5).astype(int)

    logger.info(
        f"[{domain}] quality scores — "
        f"mean={df['quality_score'].mean():.3f}  "
        f"outliers={df['is_outlier'].sum()}"
    )
    return df


# ── Duplicate removal ─────────────────────────────────────────────────────────

def drop_duplicates(df: pd.DataFrame, subset: list[str] | None = None,
                    label: str = "") -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates(subset=subset).reset_index(drop=True)
    removed = before - len(df)
    logger.info(f"[{label}] Dropped {removed} duplicate rows → {len(df)} remain")
    return df


# ── Numeric dtype coercion ────────────────────────────────────────────────────

def coerce_numeric_dtypes(df: pd.DataFrame, schema: dict) -> pd.DataFrame:
    """
    Convert every schema column typed float/int to real numeric dtype.

    Type-violating junk (e.g. 'hello', 'b') becomes NaN here. Call this ONLY
    after datatype_report has run, so the report still sees and names the raw
    bad values. Once coerced, the NaNs are filled by Stage 3 imputation, and
    every downstream stage receives clean float columns — no stage past this
    point ever sees a string in a numeric field again.
    """
    df = df.copy()
    coerced = []
    for col, expected in schema.items():
        if expected in (float, int) and col in df.columns:
            before_obj = df[col].dtype == object
            df[col] = pd.to_numeric(df[col], errors="coerce")
            if before_obj:
                coerced.append(col)
    if coerced:
        logger.info(f"  coerced to numeric: {coerced}")
    return df


# ── Entrypoint ────────────────────────────────────────────────────────────────

def run(crops: pd.DataFrame, materials: pd.DataFrame
        ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame,
                   pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Returns (NOTE: signature extended from 4 → 6 outputs)
    -------
    crops, materials           : VALID DataFrames with quality scores
    crop_dtype_report          : per-column datatype violation summary
    mat_dtype_report           : per-column datatype violation summary
    crops_quarantine           : rejected crop rows + 'reject_reason'
    materials_quarantine       : rejected material rows + 'reject_reason'
    """
    logger.info("=== STAGE 2: Validation ===")

    crops     = drop_duplicates(crops, subset=["name", "region", "soil_type"], label="crops")
    materials = drop_duplicates(materials, subset=["material_id"], label="materials")

    # ── TIER 1: gate ──────────────────────────────────────────────────────────
    crop_valid, crop_reasons = hard_validity(crops,     CROP_CONSTRAINTS,      "crops")
    mat_valid,  mat_reasons  = hard_validity(materials, MATERIALS_CONSTRAINTS, "materials")

    crops_quarantine = crops[~crop_valid].copy()
    crops_quarantine["reject_reason"] = crop_reasons[~crop_valid]
    materials_quarantine = materials[~mat_valid].copy()
    materials_quarantine["reject_reason"] = mat_reasons[~mat_valid]

    crops     = crops[crop_valid].reset_index(drop=True)
    materials = materials[mat_valid].reset_index(drop=True)

    # ── TIER 2: grade survivors ───────────────────────────────────────────────
    crops     = compute_quality_scores(crops,     domain="crops")
    materials = compute_quality_scores(materials, domain="materials")

    crop_dtype_rep = datatype_report(crops,     CROP_SCHEMA,      "crops")
    mat_dtype_rep  = datatype_report(materials, MATERIALS_SCHEMA, "materials")

    # ── Hand clean dtypes downstream ──────────────────────────────────────────
    # AFTER the reports above (which need to see the raw junk to flag it),
    # turn type-violating strings into NaN so every later stage gets floats.
    crops     = coerce_numeric_dtypes(crops,     CROP_SCHEMA)
    materials = coerce_numeric_dtypes(materials, MATERIALS_SCHEMA)

    # Optional audit trail — confirm your save_csv signature before enabling:
    # if len(crops_quarantine):
    #     save_csv(crops_quarantine,     DATA_PROCESSED / "crops_quarantine.csv")
    # if len(materials_quarantine):
    #     save_csv(materials_quarantine, DATA_PROCESSED / "materials_quarantine.csv")

    return (crops, materials, crop_dtype_rep, mat_dtype_rep,
            crops_quarantine, materials_quarantine)


if __name__ == "__main__":
    from src.ingestion import run as ingest
    c, m = ingest()
    c, m, cdr, mdr, cq, mq = run(c, m)

    print(c[["name", "quality_score", "is_outlier"]].head())
    print(m[["formula_pretty", "quality_score", "is_outlier"]].head())

    print(f"\nQuarantined — crops: {len(cq)}, materials: {len(mq)}")
    if len(cq):
        print(cq[["name", "reject_reason"]].head())

    print("\nCrop datatype issues:")
    print(cdr[cdr["bad_count"] > 0])