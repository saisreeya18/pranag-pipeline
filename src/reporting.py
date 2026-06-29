"""
reporting.py — generate the HTML data quality report.

Sections
--------
1. Executive summary  (record counts, avg quality score, outliers)
2. Missing values     (bar chart + heatmap) — shown on RAW data so nulls are visible
3. Outlier box plots  — shown on RAW data so extreme values are visible
4. Quality score distribution — shown on validated data
5. Imputation benchmark comparison
6. Feature correlation heatmap — shown on cleaned data

KEY FIX:  build_report() now accepts raw_crops / raw_materials separately from
          the cleaned crops / materials.  The missing-value and outlier panels
          use the raw frames; the quality and correlation panels use the cleaned
          frames.  This way imputed values don't hide the original nulls.
"""

import base64
import io
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils import logger, REPORTS_DIR, FIGURES_DIR

plt.style.use("seaborn-v0_8-whitegrid")


# ── Figure helpers ────────────────────────────────────────────────────────────

def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode()
    plt.close(fig)
    return b64


def _img_tag(b64: str) -> str:
    if not b64:
        return "<p><em>No data available.</em></p>"
    return f'<img src="data:image/png;base64,{b64}" />'


# ── Plot 1: Missing value bar chart ──────────────────────────────────────────

def plot_missing_bar(df: pd.DataFrame, title: str) -> str:
    """
    Horizontal bar chart — fraction of nulls per column.
    Uses the RAW dataframe so imputed values don't hide missing data.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    all_cols   = df.columns.tolist()

    # count nulls in ALL columns (not just numeric)
    null_frac = df.isnull().mean().sort_values(ascending=False)
    null_frac = null_frac[null_frac > 0]

    if null_frac.empty:
        # draw a "no missing values" message instead of blank
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.text(0.5, 0.5, "✓  No missing values detected in raw data",
                ha="center", va="center", fontsize=13, color="#2d8a4e")
        ax.axis("off")
        ax.set_title(f"{title} — Missing Value Fractions (Raw Data)")
        return _fig_to_b64(fig)

    fig, ax = plt.subplots(figsize=(10, max(3, len(null_frac) * 0.45)))
    bars = null_frac.plot(kind="barh", ax=ax, color="#E05C5C", edgecolor="white")
    ax.set_xlabel("Missing fraction")
    ax.set_title(f"{title} — Missing Value Fractions  (raw data, before imputation)")
    ax.set_xlim(0, 1)
    for i, v in enumerate(null_frac.values):
        ax.text(v + 0.01, i, f"{v:.1%}", va="center", fontsize=8)
    fig.tight_layout()
    return _fig_to_b64(fig)


# ── Plot 2: Missingness heatmap ───────────────────────────────────────────────

def plot_missing_heatmap(df: pd.DataFrame, title: str,
                         max_rows: int = 300, max_cols: int = 20) -> str:
    """
    Record × column matrix where dark cells = missing.
    Sampled to max_rows so it stays readable.
    Uses the RAW dataframe.
    """
    # keep only columns that have at least one null
    cols_with_nulls = [c for c in df.columns if df[c].isnull().any()]
    if not cols_with_nulls:
        return ""

    cols = cols_with_nulls[:max_cols]
    sub  = df[cols]
    if len(sub) > max_rows:
        sub = sub.sample(max_rows, random_state=0).sort_index()

    mask = sub.isnull().to_numpy()
    if not mask.any():
        return ""

    fig, ax = plt.subplots(figsize=(max(8, 0.5 * len(cols)), 5))
    ax.imshow(mask, aspect="auto", cmap="Reds", interpolation="nearest",
              vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticks([])
    ax.set_xlabel("Columns")
    ax.set_ylabel(f"Records (sample of {len(sub):,})")
    ax.set_title(f"{title} — Missingness Pattern  (red = missing, raw data)")
    fig.tight_layout()
    return _fig_to_b64(fig)


# ── Plot 3: Outlier box plots ─────────────────────────────────────────────────

def plot_outlier_distribution(df: pd.DataFrame, numeric_cols: list,
                               title: str) -> str:
    """
    Box plots to visualise extreme values.
    Uses the RAW dataframe so injected outliers are visible.
    """
    cols = [c for c in numeric_cols if c in df.columns][:6]
    if not cols:
        return ""

    fig, axes = plt.subplots(1, len(cols), figsize=(3 * len(cols), 4))
    if len(cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, cols):
        data = pd.to_numeric(df[col], errors="coerce").dropna()
        if data.empty:
            ax.set_visible(False)
            continue
        ax.boxplot(data, vert=True, patch_artist=True,
                   boxprops=dict(facecolor="#A8D5BA"),
                   flierprops=dict(marker="o", color="#E05C5C",
                                   markersize=4, alpha=0.6))
        ax.set_title(col, fontsize=8)
        ax.tick_params(axis="x", labelbottom=False)

    fig.suptitle(f"{title} — Outlier Box Plots  (raw data, red dots = outliers)")
    fig.tight_layout()
    return _fig_to_b64(fig)


# ── Plot 4: Quality score distribution ───────────────────────────────────────

def plot_quality_distribution(df: pd.DataFrame, title: str) -> str:
    """Uses the VALIDATED (post-validation) dataframe — quality scores only exist there."""
    if "quality_score" not in df.columns:
        return ""
    data = df["quality_score"].dropna()
    if data.empty:
        return ""

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(data, bins=30, color="#5B8CDB", edgecolor="white")
    ax.axvline(data.mean(), color="red", linestyle="--",
               label=f"Mean = {data.mean():.3f}")
    ax.axvline(data.median(), color="green", linestyle=":",
               label=f"Median = {data.median():.3f}")
    ax.set_xlabel("Quality Score")
    ax.set_ylabel("Count")
    ax.set_title(f"{title} — Quality Score Distribution  (post-validation)")
    ax.legend()
    fig.tight_layout()
    return _fig_to_b64(fig)


# ── Plot 5: Imputation benchmark ─────────────────────────────────────────────

def _normalize_bench(bench):
    """
    Return (methods, rmses) from whatever benchmark_imputers() produced:
      - dict           {"mean": 219.25, "random_forest": 171.60, ...}
      - DataFrame      with method/imputer + rmse/score columns (any order)
      - Series         indexed by method name
      - list of pairs  [("mean", 219.25), ...]
    """
    if bench is None:
        return [], []

    if isinstance(bench, dict):
        return [str(k) for k in bench], [float(v) for v in bench.values()]

    if isinstance(bench, pd.DataFrame):
        if bench.empty:
            return [], []
        cols  = {c.lower(): c for c in bench.columns}
        m_col = cols.get("method") or cols.get("imputer") or bench.columns[0]
        r_col = cols.get("rmse")   or cols.get("score")   or bench.columns[1]
        return (bench[m_col].astype(str).tolist(),
                pd.to_numeric(bench[r_col], errors="coerce").tolist())

    if isinstance(bench, pd.Series):
        return [str(i) for i in bench.index], pd.to_numeric(bench, errors="coerce").tolist()

    methods, rmses = [], []
    for name, val in bench:
        methods.append(str(name))
        rmses.append(float(val))
    return methods, rmses


def plot_imputation_benchmark(bench, title: str) -> str:
    methods, rmses = _normalize_bench(bench)
    if not methods:
        return ""
    best_i  = int(np.nanargmin(rmses))
    colors  = ["#2d8a4e" if i == best_i else "#F5A623"
               for i in range(len(methods))]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(methods, rmses, color=colors, edgecolor="white")
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
    ax.set_ylabel("RMSE")
    ax.set_title(f"{title} — Imputation Method Comparison  (green = best)")
    plt.setp(ax.get_xticklabels(), rotation=15)
    fig.tight_layout()
    return _fig_to_b64(fig)


def _imputation_table(bench, label: str) -> str:
    """
    HTML table of RMSE per imputer next to the chart.
    The selected (lowest-RMSE) method is highlighted.
    """
    methods, rmses = _normalize_bench(bench)
    if not methods:
        return ""
    best_i = int(np.nanargmin(rmses))
    rows = ""
    for i, (m, r) in enumerate(zip(methods, rmses)):
        cls  = "good" if i == best_i else ""
        tick = " ✓ selected" if i == best_i else ""
        rows += (f"<tr><td class='{cls}'>{m}{tick}</td>"
                 f"<td class='{cls}'>{r:.4f}</td></tr>")
    return f"""
<table>
  <tr><th>{label} imputer</th><th>RMSE (lower = better)</th></tr>
  {rows}
</table>
"""


# ── Plot 6: Feature correlation ───────────────────────────────────────────────

def plot_correlation(df: pd.DataFrame, title: str) -> str:
    """Uses the CLEANED dataframe for correlation — cleaner signal."""
    numeric = df.select_dtypes(include=[np.number])
    # drop internal helper columns
    drop = [c for c in numeric.columns if c.startswith("_")]
    numeric = numeric.drop(columns=drop, errors="ignore")
    if numeric.shape[1] < 2:
        return ""

    corr = numeric.corr()
    size = min(corr.shape[0], 20)
    fig, ax = plt.subplots(figsize=(size + 2, size + 1))
    sns.heatmap(corr, ax=ax, cmap="coolwarm", center=0,
                annot=(corr.shape[0] <= 12), fmt=".2f",
                linewidths=0.5, square=True)
    ax.set_title(f"{title} — Feature Correlation  (cleaned data)")
    fig.tight_layout()
    return _fig_to_b64(fig)


# ── Missing value summary table ───────────────────────────────────────────────

def _missing_summary_table(raw: pd.DataFrame, cleaned: pd.DataFrame,
                            label: str) -> str:
    """
    Small HTML table showing per-column null counts:
      raw nulls | cleaned nulls | how many were filled
    Makes it obvious the imputation actually worked.
    """
    cols = [c for c in raw.columns
            if raw[c].isnull().any() or
               (c in cleaned.columns and cleaned[c].isnull().any())]
    if not cols:
        return "<p>No missing values found in raw data.</p>"

    rows = ""
    for col in sorted(cols):
        raw_n   = int(raw[col].isnull().sum())
        clean_n = int(cleaned[col].isnull().sum()) if col in cleaned.columns else raw_n
        filled  = raw_n - clean_n
        pct     = f"{raw_n / len(raw):.1%}"
        cls     = "bad" if raw_n / len(raw) > 0.2 else ("warn" if raw_n > 0 else "good")
        rows += (f"<tr>"
                 f"<td>{col}</td>"
                 f"<td class='{cls}'>{raw_n} ({pct})</td>"
                 f"<td>{clean_n}</td>"
                 f"<td>{'✓ ' + str(filled) if filled > 0 else '—'}</td>"
                 f"</tr>")

    return f"""
<table>
  <tr>
    <th>Column</th>
    <th>Nulls in raw data</th>
    <th>Nulls after imputation</th>
    <th>Values filled</th>
  </tr>
  {rows}
</table>
"""




# ── Datatype violation table ──────────────────────────────────────────────────

def _dtype_table(dtype_rep: pd.DataFrame, label: str) -> str:
    """
    Renders the datatype report from validation.py as an HTML table.
    Shows only columns — clean rows are greyed out so violations stand out.
    """
    if dtype_rep is None or dtype_rep.empty:
        return "<p><em>No datatype report available.</em></p>"

    rows_html = ""
    for _, row in dtype_rep.iterrows():
        bad = int(row["bad_count"])
        pct = float(row["bad_pct"])
        if bad == 0:
            cls     = "good"
            status  = "✓ OK"
        elif pct < 0.05:
            cls     = "warn"
            status  = f"⚠ {bad} values ({pct:.1%})"
        else:
            cls     = "bad"
            status  = f"✗ {bad} values ({pct:.1%})"

        rows_html += f"""<tr>
          <td>{row['column']}</td>
          <td><code>{row['expected_type']}</code></td>
          <td><code>{row['actual_dtype']}</code></td>
          <td class="{cls}">{status}</td>
          <td style="font-size:0.8em;color:#888">{row['examples']}</td>
        </tr>"""

    total_bad = int(dtype_rep["bad_count"].sum())
    summary   = (f"<p>Total datatype violations: <strong class='bad'>{total_bad}</strong> "
                 f"cells across {int((dtype_rep['bad_count']>0).sum())} columns.</p>"
                 if total_bad > 0
                 else "<p class='good'>✓ No datatype violations found.</p>")

    return f"""
{summary}
<table>
  <tr>
    <th>Column</th>
    <th>Expected type</th>
    <th>Actual dtype</th>
    <th>Violations</th>
    <th>Example bad values</th>
  </tr>
  {rows_html}
</table>
"""

# ── HTML template ─────────────────────────────────────────────────────────────

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>PRANA-G Data Quality Report</title>
<style>
  body   {{ font-family: 'Segoe UI', sans-serif; margin: 40px;
             background: #f9f9fb; color: #222; }}
  h1     {{ color: #1a3a5c; border-bottom: 3px solid #1a3a5c; padding-bottom: 8px; }}
  h2     {{ color: #2b6cb0; margin-top: 40px; }}
  h3     {{ color: #444; margin-top: 24px; }}
  .card  {{ background: white; border-radius: 8px; padding: 24px; margin: 20px 0;
             box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
  table  {{ border-collapse: collapse; width: 100%; margin-top: 10px; }}
  th     {{ background: #1a3a5c; color: white; padding: 8px 12px; text-align: left; }}
  td     {{ padding: 7px 12px; border-bottom: 1px solid #eee; }}
  tr:hover td {{ background: #f0f4ff; }}
  img    {{ max-width: 100%; border-radius: 6px; margin-top: 12px; }}
  .stat  {{ display: inline-block; margin: 8px 20px 8px 0; }}
  .stat .val {{ font-size: 2em; font-weight: bold; color: #2b6cb0; }}
  .stat .lbl {{ font-size: 0.85em; color: #666; }}
  .good  {{ color: #2d8a4e; font-weight: bold; }}
  .warn  {{ color: #c05c00; font-weight: bold; }}
  .bad   {{ color: #c0392b; font-weight: bold; }}
  .note  {{ background: #fff8e1; border-left: 4px solid #f5a623;
             padding: 10px 16px; margin: 12px 0; border-radius: 4px;
             font-size: 0.9em; color: #555; }}
</style>
</head>
<body>
<h1>🧬 PRANA-G Data Quality Report</h1>
<p style="color:#888;font-size:0.9em">
  Generated {generated_at} by the PRANA-G pipeline.
</p>

{summary_section}
{crops_section}
{materials_section}
{benchmark_section}
</body>
</html>
"""


def _quality_class(score: float) -> str:
    if score >= 0.85: return "good"
    if score >= 0.65: return "warn"
    return "bad"


# ── Main builder ──────────────────────────────────────────────────────────────

def build_report(crops: pd.DataFrame,
                 materials: pd.DataFrame,
                 crop_bench: dict,
                 mat_bench: dict,
                 raw_crops: pd.DataFrame | None = None,
                 raw_materials: pd.DataFrame | None = None,
                 crop_dtype_rep: pd.DataFrame | None = None,
                 mat_dtype_rep: pd.DataFrame | None = None,
                 output_path: Path | None = None) -> Path:
    """
    Parameters
    ----------
    crops / materials       : cleaned DataFrames (post-imputation, post-feature-eng)
    crop_bench / mat_bench  : imputation benchmark dicts
    raw_crops / raw_materials : DataFrames captured BEFORE imputation.
                                If None, falls back to the cleaned frames — but
                                the missing-value panels will show zero nulls.
    """
    output_path = output_path or REPORTS_DIR / "data_quality_report.html"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Building quality report ...")

    # Use raw snapshots for missing-value / outlier panels when available
    rc = raw_crops     if raw_crops     is not None else crops
    rm = raw_materials if raw_materials is not None else materials

    if raw_crops is None:
        logger.warning("raw_crops not supplied — missing-value panels will "
                       "show post-imputation data (nulls already filled).")
    if raw_materials is None:
        logger.warning("raw_materials not supplied — missing-value panels will "
                       "show post-imputation data (nulls already filled).")

    # ── summary ──────────────────────────────────────────────────────────────
    c_qs  = crops["quality_score"].mean()       if "quality_score" in crops.columns     else 0.0
    m_qs  = materials["quality_score"].mean()   if "quality_score" in materials.columns  else 0.0
    c_out = int(crops["is_outlier"].sum())      if "is_outlier" in crops.columns         else 0
    m_out = int(materials["is_outlier"].sum())  if "is_outlier" in materials.columns      else 0
    c_raw_nulls      = int(rc.isnull().sum().sum())
    m_raw_nulls      = int(rm.isnull().sum().sum())
    c_raw_null_rows  = int(rc.isnull().any(axis=1).sum())
    m_raw_null_rows  = int(rm.isnull().any(axis=1).sum())

    summary_section = f"""
<div class="card">
  <h2>📊 Executive Summary</h2>
  <div class="stat"><div class="val">{len(crops):,}</div><div class="lbl">Crop Records</div></div>
  <div class="stat"><div class="val">{len(materials):,}</div><div class="lbl">Material Records</div></div>
  <div class="stat"><div class="val {_quality_class(c_qs)}">{c_qs:.3f}</div><div class="lbl">Avg Crop Quality</div></div>
  <div class="stat"><div class="val {_quality_class(m_qs)}">{m_qs:.3f}</div><div class="lbl">Avg Material Quality</div></div>
  <div class="stat"><div class="val">{c_out:,}</div><div class="lbl">Crop Outliers</div></div>
  <div class="stat"><div class="val">{m_out:,}</div><div class="lbl">Material Outliers</div></div>
  <div class="stat"><div class="val">{c_raw_null_rows:,}</div><div class="lbl">Crop Rows with Nulls</div></div>
  <div class="stat"><div class="val">{m_raw_null_rows:,}</div><div class="lbl">Material Rows with Nulls</div></div>
  <div class="stat"><div class="val">{c_raw_nulls:,}</div><div class="lbl">Total Crop Null Cells</div></div>
  <div class="stat"><div class="val">{m_raw_nulls:,}</div><div class="lbl">Total Material Null Cells</div></div>
  <div class="note">
    ⚠️ Missing-value and outlier panels use the <strong>raw data</strong>
    captured before imputation, so the original nulls and extreme values are
    visible. Quality score and correlation panels use the <strong>cleaned data</strong>.
  </div>
</div>
"""

    # ── crops section ─────────────────────────────────────────────────────────
    crop_numeric = ["yield_tons_per_ha", "water_requirement_mm",
                    "heat_tolerance_C", "growing_days",
                    "intrinsic_property_1", "intrinsic_property_2"]

    crops_section = f"""
<div class="card">
  <h2>🌾 Crops Dataset</h2>

  <h3>Missing Values — per column (raw data)</h3>
  {_img_tag(plot_missing_bar(rc, "Crops"))}

  <h3>Missingness Pattern — record × column heatmap (raw data)</h3>
  <p style="font-size:0.85em;color:#666">
    Each row is one crop record; each column is one field.
    Red cells are missing values. Sampled to 300 rows for readability.
  </p>
  {_img_tag(plot_missing_heatmap(rc, "Crops"))}

  <h3>Missing Value Detail — raw vs cleaned</h3>
  {_missing_summary_table(rc, crops, "Crops")}

  <h3>Datatype Violations</h3>
  {_dtype_table(crop_dtype_rep, "Crops")}

  <h3>Outlier Box Plots (raw data)</h3>
  {_img_tag(plot_outlier_distribution(rc, crop_numeric, "Crops"))}

  <h3>Quality Score Distribution (post-validation)</h3>
  {_img_tag(plot_quality_distribution(crops, "Crops"))}

  <h3>Feature Correlation (cleaned data)</h3>
  {_img_tag(plot_correlation(crops, "Crops"))}
</div>
"""

    # ── materials section ──────────────────────────────────────────────────────
    mat_numeric = ["band_gap", "density", "formation_energy_per_atom",
                   "nsites", "energy_above_hull", "total_magnetization"]

    materials_section = f"""
<div class="card">
  <h2>⚗️ Materials Dataset</h2>

  <h3>Missing Values — per column (raw data)</h3>
  {_img_tag(plot_missing_bar(rm, "Materials"))}

  <h3>Missingness Pattern — record × column heatmap (raw data)</h3>
  <p style="font-size:0.85em;color:#666">
    Each row is one material record; each column is one field.
    Red cells are missing values. Sampled to 300 rows for readability.
  </p>
  {_img_tag(plot_missing_heatmap(rm, "Materials"))}

  <h3>Missing Value Detail — raw vs cleaned</h3>
  {_missing_summary_table(rm, materials, "Materials")}

  <h3>Datatype Violations</h3>
  {_dtype_table(mat_dtype_rep, "Materials")}

  <h3>Outlier Box Plots (raw data)</h3>
  {_img_tag(plot_outlier_distribution(rm, mat_numeric, "Materials"))}

  <h3>Quality Score Distribution (post-validation)</h3>
  {_img_tag(plot_quality_distribution(materials, "Materials"))}

  <h3>Feature Correlation (cleaned data)</h3>
  {_img_tag(plot_correlation(materials, "Materials"))}
</div>
"""

    # ── benchmark section ──────────────────────────────────────────────────────
    benchmark_section = f"""
<div class="card">
  <h2>🔬 Imputation Benchmark</h2>
  <p>Each method was tested by masking 10% of complete values, imputing,
     then measuring RMSE against the known values. The best (lowest RMSE)
     method was applied to the real dataset.</p>
  <h3>Crops</h3>
  {_img_tag(plot_imputation_benchmark(crop_bench, "Crops"))}
  {_imputation_table(crop_bench, "Crops")}
  <h3>Materials</h3>
  {_img_tag(plot_imputation_benchmark(mat_bench, "Materials"))}
  {_imputation_table(mat_bench, "Materials")}
</div>
"""

    html = HTML_TEMPLATE.format(
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
        summary_section=summary_section,
        crops_section=crops_section,
        materials_section=materials_section,
        benchmark_section=benchmark_section,
    )

    output_path.write_text(html, encoding="utf-8")
    logger.info(f"Report saved → {output_path}")
    return output_path


# ── Entrypoint ────────────────────────────────────────────────────────────────

def run(crops: pd.DataFrame, materials: pd.DataFrame,
        crop_bench: dict = None, mat_bench: dict = None,
        raw_crops: pd.DataFrame = None,
        raw_materials: pd.DataFrame = None,
        crop_dtype_rep: pd.DataFrame = None,
        mat_dtype_rep: pd.DataFrame = None) -> Path:
    logger.info("=== STAGE 7: Reporting ===")
    return build_report(crops, materials,
                        crop_bench or {}, mat_bench or {},
                        raw_crops=raw_crops,
                        raw_materials=raw_materials,
                        crop_dtype_rep=crop_dtype_rep,
                        mat_dtype_rep=mat_dtype_rep)


if __name__ == "__main__":
    from src.ingestion           import run as ingest
    from src.validation          import run as validate
    from src.imputation          import run as impute
    from src.feature_engineering import run as feat_eng
    c, m         = ingest()
    c, m, *_     = validate(c, m)              # validation now returns 6 values
    raw_c, raw_m = c.copy(), m.copy()          # snapshot before imputation
    c, m, cb, mb = impute(c, m)
    c, m         = feat_eng(c, m)
    path = run(c, m, cb, mb, raw_crops=raw_c, raw_materials=raw_m)
    print(f"Report: {path}")