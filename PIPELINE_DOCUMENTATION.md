# PRANA-G Data Curation Pipeline — Documentation

> Automated curation of heterogeneous crop and materials data into a clean,
> scored, searchable dataset. This document covers the architecture, the key
> design decisions, measured performance, and planned improvements.

---

## 1. Architecture

The pipeline is a linear, stage-based flow. Each stage is a module under `src/`
exposing a `run()` entrypoint; `run_pipeline.py` orchestrates them and can
resume from any stage via `--stage`.

```mermaid
flowchart TD
    SRC["crops.csv  •  materials.json"] --> S1["Stage 1 — Ingestion<br/>load, snapshot raw"]
    S1 --> S2["Stage 2 — Validation<br/>dedup, hard-validity gate,<br/>quality scoring, dtype coercion"]
    S2 -->|"valid rows"| S3["Stage 3 — Imputation<br/>benchmark imputers, apply best"]
    S2 -.->|"impossible rows"| Q[("Quarantine<br/>+ reject_reason")]
    S3 --> S4["Stage 4 — Feature Engineering<br/>derived crop/material features"]
    S4 --> S5["Stage 5 — Enrichment<br/>parameter prediction, embeddings,<br/>cross-domain linking"]
    S5 --> S6["Stage 6 — Indexing*<br/>hybrid keyword + numeric + vector index"]
    S6 --> S7["Stage 7 — Reporting<br/>HTML/PDF quality report"]
    S5 --> DEMO["search_demo.py<br/>(Streamlit hybrid search UI)"]
    S6 --> DEMO

    classDef store fill:#2b2b2b,stroke:#888,color:#eee;
    class Q,SRC store;
```

\* *Stage 6 is the search-index build that backs `search_demo.py`'s
`idx.hybrid_search(...)`. Adjust the label if your stage numbering differs.*

### Stage responsibilities

| Stage | Module | Input | Output | Purpose |
|------:|--------|-------|--------|---------|
| 1 | `ingestion.py` | `crops.csv`, `materials.json` | raw DataFrames + timestamped snapshots | Load sources, freeze a raw audit copy |
| 2 | `validation.py` | raw DataFrames | valid + quarantined rows, quality scores, dtype reports | Reject impossible data, grade the rest, hand clean dtypes downstream |
| 3 | `imputation.py` | valid DataFrames | gap-filled DataFrames + RMSE benchmarks | Choose the best imputer per dataset and fill nulls |
| 4 | `feature_engineering.py` | imputed DataFrames | `*_cleaned.csv` with derived features | Add domain features (e.g. `yield_per_water`, `strength_to_weight_ratio`) |
| 5 | `enrichment.py` | cleaned DataFrames | predicted properties, embeddings, cross-domain links | ML-predict reserved targets, embed text, link crops↔materials |
| 6 | indexing | enriched DataFrames + embeddings | hybrid search index | Build keyword + numeric + vector index |
| 7 | `reporting.py` | all artifacts | HTML/PDF report | Visual quality report |

---

## 2. Design decisions

**Two-tier validation: gate, then grade.**
Validation separates *hard impossibility* from *soft quality*. A physically
impossible value (e.g. `heat_tolerance_C = -3`, `band_gap < 0`, `density <= 0`)
is rejected outright and quarantined with a per-row `reject_reason`; it never
reaches the scorer. Everything that passes the gate is graded on a continuous
0–1 `quality_score`. *Rationale:* in a single additive score an impossible
record could still earn ~0.92, so corrupt data and merely-unusual data must be
expressed differently — one is a yes/no gate, the other a gradient.

**Declarative constraints.**
The gate rules live in plain dictionaries (`CROP_CONSTRAINTS`,
`MATERIALS_CONSTRAINTS`) supporting `min`/`max`, strict bounds, and categorical
`allowed` sets. Adding a rule is one line, which keeps the validity logic
auditable and easy to extend without touching control flow.

**Robust, ensemble outlier detection.**
Outliers are flagged by three methods — modified z-score (median + MAD), IQR
fence, and Isolation Forest — and the votes are averaged into an
`outlier_score`. The modified z-score replaces the classic z-score because
mean/standard-deviation are themselves distorted by the outliers being hunted;
median/MAD is resistant to that.

**Detect raw, then coerce once.**
Type-violating junk (e.g. a string `'hello'` in a numeric column) is left
untouched while the datatype report and schema score record it, then converted
to `NaN` in a single coercion step at the end of Stage 2. *Rationale:* this
preserves accurate violation reporting while guaranteeing every downstream stage
receives clean float dtypes — avoiding the alternative of defensively re-cleaning
the same junk in every later stage.

**Benchmark-driven imputation.**
Rather than fixing one method, Stage 3 benchmarks `mean`, `median`, `knn_k5`,
and `random_forest` by RMSE on the complete-row ground truth and applies the
winner per dataset. The best method genuinely differs by domain (see metrics).

**Targets reserved for ML prediction.**
`drought_tolerance_score` and `nutrient_use_efficiency` deliberately skip naive
imputation and are predicted in Stage 5 by a RandomForest trained on the labeled
subset, then clipped to [0, 1] — a more faithful estimate than a column mean.

**Graceful degradation in enrichment.**
Embeddings use `sentence-transformers` when available and fall back to
TF-IDF + Truncated SVD otherwise, so the pipeline runs in minimal environments.

**Quarantine, never silently drop.**
Rejected rows are returned and saved (`crops_quarantine.csv`) with reasons, so
no record disappears without a trace.

---

## 3. Performance metrics

*From the latest end-to-end run.*

### Throughput / curation funnel

| Dataset | Raw | After dedup | Quarantined (gate) | Final cleaned |
|---------|----:|------------:|-------------------:|--------------:|
| Crops | 508 | 469 (−39 dup) | 34 (7.2%) | 435 |
| Materials | 203 | 200 (−3 dup) | 0 (0.0%) | 200 |

### Quality scores

| Dataset | Mean `quality_score` | Outliers flagged |
|---------|---------------------:|-----------------:|
| Crops | 0.937 | 109 |
| Materials | 0.991 | 3 |

### Imputation benchmark (RMSE, lower is better)

| Method | Crops | Materials |
|--------|------:|----------:|
| mean | 219.25 | **8.86** ✅ |
| median | 228.90 | 9.07 |
| knn_k5 | 232.85 | 9.92 |
| random_forest | **171.60** ✅ | 9.57 |

Best imputer is dataset-dependent: RandomForest wins for crops, simple mean wins
for materials — which is exactly why the benchmark-and-select design earns its
keep.

### Datatype violations (detection)

| Dataset | Violations | Columns |
|---------|-----------:|--------:|
| Crops | 5 | 2 |
| Materials | 200 | 1 |

> Note: the materials figure is a **known false positive** — `is_stable` is typed
> as the bare builtin `object` in the schema, and `object(value)` raises in
> Python 3, so every non-null value is miscounted as a violation. See Future
> Improvements.

---

## 4. Future improvements

- **Fix the `is_stable` schema type.** Change it from `object` to `bool` (or a
  custom validator) so the materials datatype report stops reporting 200 false
  violations.
- **Enable categorical gating.** Confirm the real vocabularies for `soil_type`
  (and similar) and switch on the `allowed`-set checks already scaffolded in the
  constraints.
- **Make the junk policy explicit.** Type-invalid numerics are currently coerced
  to `NaN` and imputed. Offer a config switch to instead *quarantine* those rows
  (treat type violations like range violations) when imputed values aren't
  acceptable.
- **Externalize configuration.** Move constraints, weights, and thresholds into a
  YAML/TOML config, or adopt a schema framework (Pandera / Great Expectations)
  to replace the hand-rolled gate + schema scorer with one declarative spec.
- **Fix the search fallback dimension.** `search_demo.py` falls back to
  `np.zeros(64)`, which only matches the TF-IDF+SVD path; MiniLM embeddings are
  384-dim. Derive the fallback size from the index (`np.zeros(EMBED_DIM)`).
- **Testing & CI.** Add unit tests for each scorer and gate rule, plus a small
  fixture dataset, and run them in CI to prevent regressions like the dtype
  cascade.
- **Data lineage / versioning.** Persist run metadata (row counts, chosen
  imputers, quarantine reasons) per run to make results reproducible and
  diffable over time.
- **Quality-score weighting.** The four components are currently weighted 0.25
  each; revisit with domain input (e.g. completeness may matter more than
  outlier rarity for downstream search).

---

## Appendix — Running the pipeline

```bash
python3 run_pipeline.py              # full run, Stage 1 → 7
python3 run_pipeline.py --stage 3    # resume from Stage 3
streamlit run search_demo.py         # launch the hybrid search UI
```
