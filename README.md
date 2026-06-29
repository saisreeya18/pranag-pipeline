# PRANA-G Data Curation Pipeline

Multi-stage data pipeline for physics-informed entity scoring across scientific domains (crops + materials).

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env        # add MP_API_KEY if you have one
python run_pipeline.py      # runs all 7 stages
streamlit run search_demo.py
```

## Pipeline Stages

| # | Stage | File | Description |
|---|---|---|---|
| 1 | Ingestion | `src/ingestion.py` | CSV + Materials Project API |
| 2 | Validation | `src/validation.py` | Quality scoring, schema checks, outlier detection |
| 3 | Imputation | `src/imputation.py` | Statistical + ML imputation, benchmarked |
| 4 | Feature Engineering | `src/feature_engineering.py` | 7 new features per domain |
| 5 | Enrichment | `src/enrichment.py` | RF property prediction, embeddings, cross-domain linking |
| 6 | Indexing | `src/indexing.py` | Hybrid text + numeric + FAISS vector index |
| 7 | Reporting | `src/reporting.py` | HTML quality report |

## Outputs

| File | Description |
|---|---|
| `data/processed/crops_cleaned.csv` | Cleaned, enriched crop data |
| `data/processed/materials_cleaned.csv` | Cleaned, enriched materials data |
| `data/processed/final_dataset.csv` | Combined dataset |
| `data/processed/cross_domain_links.csv` | Crop ↔ material semantic links |
| `reports/data_quality_report.html` | Full quality report |
| `models/parameter_predictor.pkl` | Trained property prediction model |
| `models/*_embeddings.pkl` | Sentence embeddings |

## Partial runs

```bash
python run_pipeline.py --stage 5   # start from enrichment (skip ingestion–feature eng)
```