"""
run_pipeline.py — orchestrate all pipeline stages end-to-end.

Usage
-----
    python run_pipeline.py              # full pipeline
    python run_pipeline.py --stage 3   # run from stage 3 onwards
"""

import argparse
import time

from src.utils import logger, save_csv, DATA_PROCESSED
from src import (
    ingestion,
    validation,
    imputation,
    feature_engineering,
    enrichment,
    indexing,
    reporting,
)


def main(from_stage: int = 1):
    start = time.time()
    logger.info("=" * 60)
    logger.info("  PRANA-G Data Curation Pipeline")
    logger.info("=" * 60)

    # ── Stage 1: Ingestion ────────────────────────────────────────
    crops = materials = None
    if from_stage <= 1:
        crops, materials = ingestion.run()
    else:
        import json
        import pandas as pd
        from src.utils import load_csv, DATA_RAW
        crops     = load_csv(DATA_RAW / "crops.csv")
        with open(DATA_RAW / "materials.json") as f:
            materials = pd.DataFrame(json.load(f))
        logger.info(f"Loaded from disk — crops {crops.shape}, materials {materials.shape}")

    # ── Stage 2: Validation ───────────────────────────────────────
    crop_dtype_rep = mat_dtype_rep = None
    if from_stage <= 2:
        crops, materials, crop_dtype_rep, mat_dtype_rep, crops_quarantine, materials_quarantine = validation.run(crops, materials)

        for name, q in [("crops", crops_quarantine), ("materials", materials_quarantine)]:
            if len(q):
                save_csv(q, DATA_PROCESSED / f"{name}_quarantine.csv")   # confirm your save_csv signature

    # ── Snapshot raw data BEFORE imputation ───────────────────────
    # This is the key fix: the reporting stage needs the original
    # nulls and outliers to display them accurately in the HTML report.
    # We capture snapshots here — after validation (so quality scores
    # exist) but before imputation fills the nulls.
    raw_crops     = crops.copy()
    raw_materials = materials.copy()
    logger.info(f"Raw snapshot captured — "
                f"crop nulls: {raw_crops.isnull().sum().sum()}, "
                f"material nulls: {raw_materials.isnull().sum().sum()}")

    # ── Stage 3: Imputation ───────────────────────────────────────
    crop_bench = mat_bench = {}
    if from_stage <= 3:
        crops, materials, crop_bench, mat_bench = imputation.run(crops, materials)

    # ── Stage 4: Feature Engineering ─────────────────────────────
    if from_stage <= 4:
        crops, materials = feature_engineering.run(crops, materials)

    # ── Save processed CSVs ───────────────────────────────────────
    save_csv(crops,     DATA_PROCESSED / "crops_cleaned.csv")
    save_csv(materials, DATA_PROCESSED / "materials_cleaned.csv")

    # ── Stage 5: Enrichment ───────────────────────────────────────
    crop_emb = mat_emb = None
    if from_stage <= 5:
        crops, materials, link_df, crop_emb, mat_emb = enrichment.run(crops, materials)
        save_csv(link_df, DATA_PROCESSED / "cross_domain_links.csv")

    # ── Stage 6: Indexing ─────────────────────────────────────────
    if from_stage <= 6 and crop_emb is not None:
        crop_index, mat_index = indexing.run(crops, materials, crop_emb, mat_emb)

        # quick demo search
        logger.info("\nDemo hybrid search — query: 'tropical'")
        results = crop_index.text_search("tropical", top_k=3)
        display_cols = [c for c in ["name", "region", "quality_score"]
                        if c in results.columns]
        if display_cols:
            logger.info(f"\n{results[display_cols].to_string()}")

    # ── Stage 7: Reporting ────────────────────────────────────────
    # Pass raw snapshots so missing-value panels show original nulls
    if from_stage <= 7:
        report_path = reporting.run(
            crops, materials,
            crop_bench, mat_bench,
            raw_crops=raw_crops,
            raw_materials=raw_materials,
            crop_dtype_rep=crop_dtype_rep,
            mat_dtype_rep=mat_dtype_rep,
        )
        logger.info(f"Report → {report_path}")

    # ── Save final combined dataset ───────────────────────────────
    import pandas as pd
    final = pd.concat([
        crops.assign(domain="crops"),
        materials.assign(domain="materials"),
    ], ignore_index=True)
    save_csv(final, DATA_PROCESSED / "final_dataset.csv")

    elapsed = time.time() - start
    logger.info("=" * 60)
    logger.info(f"Pipeline complete in {elapsed:.1f}s")
    logger.info("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PRANA-G Pipeline")
    parser.add_argument("--stage", type=int, default=1,
                        help="Start from this stage (1-7)")
    args = parser.parse_args()
    main(from_stage=args.stage)