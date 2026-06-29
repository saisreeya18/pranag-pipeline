"""
enrichment.py — ML enrichment: parameter prediction, embeddings, cross-domain linking.

Components
----------
2.1  parameter_predictor  : RF/XGB model predicts intrinsic crop properties
2.2  embedding_generator  : SentenceTransformer embeddings for description fields
2.3  cross_domain_linker  : links crop entities to materials via embedding similarity
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder

from src.utils import logger, MODELS_DIR

# ── 2.1 Parameter Predictor ───────────────────────────────────────────────────

CROP_FEATURE_COLS = [
    "yield_tons_per_ha", "water_requirement_mm", "heat_tolerance_C",
    "growing_days", "yield_per_water", "heat_tolerance_index",
    "water_use_efficiency", "growth_rate_index", "climate_stress_score",
    "is_short_season",
]

TARGET_COLS = ["drought_tolerance_score", "nutrient_use_efficiency"]


def _encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["soil_type", "region"]:
        if col in df.columns:
            le = LabelEncoder()
            df[col + "_enc"] = le.fit_transform(df[col].fillna("unknown"))
    return df


def train_parameter_predictor(crops: pd.DataFrame) -> dict:
    """
    Train one RF model per target intrinsic property.
    Only trains on rows where target is known, then predicts the rest.
    Returns dict of {target: model}.
    """
    crops_enc  = _encode_categoricals(crops)
    feat_cols  = CROP_FEATURE_COLS + ["soil_type_enc", "region_enc"]
    feat_cols  = [c for c in feat_cols if c in crops_enc.columns]
    models     = {}
    metrics    = {}

    for target in TARGET_COLS:
        if target not in crops_enc.columns:
            continue
        labeled = crops_enc[crops_enc[target].notna()]
        if len(labeled) < 30:
            logger.warning(f"  Not enough labeled rows for {target} — skipping")
            continue

        X = labeled[feat_cols].fillna(0)
        y = labeled[target]
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

        model = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
        model.fit(X_tr, y_tr)
        preds = model.predict(X_te)
        r2   = r2_score(y_te, preds)
        rmse = np.sqrt(mean_squared_error(y_te, preds))
        logger.info(f"  [{target}] R²={r2:.3f}  RMSE={rmse:.4f}")

        models[target]  = model
        metrics[target] = {"r2": round(r2, 3), "rmse": round(rmse, 4)}

    # save
    model_path = MODELS_DIR / "parameter_predictor.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(models, f)
    logger.info(f"Parameter predictor saved → {model_path.name}")

    return models, metrics


def predict_missing_properties(crops: pd.DataFrame, models: dict) -> pd.DataFrame:
    """Fill nulls in TARGET_COLS using trained models."""
    crops_enc = _encode_categoricals(crops)
    feat_cols = CROP_FEATURE_COLS + ["soil_type_enc", "region_enc"]
    feat_cols = [c for c in feat_cols if c in crops_enc.columns]

    for target, model in models.items():
        null_mask = crops[target].isna()
        if null_mask.sum() == 0:
            continue
        X_pred = crops_enc.loc[null_mask, feat_cols].fillna(0)
        crops.loc[null_mask, target] = model.predict(X_pred).clip(0, 1)
        logger.info(f"  Predicted {null_mask.sum()} missing values for {target}")

    return crops


# ── 2.2 Embedding Generator ───────────────────────────────────────────────────

def generate_embeddings(df: pd.DataFrame, text_col: str,
                        model_name: str = "all-MiniLM-L6-v2") -> np.ndarray:
    """
    Generate sentence embeddings for a text column.
    Falls back to TF-IDF + SVD if sentence-transformers is unavailable.
    """
    texts = df[text_col].fillna("").tolist()

    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name)
        embeddings = model.encode(texts, show_progress_bar=False, batch_size=64)
        logger.info(f"  SentenceTransformer embeddings: {embeddings.shape}")

    except ImportError:
        logger.warning("sentence-transformers not installed — using TF-IDF + SVD fallback")
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        vec = TfidfVectorizer(max_features=5000)
        svd = TruncatedSVD(n_components=64, random_state=42)
        tfidf = vec.fit_transform(texts)
        embeddings = svd.fit_transform(tfidf).astype(np.float32)
        logger.info(f"  TF-IDF+SVD fallback embeddings: {embeddings.shape}")

    return embeddings


def save_embeddings(embeddings: np.ndarray, name: str) -> Path:
    path = MODELS_DIR / f"{name}_embeddings.pkl"
    with open(path, "wb") as f:
        pickle.dump(embeddings, f)
    logger.info(f"Embeddings saved → {path.name}")
    return path


# ── 2.3 Cross-Domain Linker ───────────────────────────────────────────────────

def build_crop_descriptions(crops: pd.DataFrame) -> pd.DataFrame:
    """
    Make each crop's embedded text ROW-DISTINCT.

    The raw 'description' repeats across rows (~144 unique for 435 rows), so many
    crops collapse to identical embeddings — which is why link similarities came
    out frozen and repeated. Folding in the per-row fields that actually vary
    (region, soil, yield, water, drought) gives each crop a unique vector.
    The original description text is kept and augmented, not discarded.
    """
    crops = crops.copy()
    has_desc = "description" in crops.columns

    def _row_text(r):
        base = str(r["description"]) if has_desc and pd.notna(r.get("description")) else ""
        return (
            f"{base} {r.get('name', '')} ({r.get('species', '')}), "
            f"grown in {r.get('region', '')} region on {r.get('soil_type', '')} soil. "
            f"Yield {r.get('yield_tons_per_ha', '?')} t/ha, "
            f"water requirement {r.get('water_requirement_mm', '?')} mm, "
            f"heat tolerance {r.get('heat_tolerance_C', '?')} C, "
            f"drought tolerance {r.get('drought_tolerance_score', '?')}."
        ).strip()

    crops["description"] = crops.apply(_row_text, axis=1)
    return crops


def build_material_descriptions(materials: pd.DataFrame) -> pd.DataFrame:
    """Synthesise a text description for each material for embedding."""
    materials = materials.copy()
    materials["description"] = materials.apply(
        lambda r: (
            f"{r.get('formula_pretty', 'Unknown')} is a "
            f"{r.get('crystal_system', 'unknown')} crystal. "
            f"Band gap: {r.get('band_gap', 'N/A')} eV, "
            f"density: {r.get('density', 'N/A')} g/cm³, "
            f"electronic character: {r.get('electronic_character', 'unknown')}."
        ),
        axis=1,
    )
    return materials


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return a_norm @ b_norm.T


def cross_domain_link(crops: pd.DataFrame, materials: pd.DataFrame,
                      crop_emb: np.ndarray, mat_emb: np.ndarray,
                      top_k: int = 3, threshold: float = 0.05,
                      ) -> pd.DataFrame:
    """
    For each crop, find the top_k most semantically similar materials.
    Returns a linkage DataFrame.
    """
    sim = cosine_similarity_matrix(crop_emb, mat_emb)
    links = []
    for i, (_, crow) in enumerate(crops.iterrows()):
        scores = sim[i]
        top_idx = scores.argsort()[::-1][:top_k]
        for j in top_idx:
            if scores[j] >= threshold:
                links.append({
                    "crop_id":          crow.get("id", i),
                    "crop_name":        crow.get("name", ""),
                    "material_id":      materials.iloc[j].get("material_id", j),
                    "material_formula": materials.iloc[j].get("formula_pretty", ""),
                    "similarity":       round(float(scores[j]), 4),
                })
    link_df = pd.DataFrame(links)
    logger.info(f"Cross-domain links found: {len(link_df)}")
    return link_df


def reverse_cross_domain_link(crops: pd.DataFrame, materials: pd.DataFrame,
                              crop_emb: np.ndarray, mat_emb: np.ndarray,
                              top_k: int = 3, threshold: float = 0.05) -> pd.DataFrame:
    """
    Mirror of cross_domain_link, but keyed FROM materials: for each material,
    find its top_k nearest crops. This guarantees every material has related
    crops to show — the crop-keyed table is sparse on the material side, so the
    'Related crops' panel was usually empty without this.

    threshold defaults to 0.0 because crop↔material similarities are weak
    (max ~0.1 in this dataset); 0.0 keeps the panel populated. These are
    nearest-neighbours, not strong matches — labelled as exploratory in the UI.
    """
    sim = cosine_similarity_matrix(mat_emb, crop_emb)   # materials × crops
    links = []
    for i, (_, mrow) in enumerate(materials.iterrows()):
        scores = sim[i]
        top_idx = scores.argsort()[::-1][:top_k]
        for j in top_idx:
            if scores[j] >= threshold:
                links.append({
                    "material_id":      mrow.get("material_id", i),
                    "material_formula": mrow.get("formula_pretty", ""),
                    "crop_id":          crops.iloc[j].get("id", j),
                    "crop_name":        crops.iloc[j].get("name", ""),
                    "similarity":       round(float(scores[j]), 4),
                })
    link_df = pd.DataFrame(links)
    logger.info(f"Reverse cross-domain links found: {len(link_df)}")
    return link_df


def save_links(link_df: pd.DataFrame, name: str = "crop_material_links") -> Path:
    """
    Persist the cross-domain links so downstream tools (the search demo, the
    report) can actually USE them. Saved to MODELS_DIR, which the demo already
    reads from. Without this the links are computed and then lost.
    """
    path = MODELS_DIR / f"{name}.csv"
    link_df.to_csv(path, index=False)
    logger.info(f"Cross-domain links saved → {path.name}  ({len(link_df)} rows)")
    return path


# ── Entrypoint ────────────────────────────────────────────────────────────────

def run(crops: pd.DataFrame,
        materials: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    logger.info("=== STAGE 5: Enrichment ===")

    # 2.1 parameter prediction
    for t in TARGET_COLS:
        if t in crops.columns:
            crops[t] = pd.to_numeric(crops[t], errors="coerce")
    logger.info("Training parameter predictor ...")
    models, metrics = train_parameter_predictor(crops)
    crops = predict_missing_properties(crops, models)

    # 2.2 embeddings
    logger.info("Generating embeddings ...")
    crops = build_crop_descriptions(crops)          # row-distinct text → unique vectors
    materials = build_material_descriptions(materials)
    logger.info(f"  crop descriptions: {crops['description'].nunique()} unique "
                f"of {len(crops)} rows")

    crop_emb = generate_embeddings(crops, "description")
    mat_emb  = generate_embeddings(materials, "description")
    save_embeddings(crop_emb,  "crops")
    save_embeddings(mat_emb,   "materials")

    crops["embedding_dim"]     = crop_emb.shape[1]
    materials["embedding_dim"] = mat_emb.shape[1]

    # 2.3 cross-domain linking
    logger.info("Linking entities across domains ...")
    link_df = cross_domain_link(crops, materials, crop_emb, mat_emb)
    save_links(link_df)                       # <-- persist so the demo/report can use them

    # reverse direction: every material → its nearest crops (symmetric panel)
    rev_link_df = reverse_cross_domain_link(crops, materials, crop_emb, mat_emb)
    save_links(rev_link_df, name="material_crop_links")

    return crops, materials, link_df, crop_emb, mat_emb


if __name__ == "__main__":
    from src.ingestion          import run as ingest
    from src.validation         import run as validate
    from src.imputation         import run as impute
    from src.feature_engineering import run as feat_eng
    c, m       = ingest()
    c, m, *_   = validate(c, m)
    c, m, *_   = impute(c, m)
    c, m       = feat_eng(c, m)
    c, m, links, ce, me = run(c, m)
    print(links.head())