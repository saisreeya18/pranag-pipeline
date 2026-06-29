"""
indexing.py — build a hybrid search index: text + numeric filters + vector search.

Uses FAISS for vector search with a pandas-backed metadata store for text/numeric.
ChromaDB is used as an alternative if available.
"""

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils import logger, INDEX_DIR

# ── FAISS vector index ────────────────────────────────────────────────────────

def build_faiss_index(embeddings: np.ndarray) -> Any:
    try:
        import faiss  # type: ignore
        dim   = embeddings.shape[1]
        emb   = embeddings.astype(np.float32)
        # L2-normalise for cosine similarity via inner product
        faiss.normalize_L2(emb)
        index = faiss.IndexFlatIP(dim)
        index.add(emb)
        logger.info(f"FAISS index built: {index.ntotal} vectors, dim={dim}")
        return index
    except ImportError:
        logger.warning("faiss-cpu not installed — using numpy fallback for vector search")
        return None


def save_faiss_index(index: Any, name: str) -> None:
    if index is None:
        return
    try:
        import faiss
        path = str(INDEX_DIR / f"faiss_index" / f"{name}.index")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, path)
        logger.info(f"FAISS index saved → {Path(path).name}")
    except Exception as e:
        logger.warning(f"Could not save FAISS index: {e}")


# ── Hybrid index class ────────────────────────────────────────────────────────

class HybridIndex:
    """
    Wraps:
      - a pandas DataFrame (metadata store for text / numeric filtering)
      - a FAISS index (or numpy fallback) for vector search
    Supports:
      - keyword search  (text matching on any column)
      - numeric filters (range queries)
      - vector search   (semantic similarity via embeddings)
      - combined hybrid search
    """

    def __init__(self, df: pd.DataFrame, embeddings: np.ndarray, name: str = "index"):
        self.name       = name
        self.df         = df.reset_index(drop=True)
        self.embeddings = embeddings.astype(np.float32)
        self._norms     = None
        self.faiss_idx  = build_faiss_index(embeddings)
        self._build_norms()

    def _build_norms(self):
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-9
        self._norm_emb = self.embeddings / norms

    # ── text search ──────────────────────────────────────────────────────────

    def text_search(self, query: str, columns: list[str] | None = None,
                    top_k: int = 5) -> pd.DataFrame:
        """Return rows where any text column contains the query string."""
        cols = columns or self.df.select_dtypes(include="object").columns.tolist()
        mask = pd.Series(False, index=self.df.index)
        q    = query.lower()
        for col in cols:
            if col in self.df.columns:
                mask |= self.df[col].astype(str).str.lower().str.contains(q, na=False)
        results = self.df[mask].copy()
        results["_score_text"] = 1.0
        return results.head(top_k)

    # ── numeric filter ───────────────────────────────────────────────────────

    def numeric_filter(self, filters: dict[str, tuple[float, float]]) -> pd.DataFrame:
        """
        filters: {column_name: (min_val, max_val)}
        Returns rows satisfying all range constraints.
        """
        mask = pd.Series(True, index=self.df.index)
        for col, (lo, hi) in filters.items():
            if col in self.df.columns:
                mask &= (self.df[col] >= lo) & (self.df[col] <= hi)
        return self.df[mask].copy()

    # ── vector search ────────────────────────────────────────────────────────

    def vector_search(self, query_embedding: np.ndarray, top_k: int = 5) -> pd.DataFrame:
        """Semantic search by cosine similarity."""
        q = query_embedding.astype(np.float32).flatten()
        q = q / (np.linalg.norm(q) + 1e-9)

        if self.faiss_idx is not None:
            import faiss
            q_2d   = q[np.newaxis, :]
            faiss.normalize_L2(q_2d)
            scores, idxs = self.faiss_idx.search(q_2d, top_k)
            results = self.df.iloc[idxs[0]].copy()
            results["_score_vector"] = scores[0]
        else:
            # numpy fallback
            sims   = self._norm_emb @ q
            top    = sims.argsort()[::-1][:top_k]
            results = self.df.iloc[top].copy()
            results["_score_vector"] = sims[top]

        return results

    # ── hybrid search ────────────────────────────────────────────────────────

    def hybrid_search(self, query: str, query_embedding: np.ndarray,
                      numeric_filters: dict | None = None,
                      top_k: int = 5, alpha: float = 0.5) -> pd.DataFrame:
        """
        Combined search.
        alpha controls weight: 0 = pure text, 1 = pure vector.
        """
        # candidate pool: text matches + numeric filter
        text_res = self.text_search(query, top_k=len(self.df))
        candidate_idx = set(text_res.index.tolist())

        if numeric_filters:
            num_res = self.numeric_filter(numeric_filters)
            candidate_idx &= set(num_res.index.tolist())

        if not candidate_idx:
            # fall back to all rows
            candidate_idx = set(self.df.index.tolist())

        candidates    = self.df.loc[list(candidate_idx)].copy()
        cand_emb      = self.embeddings[list(candidate_idx)]

        # vector scores on candidates
        q = query_embedding.astype(np.float32).flatten()
        q = q / (np.linalg.norm(q) + 1e-9)
        cand_norm = cand_emb / (np.linalg.norm(cand_emb, axis=1, keepdims=True) + 1e-9)
        vec_scores = (cand_norm @ q)

        # text scores on candidates (1 if matched, else 0)
        txt_mask = candidates.apply(
            lambda r: int(query.lower() in " ".join(r.astype(str).values).lower()), axis=1
        ).values

        combined = alpha * vec_scores + (1 - alpha) * txt_mask
        top_pos  = combined.argsort()[::-1][:top_k]

        results = candidates.iloc[top_pos].copy()
        results["_score_hybrid"] = combined[top_pos]
        return results

    # ── persistence ──────────────────────────────────────────────────────────

    def save(self) -> None:
        path = INDEX_DIR / f"{self.name}_meta.pkl"
        with open(path, "wb") as f:
            pickle.dump({"df": self.df, "embeddings": self.embeddings}, f)
        save_faiss_index(self.faiss_idx, self.name)
        logger.info(f"HybridIndex '{self.name}' saved")

    @classmethod
    def load(cls, name: str) -> "HybridIndex":
        path = INDEX_DIR / f"{name}_meta.pkl"
        with open(path, "rb") as f:
            data = pickle.load(f)
        idx = cls(data["df"], data["embeddings"], name=name)
        logger.info(f"HybridIndex '{name}' loaded ({len(data['df'])} records)")
        return idx


# ── Entrypoint ────────────────────────────────────────────────────────────────

def run(crops: pd.DataFrame, materials: pd.DataFrame,
        crop_emb: np.ndarray, mat_emb: np.ndarray,
        ) -> tuple[HybridIndex, HybridIndex]:
    logger.info("=== STAGE 6: Indexing ===")

    crop_index = HybridIndex(crops, crop_emb, name="crops")
    mat_index  = HybridIndex(materials, mat_emb, name="materials")

    crop_index.save()
    mat_index.save()

    return crop_index, mat_index


if __name__ == "__main__":
    # quick smoke test
    import numpy as np
    df  = pd.DataFrame({"name": ["Wheat", "Rice", "Maize"],
                         "region": ["temperate", "tropical", "arid"],
                         "yield_tons_per_ha": [4.5, 5.2, 3.8],
                         "description": ["Wheat is a cereal crop.",
                                         "Rice grows in flooded fields.",
                                         "Maize thrives in warm climates."]})
    emb = np.random.rand(3, 64).astype(np.float32)
    idx = HybridIndex(df, emb, name="test")
    print(idx.text_search("wheat"))
    print(idx.numeric_filter({"yield_tons_per_ha": (4.0, 6.0)}))