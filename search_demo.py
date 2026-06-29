"""
search_demo.py — Streamlit search interface for the hybrid index.

Run with:
    streamlit run search_demo.py
"""

import re
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.indexing import HybridIndex
from src.utils    import INDEX_DIR, MODELS_DIR, logger

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="PRANA-G Search",
    page_icon="🧬",
    layout="wide",
)

st.title("🧬 PRANA-G Entity Search")
st.caption("Hybrid text + numeric + vector search across crops and materials.")


# ── Load indices ──────────────────────────────────────────────────────────────

@st.cache_resource
def load_index(name: str) -> HybridIndex | None:
    try:
        return HybridIndex.load(name)
    except FileNotFoundError:
        st.warning(f"Index '{name}' not found. Run `python run_pipeline.py` first.")
        return None


@st.cache_resource
def load_embeddings(name: str) -> np.ndarray | None:
    path = MODELS_DIR / f"{name}_embeddings.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_links(name: str = "crop_material_links") -> pd.DataFrame | None:
    """Cross-domain links produced in Stage 5 (crop → similar materials)."""
    path = MODELS_DIR / f"{name}.csv"
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


@st.cache_resource
def load_st_model(model_name: str = "all-MiniLM-L6-v2"):
    """
    Load the SentenceTransformer used to embed the dataset, so we can embed the
    QUERY with the same model. Returns None if sentence-transformers isn't
    installed (then the demo falls back to row-average query embedding).
    """
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(model_name)
    except Exception as e:
        logger.warning(f"SentenceTransformer unavailable ({e}); "
                       "vector search will use the literal-match fallback.")
        return None


crop_index = load_index("crops")
mat_index  = load_index("materials")
crop_emb   = load_embeddings("crops")
mat_emb    = load_embeddings("materials")
crop_links = load_links()                      # crop → material links (Stage 5)
mat_links  = load_links("material_crop_links") # material → crop links (reverse)
st_model   = load_st_model()       # model for embedding the query text itself

# Real column names across whatever indices loaded — used so the query parser
# only treats actual columns as filter targets (not plain words like "crops").
_ALL_COLS: set[str] = set()
for _ix in (crop_index, mat_index):
    if _ix is not None:
        _ALL_COLS |= set(_ix.df.columns)


# ── Query parsing ─────────────────────────────────────────────────────────────

# Matches symbolic "column OP value", e.g.  water_requirement_mm>700   band_gap<=1.5
_COND = re.compile(r"([A-Za-z_]\w*)\s*(>=|<=|!=|>|<|==|=)\s*(-?\d+\.?\d*)")

# Number words → digits, so "greater than two" / "seven hundred" parse.
_UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
          "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
          "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
          "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS  = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
          "seventy": 70, "eighty": 80, "ninety": 90}
_SCALE = {"hundred": 100, "thousand": 1000, "million": 1_000_000}
_NUMWORDS = set(_UNITS) | set(_TENS) | set(_SCALE) | {"and"}

# Comparison phrases → operator. Order matters: longer/▶stricter phrases first.
_PHRASES = [
    (r"greater than or equal to|at least|no less than|minimum of|minimum", ">="),
    (r"less than or equal to|at most|no more than|maximum of|maximum",     "<="),
    (r"greater than|more than|larger than|above|over|exceeding",           ">"),
    (r"less than|fewer than|smaller than|below|under",                     "<"),
    (r"equal to|equals|exactly",                                           "="),
]


def _leading_number(tokens: list[str]):
    """Consume a number (digits or words) from the FRONT of tokens → (value, n_consumed)."""
    if not tokens:
        return None, 0
    if re.fullmatch(r"-?\d+\.?\d*", tokens[0]):
        return float(tokens[0]), 1
    i = total = current = 0
    used = False
    while i < len(tokens) and tokens[i] in _NUMWORDS:
        t = tokens[i]
        if   t in _UNITS: current += _UNITS[t]; used = True
        elif t in _TENS:  current += _TENS[t];  used = True
        elif t in _SCALE: current = (current or 1) * _SCALE[t]; total += current; current = 0; used = True
        # "and" is skipped
        i += 1
    return (float(total + current), i) if used else (None, 0)


def _op_to_range(op: str, val: float) -> tuple[float, float]:
    if op == ">":  return (val + 1e-9, np.inf)
    if op == ">=": return (val, np.inf)
    if op == "<":  return (-np.inf, val - 1e-9)
    if op == "<=": return (-np.inf, val)
    return (val, val)            # "=" / "=="


def parse_query(text: str, known_cols=None) -> tuple[dict, str]:
    """
    Split a keyword box into (numeric_filters, leftover_text). Understands both:

      symbolic     'water_requirement_mm>700 tropical'
      natural lang 'yield_tons_per_ha greater than two highland'

    -> ({'...': (lo, hi)}, 'leftover words for text/vector search')

    The filter dict matches HybridIndex.numeric_filter's {column: (lo, hi)} form.
    When known_cols is given, only real column names are treated as filter targets
    (so a plain word like 'crops' isn't mistaken for a column).
    """
    text = text or ""
    cols = {c.lower() for c in known_cols} if known_cols is not None else None
    filters: dict[str, tuple[float, float]] = {}

    # ── pass 1: symbolic  col>2 ───────────────────────────────────────────────
    def _sym(m):
        col, op, val = m.group(1), m.group(2), float(m.group(3))
        if op == "!=":
            return m.group(0)                       # ranges can't express !=, leave as text
        if cols is not None and col.lower() not in cols:
            return m.group(0)                       # unknown column → leave as text
        filters[col] = _op_to_range("=" if op == "==" else op, val)
        return " "
    leftover = _COND.sub(_sym, text)

    # ── pass 2: natural language  col greater than two ────────────────────────
    words = leftover.split()
    low   = [w.lower() for w in words]
    used  = [False] * len(words)
    for i, w in enumerate(low):
        is_col = (w in cols) if cols is not None else ("_" in w)
        if not is_col:
            continue
        rest = " ".join(low[i + 1:])
        for pat, op in _PHRASES:
            pm = re.match(r"(?:is\s+)?(?:" + pat + r")\s+(.*)", rest)
            if not pm:
                continue
            after = pm.group(1).split()
            val, n = _leading_number(after)
            if val is None:
                continue
            filters[w] = _op_to_range(op, val)
            phrase_words = len(rest.split()) - len(after)      # words between col and number
            for j in range(i, i + 1 + phrase_words + n):
                if j < len(used):
                    used[j] = True
            break

    leftover_text = " ".join(w for w, c in zip(words, used) if not c)
    return filters, " ".join(leftover_text.split())


# ── Sidebar controls ──────────────────────────────────────────────────────────

with st.sidebar:
    st.header("🔎 Search Settings")

    domain = st.radio("Domain", ["Crops", "Materials", "Both"])

    search_mode = st.selectbox("Search Mode", ["Hybrid", "Text Only", "Vector Only", "Numeric Filter"])

    keyword = st.text_input(
        "Keyword query",
        placeholder="e.g. tropical  •  or  water_requirement_mm>700",
    )
    st.caption("Tip: type words for text search, or conditions like "
               "`band_gap<1.5` / `yield_tons_per_ha>=5`. You can combine them.")

    top_k = st.slider("Top K results", 1, 20, 5)

    alpha = st.slider("Vector weight (α)", 0.0, 1.0, 0.5, step=0.05,
                      help="0 = pure text, 1 = pure vector")

    st.markdown("---")
    st.subheader("Numeric Filters")

    crop_filters: dict = {}
    mat_filters:  dict = {}

    if domain in ["Crops", "Both"] and crop_index is not None:
        with st.expander("Crop filters"):
            y_min, y_max = st.slider("Yield (tons/ha)", 0.0, 30.0, (0.0, 30.0))
            w_min, w_max = st.slider("Water req. (mm)", 100.0, 1500.0, (100.0, 1500.0))
            q_min        = st.slider("Min quality score", 0.0, 1.0, 0.0)
            crop_filters = {
                "yield_tons_per_ha":    (y_min, y_max),
                "water_requirement_mm": (w_min, w_max),
                "quality_score":        (q_min, 1.0),
            }

    if domain in ["Materials", "Both"] and mat_index is not None:
        with st.expander("Material filters"):
            bg_min, bg_max = st.slider("Band gap (eV)", 0.0, 10.0, (0.0, 10.0))
            d_min,  d_max  = st.slider("Density (g/cm³)", 0.0, 25.0, (0.0, 25.0))
            elec = st.multiselect("Electronic character",
                                  ["metal", "semiconductor", "insulator"],
                                  default=["metal", "semiconductor", "insulator"])
            mat_filters = {
                "band_gap": (bg_min, bg_max),
                "density":  (d_min, d_max),
            }
            # Categorical selection — kept separate from the numeric ranges.
            # Only acts as a filter when it actually narrows (not all selected,
            # and not empty).
            all_elec = {"metal", "semiconductor", "insulator"}
            if elec and set(elec) != all_elec:
                mat_filters["electronic_character"] = set(elec)

    run_search = st.button("🔍 Search", use_container_width=True)


# ── Search helpers ────────────────────────────────────────────────────────────

def _embedding_dim(emb_store: np.ndarray | None,
                   index: HybridIndex | None) -> int:
    """Embedding width: store first, then index, then a MiniLM-sized default."""
    if emb_store is not None and getattr(emb_store, "ndim", 0) == 2:
        return emb_store.shape[1]
    emb = getattr(index, "embeddings", None)
    if emb is not None and getattr(emb, "ndim", 0) == 2:
        return emb.shape[1]
    return 384


def _get_query_embedding(text: str, emb_store: np.ndarray | None,
                          index: HybridIndex | None) -> np.ndarray | None:
    """
    TRUE semantic query embedding.

    Embeds the QUERY TEXT itself with the same SentenceTransformer used on the
    dataset, so 'arid' can match 'drought-tolerant' even though they share no
    words. This is what makes vector search semantic rather than a re-ranking of
    literal text matches.

    Falls back to the old row-average behaviour only if the model is missing or
    its output width doesn't match the stored embeddings (e.g. the TF-IDF+SVD
    fallback embeddings, which the query model can't be compared against).
    """
    if emb_store is None or index is None:
        return None
    text = (text or "").strip()
    if not text:
        return None

    # Preferred path: embed the query with the real model.
    if st_model is not None:
        try:
            q = np.asarray(st_model.encode([text])[0], dtype=np.float32)
            if q.shape[0] == emb_store.shape[1]:        # dims must match the index
                return q
            # dim mismatch → stored embeddings are the TF-IDF fallback; can't mix
        except Exception as e:
            logger.warning(f"query embed failed ({e}); using literal-match fallback")

    # Fallback: average embeddings of rows that literally contain the query.
    mask = index.df.apply(
        lambda r: text.lower() in " ".join(r.astype(str).values).lower(), axis=1
    )
    if mask.sum() == 0:
        return None
    return emb_store[mask.values].mean(axis=0).astype(np.float32)


# Concept synonyms for Text Only search. Extend this with your own domain terms.
# A query word is expanded to itself + these, so "grain" can reach wheat/rice/etc.
# even when the literal word "grain" isn't in the row. (For true semantic matching
# beyond this hand-made list, use Hybrid or Vector mode.)
SYNONYMS = {
    # ── crops ──
    "grain":   {"cereal", "wheat", "rice", "maize", "corn", "barley",
                "oat", "oats", "sorghum", "millet", "rye"},
    "cereal":  {"grain", "wheat", "rice", "maize", "corn", "barley"},
    "legume":  {"bean", "beans", "pea", "peas", "lentil", "lentils",
                "chickpea", "soy", "soybean", "pulse"},
    "tuber":   {"potato", "cassava", "yam", "sweet potato", "taro"},
    "fruit":   {"banana", "mango", "apple", "citrus", "tomato"},
    "oilseed": {"sunflower", "rapeseed", "canola", "sesame", "groundnut", "peanut"},

    # ── materials: electronic character ──
    "metal":         {"metallic", "conductor", "conducting", "alloy"},
    "semiconductor": {"semiconducting", "semi-conductor", "semi"},
    "insulator":     {"insulating", "dielectric", "non-conducting", "nonconductive"},
    "conductor":     {"metal", "metallic", "conducting"},

    # ── materials: crystal systems ──
    "cubic":        {"isometric", "rocksalt", "rock-salt", "fcc", "bcc", "perovskite"},
    "hexagonal":    {"hex", "wurtzite"},
    "tetragonal":   {"tetra"},
    "orthorhombic": {"ortho"},
    "monoclinic":   {"mono"},
    "triclinic":    {"anorthic"},
    "trigonal":     {"rhombohedral"},

    # ── materials: property concepts ──
    "stable":      {"stability", "ground-state", "low-energy"},
    "magnetic":    {"magnetization", "ferromagnetic", "magnet", "spin"},
    "oxide":       {"oxygen", "o2", "o3"},
    "dense":       {"density", "heavy", "high-density"},
    "lightweight": {"low-density", "light"},
    "wide_gap":    {"wide-gap", "large-gap", "wide band gap", "high band gap"},
    "narrow_gap":  {"narrow-gap", "small-gap", "low band gap"},
}


def _expand(token: str) -> set[str]:
    """A query word plus its known synonyms."""
    return {token} | SYNONYMS.get(token, set())


def text_match(df: pd.DataFrame, query: str) -> pd.DataFrame:
    """
    Word-level OR text search with synonym expansion and term-overlap ranking.

    - 'grain crops' matches rows containing grain OR crops (not the exact phrase)
    - each query word is expanded via SYNONYMS, so 'grain' can hit a 'Wheat' row
    - rows are scored by how many of the query concepts matched (0-1) and sorted
      best-first, with quality_score as a tiebreak
    """
    tokens = [t for t in re.split(r"\W+", query.lower()) if t]
    if not tokens:
        out = df.copy()
        out["_score_text"] = 1.0
        return out

    # one lowercase "haystack" string per row, across every column
    hay = df.astype(str).agg(" ".join, axis=1).str.lower()

    score = pd.Series(0.0, index=df.index)
    for tok in tokens:
        concept_hit = pd.Series(False, index=df.index)
        for variant in _expand(tok):
            concept_hit |= hay.str.contains(re.escape(variant), na=False)
        score += concept_hit.astype(float)

    matched = score > 0
    out = df[matched].copy()
    out["_score_text"] = (score[matched] / len(tokens)).round(4)

    sort_cols = ["_score_text"] + (["quality_score"] if "quality_score" in out.columns else [])
    return out.sort_values(sort_cols, ascending=False)


def do_search(idx: HybridIndex, emb: np.ndarray | None,
              slider_filters: dict, label: str) -> pd.DataFrame | None:
    if idx is None:
        return None

    # 1) split the keyword box into conditions + free text
    typed_filters, text_query = parse_query(keyword, idx.df.columns)

    # 2) merge typed conditions with the sidebar sliders (typed ones win on conflict)
    filters = {**slider_filters, **typed_filters}

    # 2b) separate numeric ranges (col -> (lo, hi)) from categorical sets
    #     (col -> {values}). numeric_filter / hybrid_search only understand ranges;
    #     the categorical ones are applied as a post-filter below.
    numeric = {c: v for c, v in filters.items() if isinstance(v, tuple)}
    categorical = {c: set(v) for c, v in filters.items()
                   if isinstance(v, (set, list))}

    def _apply_categorical(df):
        if df is None or df.empty:
            return df
        out = df
        for col, allowed in categorical.items():
            if col in out.columns:
                out = out[out[col].astype(str).isin(allowed)]
        return out

    # 3) build the query vector by EMBEDDING THE QUERY TEXT (semantic)
    q_emb = _get_query_embedding(text_query, emb, idx)

    if search_mode == "Text Only":
        base = idx.numeric_filter(numeric) if numeric else idx.df
        base = text_match(base, text_query) if text_query else base.assign(_score_text=1.0)
        base = _apply_categorical(base)
        results = base.head(top_k)

    elif search_mode == "Vector Only":
        if q_emb is None:
            st.warning("Vector search needs a text keyword (it embeds your query "
                       "to find semantically similar rows). Try a word/phrase, or "
                       "use Numeric Filter / Hybrid mode.")
            return None
        results = idx.vector_search(q_emb, top_k=max(top_k * 5, top_k))
        if numeric:                                  # post-filter vector hits by ranges
            keep = idx.numeric_filter(numeric).index
            results = results[results.index.isin(keep)]
        results = _apply_categorical(results).head(top_k)

    elif search_mode == "Numeric Filter":
        results = _apply_categorical(idx.numeric_filter(numeric)).head(top_k)

    else:  # Hybrid
        vec = q_emb if q_emb is not None else np.zeros(_embedding_dim(emb, idx),
                                                       dtype=np.float32)
        results = idx.hybrid_search(text_query, vec,
                                    numeric_filters=numeric or None,
                                    top_k=max(top_k * 5, top_k), alpha=alpha)
        results = _apply_categorical(results).head(top_k)
    return results


# ── Main panel ────────────────────────────────────────────────────────────────

if run_search:
    targets = []
    if domain in ["Crops",     "Both"]: targets.append(("🌾 Crops",    crop_index, crop_emb, crop_filters))
    if domain in ["Materials", "Both"]: targets.append(("⚗️ Materials", mat_index,  mat_emb,  mat_filters))

    # show how the query was interpreted, so behaviour is transparent
    parsed_filters, parsed_text = parse_query(keyword, _ALL_COLS)
    if keyword:
        bits = []
        if parsed_text:
            bits.append(f"text = `{parsed_text}`")
        for col, (lo, hi) in parsed_filters.items():
            lo_s = "−∞" if lo == -np.inf else f"{lo:g}"
            hi_s = "∞"  if hi ==  np.inf else f"{hi:g}"
            bits.append(f"`{col}` ∈ [{lo_s}, {hi_s}]")
        mode_note = ("semantic" if (search_mode in ("Vector Only", "Hybrid")
                                    and st_model is not None) else "literal")
        st.caption(f"Interpreted query ({mode_note} vector): "
                   + ("  ·  ".join(bits) if bits else "(empty)"))

    for label, idx, emb, filters in targets:
        st.subheader(label)

        try:
            results = do_search(idx, emb, filters, label)
        except Exception as exc:
            st.error(f"Search failed for {label}: {exc}")
            logger.exception("search failed for %s", label)
            continue

        if results is None or results.empty:
            st.info("No results found.")
            continue

        # choose display columns
        score_col = [c for c in results.columns if c.startswith("_score")]
        base_cols = {
            "🌾 Crops":    ["name", "species", "region", "yield_tons_per_ha",
                            "water_requirement_mm", "quality_score"],
            "⚗️ Materials": ["formula_pretty", "crystal_system", "band_gap",
                             "density", "quality_score", "electronic_character"],
        }
        show_cols = [c for c in base_cols.get(label, []) if c in results.columns]
        show_cols += score_col

        st.dataframe(
            results[show_cols].reset_index(drop=True),
            use_container_width=True,
        )

        # quality score sparkline
        if "quality_score" in results.columns:
            st.caption("Quality scores of returned results:")
            st.bar_chart(results["quality_score"].reset_index(drop=True))

        # ── cross-domain links: show materials related to each crop result ────
        if label.startswith("🌾") and crop_links is not None and not crop_links.empty:
            st.markdown("**🔗 Related materials** "
                        "<span style='color:#888;font-size:0.85em'>"
                        "(nearest by embedding similarity — exploratory, not a "
                        "validated relationship)</span>", unsafe_allow_html=True)

            shown_any = False
            for _, crow in results.iterrows():
                cname = str(crow.get("name", ""))
                cid   = crow.get("id", None)
                sub = crop_links[crop_links["crop_name"].astype(str) == cname]
                if sub.empty and cid is not None and "crop_id" in crop_links.columns:
                    sub = crop_links[crop_links["crop_id"].astype(str) == str(cid)]
                if sub.empty:
                    continue
                shown_any = True
                sub = sub.sort_values("similarity", ascending=False).head(3)
                with st.expander(f"{cname} → {len(sub)} related material(s)"):
                    cols = [c for c in ["material_formula", "material_id", "similarity"]
                            if c in sub.columns]
                    st.dataframe(sub[cols].reset_index(drop=True),
                                 use_container_width=True)
            if not shown_any:
                st.caption("No cross-domain links found for these crops "
                           "(similarity below threshold).")

        # ── reverse cross-domain links: crops related to each material result ──
        if label.startswith("⚗️") and mat_links is not None and not mat_links.empty:
            st.markdown("**🔗 Related crops** "
                        "<span style='color:#888;font-size:0.85em'>"
                        "(each material's nearest crops by embedding similarity — exploratory)</span>",
                        unsafe_allow_html=True)

            shown_any = False
            for _, mrow in results.iterrows():
                mid      = str(mrow.get("material_id", ""))
                mformula = str(mrow.get("formula_pretty", ""))
                sub = mat_links[mat_links["material_id"].astype(str) == mid]
                if sub.empty:
                    continue
                shown_any = True
                sub = sub.sort_values("similarity", ascending=False).head(3)
                with st.expander(f"{mformula or mid} → {len(sub)} related crop(s)"):
                    cols = [c for c in ["crop_name", "crop_id", "similarity"] if c in sub.columns]
                    st.dataframe(sub[cols].reset_index(drop=True), use_container_width=True)
            if not shown_any:
                st.caption("No related crops found for these materials.")

else:
    st.info("Configure your search in the sidebar and click **Search**.")

    # show dataset stats when idle
    col1, col2 = st.columns(2)
    with col1:
        if crop_index is not None:
            st.metric("Crop records indexed", len(crop_index.df))
    with col2:
        if mat_index is not None:
            st.metric("Material records indexed", len(mat_index.df))