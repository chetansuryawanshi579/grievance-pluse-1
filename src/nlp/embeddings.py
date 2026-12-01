"""Lazy multilingual embedding model with an explicit TF-IDF fallback."""
from __future__ import annotations

import os
import warnings
from functools import lru_cache
from typing import Any

import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@st.cache_resource(show_spinner=False)
def _load_model() -> Any:
    from sentence_transformers import SentenceTransformer

    cache_dir = os.environ.get("SENTENCE_TRANSFORMERS_HOME")
    return SentenceTransformer(MODEL_NAME, cache_folder=cache_dir, device="cpu")


@st.cache_data(show_spinner=False, max_entries=6)
def compute_similarity(texts: tuple[str, ...], _cache_key: str = "") -> tuple[np.ndarray, str, str | None]:
    """Return a cosine matrix, method label and optional fallback warning."""
    if os.environ.get("GRIEVANCE_MODEL_MODE", "auto").strip().lower() != "tfidf":
        try:
            model = _load_model()
            vectors = model.encode(list(texts), batch_size=32, show_progress_bar=False, normalize_embeddings=True)
            matrix = cosine_similarity(np.asarray(vectors, dtype=np.float32))
            return matrix, f"Multilingual embeddings: {MODEL_NAME}", None
        except Exception as exc:
            # Do not print/log the input text. Show only a concise model status to the operator.
            warning = f"Multilingual model unavailable ({type(exc).__name__}); TF-IDF fallback is active. Cross-language matching is limited."
    else:
        warning = "TF-IDF fallback selected by GRIEVANCE_MODEL_MODE. Cross-language matching is limited."
    safe_texts = [text if text.strip() else "empty" for text in texts]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, max_features=60000)
        word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, max_features=40000, token_pattern=r"(?u)\b\w+\b")
        char_matrix = char.fit_transform(safe_texts)
        word_matrix = word.fit_transform(safe_texts)
        matrix = 0.75 * cosine_similarity(char_matrix) + 0.25 * cosine_similarity(word_matrix)
    return np.asarray(matrix, dtype=np.float32), "TF-IDF character and word fallback", warning
