import numpy as np

from src.nlp import embeddings


def test_tfidf_fallback_is_labelled_and_returns_similarity(monkeypatch):
    monkeypatch.setenv("GRIEVANCE_MODEL_MODE", "tfidf")
    texts = ("certificate verification pending", "verification is still pending", "portal submission error")
    matrix, label, warning = embeddings.compute_similarity(texts, "tfidf-test")
    assert matrix.shape == (3, 3)
    assert np.allclose(np.diag(matrix), 1.0)
    assert "TF-IDF" in label
    assert "Cross-language matching is limited" in warning


def test_model_load_failure_uses_explicit_fallback(monkeypatch):
    monkeypatch.delenv("GRIEVANCE_MODEL_MODE", raising=False)

    def fail_load():
        raise OSError("model download unavailable")

    monkeypatch.setattr(embeddings, "_load_model", fail_load)
    matrix, label, warning = embeddings.compute_similarity(
        ("status update", "status update pending"), "download-failure-test"
    )
    assert matrix.shape == (2, 2)
    assert "TF-IDF" in label
    assert "model unavailable" in warning
    assert "Cross-language matching is limited" in warning
