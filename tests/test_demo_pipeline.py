import pandas as pd

from src.analytics.clustering import form_clusters
from src.ingest import validate_dataframe
from src.nlp.embeddings import compute_similarity


def test_synthetic_demo_uses_fallback_and_keeps_ambiguous_cases_unclustered(monkeypatch):
    monkeypatch.setenv("GRIEVANCE_MODEL_MODE", "tfidf")
    source = pd.read_csv("data/synthetic_demo.csv", keep_default_na=False)
    rows, errors = validate_dataframe(source)
    frame = pd.DataFrame(rows)
    frame["submitted_at"] = pd.to_datetime(frame["submitted_at"])
    matrix, label, warning = compute_similarity(tuple(frame["analytics_text"]), "seed-fallback-pipeline")
    _, clusters = form_clusters(frame, matrix, threshold=0.62)
    clustered = sum(len(cluster["members"]) for cluster in clusters)
    assert len(rows) == 180
    assert errors.empty
    assert "TF-IDF" in label
    assert "Cross-language matching is limited" in warning
    assert clusters
    assert 0 < len(frame) - clustered < len(frame)
