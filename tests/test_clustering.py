import numpy as np
import pandas as pd

from src.analytics.clustering import form_clusters


def test_complete_cohesion_does_not_form_a_long_chain():
    frame = pd.DataFrame({
        "case_id": ["A", "B", "C"],
        "submitted_at": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
        "analytics_text": ["alpha", "beta", "gamma"],
        "language": ["English"] * 3,
        "district": ["North", "South", "West"],
        "service": ["Certificates"] * 3,
        "category": ["Delay"] * 3,
    })
    similarity = np.array([[1.0, 0.80, 0.50], [0.80, 1.0, 0.80], [0.50, 0.80, 1.0]])
    _, groups = form_clusters(frame, similarity, 0.70)
    assert len(groups) == 1
    assert len(groups[0]["members"]) == 2
    assert groups[0]["cohesion"] >= 0.70


def test_district_does_not_prevent_cross_district_matches():
    frame = pd.DataFrame({
        "case_id": ["A", "B"], "submitted_at": pd.to_datetime(["2026-01-01", "2026-01-02"]),
        "analytics_text": ["portal error", "portal error"], "language": ["English"] * 2,
        "district": ["North", "South"], "service": ["Portal"] * 2, "category": ["Error"] * 2,
    })
    _, groups = form_clusters(frame, np.array([[1.0, 0.75], [0.75, 1.0]]), 0.70)
    assert len(groups) == 1
    assert len(groups[0]["members"]) == 2
