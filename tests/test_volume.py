import pandas as pd

from src.analytics.volume import rate_for_period


def test_zero_after_count_can_still_use_a_period_denominator():
    all_cases = pd.DataFrame([
        {"case_id": "I-1", "submitted_at": "2026-01-01", "service": "Certificate", "district": "North", "service_volume": 1000},
        {"case_id": "OTHER-1", "submitted_at": "2026-01-10", "service": "Certificate", "district": "North", "service_volume": 1000},
    ])
    cluster_cases = all_cases.iloc[[0]]
    rate = rate_for_period(all_cases, cluster_cases, "2026-01-05", "2026-01-12")
    assert rate["count"] == 0
    assert rate["per_1000"] == 0
    assert rate["denominator"] == 1000


def test_inconsistent_volume_suppresses_rate():
    all_cases = pd.DataFrame([
        {"case_id": "I-1", "submitted_at": "2026-01-01", "service": "Certificate", "district": "North", "service_volume": 1000},
        {"case_id": "OTHER-1", "submitted_at": "2026-01-02", "service": "Certificate", "district": "North", "service_volume": 1100},
    ])
    assert rate_for_period(all_cases, all_cases.iloc[[0]], "2025-12-28", "2026-01-04") is None


def test_incomplete_volume_suppresses_rate():
    all_cases = pd.DataFrame([
        {"case_id": "I-1", "submitted_at": "2026-01-01", "service": "Certificate", "district": "North", "service_volume": 1000},
        {"case_id": "OTHER-1", "submitted_at": "2026-01-02", "service": "Certificate", "district": "North", "service_volume": None},
    ])
    assert rate_for_period(all_cases, all_cases.iloc[[0]], "2025-12-28", "2026-01-04") is None
