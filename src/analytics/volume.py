"""Conservative complaint-rate helper for repeated period-level denominators."""
from __future__ import annotations

import pandas as pd


def rate_for_period(all_cases: pd.DataFrame, cluster_cases: pd.DataFrame,
                    start: pd.Timestamp | str, end: pd.Timestamp | str) -> dict | None:
    """Return complaints per 1,000 transactions when a consistent volume exists.

    `service_volume` is interpreted as a period-level denominator repeated on case
    rows. For every service/district/week represented by the issue, all rows must
    agree on one positive denominator. Inconsistent or incomplete values suppress
    the rate rather than guessing how values should be aggregated.
    """
    if all_cases.empty or cluster_cases.empty or "service_volume" not in all_cases:
        return None
    full = all_cases.copy()
    full["submitted_at"] = pd.to_datetime(full["submitted_at"], errors="coerce")
    full["service_volume"] = pd.to_numeric(full["service_volume"], errors="coerce")
    cluster = cluster_cases.copy()
    cluster["submitted_at"] = pd.to_datetime(cluster["submitted_at"], errors="coerce")
    lower, upper = pd.Timestamp(start), pd.Timestamp(end)
    issue_period = cluster[(cluster["submitted_at"] >= lower) & (cluster["submitted_at"] < upper)]
    for field in ("service", "district"):
        if field not in full:
            return None
        full[field] = full[field].fillna("Unknown").astype(str)
        cluster[field] = cluster[field].fillna("Unknown").astype(str)
    full["week"] = full["submitted_at"].dt.to_period("W-SUN")
    cluster["week"] = cluster["submitted_at"].dt.to_period("W-SUN")
    pairs = set(zip(cluster["service"], cluster["district"]))
    period_full = full[(full["submitted_at"] >= lower) & (full["submitted_at"] < upper)]
    period_full = period_full[[((service, district) in pairs) for service, district in zip(period_full["service"], period_full["district"])]]
    keys = set(zip(period_full["service"], period_full["district"], period_full["week"]))
    if not keys:
        return None
    denominator = 0.0
    for service, district, week in keys:
        scoped = full[(full["service"] == service) & (full["district"] == district) & (full["week"] == week)]
        values = scoped["service_volume"].dropna().unique()
        if scoped.empty or scoped["service_volume"].isna().any() or len(values) != 1 or float(values[0]) <= 0:
            return None
        denominator += float(values[0])
    if denominator <= 0:
        return None
    count = int(issue_period["case_id"].astype(str).nunique())
    return {"count": count, "denominator": denominator, "per_1000": count / denominator * 1000,
            "window_start": lower, "window_end": upper}
