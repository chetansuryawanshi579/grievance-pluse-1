"""Configurable count-based emerging issue alerts."""
from __future__ import annotations

import pandas as pd

from src.analytics.volume import rate_for_period


def emerging_alerts(df: pd.DataFrame, membership: dict[str, str], minimum_cases: int = 5,
                    spike_multiplier: float = 1.5, location_minimum: int = 5) -> pd.DataFrame:
    if df.empty or "submitted_at" not in df:
        return pd.DataFrame()
    work = df.copy()
    work["submitted_at"] = pd.to_datetime(work["submitted_at"], errors="coerce")
    work = work.dropna(subset=["submitted_at"])
    work["cluster_id"] = work["case_id"].astype(str).map(membership)
    work = work[work["cluster_id"].notna()]
    if work.empty:
        return pd.DataFrame()
    latest_week = work["submitted_at"].dt.to_period("W-SUN").max()
    week = work["submitted_at"].dt.to_period("W-SUN")
    last = week == latest_week
    previous = (week < latest_week) & (week >= latest_week - 4)
    rows = []
    for cluster_id, group in work.groupby("cluster_id"):
        current = group.loc[last & (work["cluster_id"] == cluster_id)]
        if current.empty:
            continue
        prev_counts = group.loc[previous & (work["cluster_id"] == cluster_id)].groupby(week).size()
        baseline = float(prev_counts.reindex([latest_week - i for i in range(1, 5)], fill_value=0).mean())
        current_count = int(current["case_id"].nunique())
        ratio = current_count / baseline if baseline > 0 else (float("inf") if current_count else 0.0)
        if current_count >= minimum_cases and ratio >= spike_multiplier:
            latest_start = latest_week.start_time
            rate = rate_for_period(df, group, latest_start, latest_start + pd.Timedelta(days=7))
            rows.append({"cluster_id": cluster_id, "label": current.get("cluster_label", pd.Series([cluster_id])).iloc[0],
                         "latest_week": str(latest_week), "latest_count": current_count,
                         "prior_four_week_average": baseline, "multiplier": ratio,
                         "rate_per_1000": rate["per_1000"] if rate else None,
                         "rate_denominator": rate["denominator"] if rate else None,
                         "districts": ", ".join(
                             f"{district} ({count})" for district, count in current.groupby("district").size().items()
                             if count >= location_minimum
                         )})
    return pd.DataFrame(rows).sort_values("latest_count", ascending=False) if rows else pd.DataFrame()
