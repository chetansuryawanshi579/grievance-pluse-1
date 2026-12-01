"""Descriptive factor comparisons for review, not causal inference."""
from __future__ import annotations

import pandas as pd

FACTORS = ("service_stage", "category", "subcategory", "resolution_code", "district", "status", "reopened", "appealed", "feedback_rating", "delay_over_standard")


def compare_factors(df: pd.DataFrame, case_ids: set[str]) -> pd.DataFrame:
    work = df.copy()
    if {"days_open", "service_standard_days"}.issubset(work.columns):
        days_open = pd.to_numeric(work["days_open"], errors="coerce")
        standards = pd.to_numeric(work["service_standard_days"], errors="coerce")
        work["delay_over_standard"] = pd.NA
        known = days_open.notna() & standards.notna()
        work.loc[known, "delay_over_standard"] = (days_open[known] > standards[known]).map({True: "Over standard", False: "At or within standard"})
    cluster = work[work["case_id"].astype(str).isin(case_ids)]
    baseline = work
    if not cluster.empty and "service" in work:
        service = cluster["service"].dropna().astype(str).mode()
        if not service.empty:
            scoped = work[work["service"].astype(str) == service.iloc[0]]
            if not scoped.empty:
                baseline = scoped
    if baseline is work and not cluster.empty and "department" in work:
        department = cluster["department"].dropna().astype(str).mode()
        if not department.empty:
            scoped = work[work["department"].astype(str) == department.iloc[0]]
            if not scoped.empty:
                baseline = scoped
    rows = []
    for field in FACTORS:
        if field not in work or cluster.empty:
            continue
        cluster_values = cluster[field].dropna().astype(str)
        c = cluster_values.value_counts()
        b = baseline[field].dropna().astype(str).value_counts()
        cluster_denominator = len(cluster_values)
        baseline_denominator = int(b.sum())
        for value, count in c.head(4).items():
            base_n = int(b.get(value, 0))
            cluster_share = count / max(cluster_denominator, 1)
            base_share = base_n / max(baseline_denominator, 1)
            difference = cluster_share - base_share
            evidence = "Medium" if count >= 5 and difference >= 0.10 else "Low"
            rows.append({"factor": field, "value": value, "cluster_count": int(count),
                         "cluster_share": cluster_share, "baseline_count": base_n,
                         "baseline_share": base_share, "difference": difference,
                         "evidence": evidence,
                         "independent_support": "Not available in this dataset"})
    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(["difference", "cluster_count"], ascending=False)
    return result


def factor_explanation(row: pd.Series) -> str:
    return (f"Possible factor: {row['value']} in {row['factor']}. "
            f"{int(row['cluster_count'])} of the cluster cases ({row['cluster_share']:.0%}) carry this tag, "
            f"compared with {row['baseline_share']:.0%} of the same-service or department baseline. "
            "This is an association to investigate; it does not prove the factor caused the complaints.")
