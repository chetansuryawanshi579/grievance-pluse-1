"""Small-data complete-cohesion similarity grouping."""
from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd


def _present(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().lower()


def compatible_similarity(df: pd.DataFrame, text_similarity: np.ndarray) -> np.ndarray:
    """Blend text similarity with modest service/category evidence; district is ignored."""
    adjusted = np.asarray(text_similarity, dtype=float).copy()
    n = len(df)
    for i in range(n):
        for j in range(i + 1, n):
            boost, weight = 0.0, 0.0
            for field in ("service", "category"):
                a, b = _present(df.iloc[i].get(field)), _present(df.iloc[j].get(field))
                if a and b:
                    weight += 1
                    boost += 0.035 if a == b else -0.035
            if weight:
                adjusted[i, j] = adjusted[j, i] = float(np.clip(adjusted[i, j] + boost / weight, -1, 1))
    return adjusted


def _cluster_label(group: pd.DataFrame) -> str:
    text = " ".join(group["analytics_text"].fillna("").astype(str).str.lower())
    if any(term in text for term in ("verification", "सत्यापन", "प्रमाणीकरण", "certificate", "प्रमाणपत्र", "pending check")):
        return "Certificate verification delays"
    if any(term in text for term in ("portal", "otp", "upload", "submit", "पोर्टल", "जमा", "अपलोड")):
        return "Online portal submission issues"
    if any(term in text for term in ("record mismatch", "status update", "गलत स्थिति", "अभिलेख", "रिकॉर्ड", "स्थिति अपडेट")):
        return "Record mismatch or status updates"
    for field, prefix in (("category", "Cases tagged"), ("service_stage", "Cases at"), ("service", "Cases about")):
        values = group.get(field, pd.Series(dtype=object)).dropna().astype(str)
        if not values.empty:
            mode = values.mode().iloc[0]
            return f"{prefix} {mode.lower()}"
    return "Related grievance text pattern"


def form_clusters(df: pd.DataFrame, text_similarity: np.ndarray, threshold: float) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Greedy complete-link grouping keeps every pair above threshold (no long chains)."""
    n = len(df)
    if n == 0:
        return np.zeros((0, 0)), []
    similarity = compatible_similarity(df, text_similarity)
    np.fill_diagonal(similarity, 1.0)
    order = sorted(range(n), key=lambda i: int(np.sum(similarity[i] >= threshold)), reverse=True)
    groups: list[list[int]] = []
    for index in order:
        best = None
        best_score = -1.0
        for group_index, members in enumerate(groups):
            score = float(np.min(similarity[index, members]))
            if score >= threshold and score > best_score:
                best, best_score = group_index, score
        if best is None:
            groups.append([index])
        else:
            groups[best].append(index)
    clustered = [members for members in groups if len(members) >= 2]
    # Stable order helps officers find the same pattern after reruns.
    clustered.sort(key=lambda members: min(pd.to_datetime(df.iloc[members]["submitted_at"], errors="coerce").dropna().tolist(), default=pd.Timestamp.max))
    output: list[dict[str, Any]] = []
    labels = np.full(n, -1, dtype=int)
    for cluster_num, members in enumerate(clustered, 1):
        for idx in members:
            labels[idx] = cluster_num
        if len(members) == 1:
            cohesion = 1.0
        else:
            sub = similarity[np.ix_(members, members)]
            cohesion = float(np.mean(sub[np.triu_indices(len(members), 1)]))
        dates = pd.to_datetime(df.iloc[members]["submitted_at"], errors="coerce").dropna()
        row = df.iloc[members]
        values = row["language"].dropna().astype(str).value_counts()
        langs = ", ".join(values.index[:3]) if not values.empty else "Unknown"
        districts = row.get("district", pd.Series(dtype=object)).dropna().astype(str).nunique()
        representative = min(members, key=lambda i: -float(np.mean(similarity[i, members])))
        scores = {i: float(similarity[i, representative]) for i in members}
        label = _cluster_label(row)
        date_label = f"{dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}" if not dates.empty else "dates unavailable"
        summary = f"{len(members)} distinct cases across {date_label}; languages: {langs}; {districts} districts represented."
        output.append({"members": members, "label": label, "summary": summary, "cohesion": cohesion,
                       "member_scores": scores, "languages": langs, "district_count": int(districts)})
    return similarity, output


def cluster_confidence(cohesion: float, count: int) -> tuple[str, str]:
    if count >= 4 and cohesion >= 0.78:
        return "Medium", "Several cases show consistent similarity; thresholds are not locally calibrated."
    if count >= 3 and cohesion >= 0.65:
        return "Low", "The group is plausible but requires officer review; thresholds are not locally calibrated."
    return "Needs review", "Small group or weak cohesion; inspect examples before treating these cases as one issue."
