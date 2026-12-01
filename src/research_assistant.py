"""Deterministic question answering over loaded data; no generated facts."""
from __future__ import annotations

from typing import Any

import pandas as pd


def answer_question(question: str, frame: pd.DataFrame,
                    clusters: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Answer a small set of count/ranking questions with inspectable evidence."""
    query = str(question).strip().casefold()
    if not query:
        return {"answer": "Ask a question about the records currently loaded.", "evidence": [],
                "source": "No query"}
    source = " · ".join(sorted(set(frame.get("source", pd.Series(dtype=str)).dropna().astype(str)))) or "No source records"
    if frame.empty:
        return {"answer": "There are no records in the current data view, so I cannot calculate an answer.",
                "evidence": [], "source": source}
    if any(term in query for term in ("repeat", "cluster", "recurring", "similar issue")):
        rows = sorted(clusters or [], key=lambda item: int(item.get("case_count", item.get("count", 0)) or 0), reverse=True)
        if not rows:
            return {"answer": "No saved cluster analysis is available for this data view. Run analysis in About & Settings first.",
                    "evidence": [], "source": source}
        evidence = [{"Issue cluster": item.get("label", "Unlabelled cluster"),
                     "Distinct cases": int(item.get("case_count", item.get("count", 0)) or 0),
                     "Cohesion score": item.get("cohesion")} for item in rows[:5]]
        return {"answer": f"The latest saved analysis contains {len(rows)} issue clusters. The table shows the five largest by distinct case count.",
                "evidence": evidence, "source": source}
    if any(term in query for term in ("reopen", "reopened")) and "reopened" in frame:
        count = int(frame["reopened"].fillna(False).astype(bool).sum())
        return {"answer": f"{count} of {len(frame)} cases in this view are marked reopened.",
                "evidence": [{"Measure": "Reopened cases", "Count": count, "Rows": len(frame)}], "source": source}
    if "appeal" in query and "appealed" in frame:
        count = int(frame["appealed"].fillna(False).astype(bool).sum())
        return {"answer": f"{count} of {len(frame)} cases in this view are marked appealed.",
                "evidence": [{"Measure": "Appealed cases", "Count": count, "Rows": len(frame)}], "source": source}
    grouping = next((field for field in ("district", "department", "service", "category", "status")
                     if field in frame and field in query), None)
    if grouping:
        counts = (frame[grouping].fillna("Unknown").astype(str).value_counts()
                  .head(5).rename_axis(grouping.title()).reset_index(name="Cases"))
        if counts.empty:
            return {"answer": f"There are no {grouping} values in this view.", "evidence": [], "source": source}
        leader = counts.iloc[0]
        return {"answer": f"Most cases in this view are labelled {leader[grouping.title()]} ({int(leader['Cases'])} of {len(frame)}).",
                "evidence": counts.to_dict("records"), "source": source}
    if any(term in query for term in ("how many", "total", "number of", "count", "records", "cases")):
        return {"answer": f"There are {len(frame)} records in the current data view.",
                "evidence": [{"Measure": "Records in current view", "Count": len(frame)}], "source": source}
    return {"answer": "I can answer counts for districts, departments, services, categories, status, reopened cases, appeals, and saved repeat-issue clusters. I do not have evidence for this question in the loaded data.",
            "evidence": [], "source": source}
