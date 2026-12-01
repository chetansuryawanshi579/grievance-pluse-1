"""Small, safe search over the currently loaded grievance frame."""
from __future__ import annotations

import pandas as pd


SEARCH_COLUMNS = (
    "case_id", "complaint_text", "analytics_text", "state", "district", "department",
    "service", "category", "subcategory", "status", "language",
)


def search_grievances(frame: pd.DataFrame, query: str) -> pd.DataFrame:
    """Return rows matching a case identifier, label, or text field."""
    if frame.empty or not str(query).strip():
        return frame.copy()
    needle = str(query).strip().casefold()
    columns = [column for column in SEARCH_COLUMNS if column in frame.columns]
    if not columns:
        return frame.iloc[0:0].copy()
    mask = pd.Series(False, index=frame.index)
    for column in columns:
        mask |= frame[column].fillna("").astype(str).str.casefold().str.contains(needle, regex=False)
    return frame.loc[mask].copy()
