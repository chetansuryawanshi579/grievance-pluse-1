"""CSV validation and privacy-conscious analytics preparation."""
from __future__ import annotations

import io
import re
import uuid
from datetime import datetime
from typing import Any

import pandas as pd

from src.nlp.preprocess import prepare_text

REQUIRED = ("case_id", "submitted_at", "complaint_text")
OPTIONAL = (
    "department", "service", "category", "subcategory", "language", "district", "status", "service_stage",
    "resolution_code", "resolution_summary", "days_open", "reopened", "appealed", "feedback_rating",
    "service_standard_days", "service_volume",
)
ALLOWED = set(REQUIRED + OPTIONAL)
PERSONAL_COLUMNS = {"name", "full_name", "citizen_name", "phone", "mobile", "telephone", "email", "email_address",
                    "address", "street_address", "house_address", "aadhaar", "aadhar", "national_id", "phone_number",
                    "mobile_number", "contact_number", "emailaddress", "fullname", "nationalid", "date_of_birth", "birth_date", "dob"}


def _column_name(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def is_personal_column(value: Any) -> bool:
    normalized = _column_name(value)
    compact = normalized.replace("_", "")
    return (normalized in PERSONAL_COLUMNS or any(marker in compact for marker in
            ("phone", "mobile", "telephone", "email", "address", "aadhaar", "aadhar", "nationalid", "citizenname", "fullname"))
            or "name" in normalized.split("_"))


def validate_dataframe(frame: pd.DataFrame, existing_case_ids: set[str] | None = None) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Return accepted database rows and a row-level validation report."""
    existing_case_ids = existing_case_ids or set()
    normalized = frame.copy()
    normalized.columns = [_column_name(col) for col in normalized.columns]
    duplicate_columns = normalized.columns[normalized.columns.duplicated()].tolist()
    errors: list[dict[str, Any]] = []
    if duplicate_columns:
        errors.append({"row": "file", "case_id": "", "error": "Duplicate columns after normalization: " + ", ".join(duplicate_columns)})
    forbidden = sorted(col for col in normalized.columns if is_personal_column(col))
    if forbidden:
        errors.append({"row": "file", "case_id": "", "error": "Remove personal identifier columns before import: " + ", ".join(forbidden)})
        return [], pd.DataFrame(errors, columns=["row", "case_id", "error"])
    if duplicate_columns:
        return [], pd.DataFrame(errors, columns=["row", "case_id", "error"])
    missing = sorted(set(REQUIRED) - set(normalized.columns))
    if missing:
        errors.append({"row": "file", "case_id": "", "error": "Missing required columns: " + ", ".join(missing)})
        return [], pd.DataFrame(errors)

    seen = set(existing_case_ids)
    accepted: list[dict[str, Any]] = []
    for idx, source in normalized.iterrows():
        row_number = int(idx) + 2 if isinstance(idx, int) else len(accepted) + len(errors) + 2
        row_errors: list[str] = []
        case_id = str(source.get("case_id", "")).strip()
        text = str(source.get("complaint_text", "")).strip()
        if not case_id or case_id.lower() in {"nan", "none"}:
            row_errors.append("case_id is required")
        elif re.search(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b|(?:\+?\d[\d ()-]{8,}\d)", case_id):
            row_errors.append("case_id must be a non-personal reference")
        elif case_id in seen:
            row_errors.append("case_id must be unique (duplicate in file or existing data)")
        if not text or text.lower() in {"nan", "none"}:
            row_errors.append("complaint_text is required")
        try:
            submitted = pd.to_datetime(source.get("submitted_at"), errors="raise", utc=True).tz_convert(None).to_pydatetime()
            if not isinstance(submitted, datetime):
                raise ValueError
        except Exception:
            submitted = None
            row_errors.append("submitted_at must be a valid date or timestamp")
        parsed: dict[str, Any] = {"case_id": case_id, "submitted_at": submitted, "complaint_text": text}
        for column in OPTIONAL:
            value = source.get(column)
            if isinstance(value, str) and not value.strip():
                value = None
            if pd.isna(value) if not isinstance(value, (list, dict)) else False:
                value = None
            if column in {"days_open", "service_standard_days"} and value is not None:
                try:
                    number = float(value)
                    if number < 0 or not number.is_integer():
                        raise ValueError
                    value = int(number)
                except (ValueError, TypeError):
                    row_errors.append(f"{column} must be a non-negative whole number")
                    value = None
            elif column == "service_volume" and value is not None:
                try:
                    value = float(value)
                    if value < 0:
                        raise ValueError
                except (ValueError, TypeError):
                    row_errors.append("service_volume must be a non-negative number")
                    value = None
            elif column == "feedback_rating" and value is not None:
                try:
                    value = float(value)
                except (ValueError, TypeError):
                    row_errors.append("feedback_rating must be numeric")
                    value = None
            elif column in {"reopened", "appealed"} and value is not None:
                normalized_bool = str(value).strip().lower()
                if normalized_bool in {"true", "1", "yes", "y"}:
                    value = True
                elif normalized_bool in {"false", "0", "no", "n"}:
                    value = False
                else:
                    row_errors.append(f"{column} must be true/false or yes/no")
                    value = None
            elif value is not None:
                value = str(value).strip()
                if not value or value.lower() == "nan":
                    value = None
            parsed[column] = value
        if row_errors:
            errors.append({"row": row_number, "case_id": case_id, "error": "; ".join(row_errors)})
            continue
        analytics, language = prepare_text(text)
        parsed["analytics_text"] = analytics
        if not parsed.get("language"):
            parsed["language"] = language
        seen.add(case_id)
        accepted.append(parsed)
    return accepted, pd.DataFrame(errors, columns=["row", "case_id", "error"])


def parse_csv_bytes(raw: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(raw), keep_default_na=False)


def template_csv() -> bytes:
    columns = list(REQUIRED + OPTIONAL)
    return (",".join(columns) + "\n").encode("utf-8")


def csv_with_demo_ids(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compatibility helper for callers that need unique batch-independent IDs."""
    for row in rows:
        row.setdefault("batch_id", str(uuid.uuid4()))
    return rows
