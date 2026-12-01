"""Validation helpers for a local, officer-moderated research contribution queue."""
from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse


EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)")
AADHAAR_RE = re.compile(r"(?<!\d)\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)")
PRIVATE_WORDS_RE = re.compile(r"\b(aadhaar|aadhar|phone number|mobile number|email address|home address|street address|account number)\b", re.IGNORECASE)


def contains_obvious_personal_data(text: str) -> bool:
    """Catch common direct identifiers; this is a guardrail, not full PII detection."""
    return bool(EMAIL_RE.search(text) or PHONE_RE.search(text) or AADHAAR_RE.search(text) or PRIVATE_WORDS_RE.search(text))


def validate_research_submission(values: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    title = str(values.get("title", "")).strip()
    description = str(values.get("description", "")).strip()
    state_code = str(values.get("state_code", "")).strip()
    district_code = str(values.get("district_code", "")).strip()
    evidence_url = str(values.get("evidence_url", "")).strip()
    if not 8 <= len(title) <= 120:
        errors.append("Title must be between 8 and 120 characters.")
    if not 30 <= len(description) <= 3000:
        errors.append("Description must be between 30 and 3,000 characters.")
    if not state_code.isdigit() or not district_code.isdigit():
        errors.append("Choose a state and district from the LGD directory.")
    if contains_obvious_personal_data(f"{title}\n{description}"):
        errors.append("Remove personal identifiers such as phone numbers, email addresses, Aadhaar numbers, or private addresses.")
    if evidence_url:
        parsed = urlparse(evidence_url)
        if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password:
            errors.append("Evidence links must be public HTTPS URLs without embedded credentials.")
        if len(evidence_url) > 500:
            errors.append("Evidence URL must be 500 characters or fewer.")
    if not bool(values.get("no_personal_data_confirmed")):
        errors.append("Confirm that the report contains no personal citizen information.")
    return errors
