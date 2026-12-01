"""Text normalization, language hints and redaction for analytics copies."""
from __future__ import annotations

import re
import unicodedata

EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", re.IGNORECASE)
URL_RE = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d .()\-/]{7,}\d)(?!\w)")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
LATIN_RE = re.compile(r"[A-Za-z]")


def detect_language(text: str) -> str:
    devanagari = len(DEVANAGARI_RE.findall(text))
    latin = len(LATIN_RE.findall(text))
    if devanagari and latin:
        return "Mixed Hindi-English"
    if devanagari:
        return "Hindi"
    if latin:
        return "English"
    return "Unknown"


def prepare_text(text: str) -> tuple[str, str]:
    """Create redacted, normalized analysis text without changing the local-review copy."""
    language = detect_language(text)
    clean = unicodedata.normalize("NFKC", text)
    clean = EMAIL_RE.sub(" [EMAIL] ", clean)
    clean = URL_RE.sub(" [URL] ", clean)
    clean = PHONE_RE.sub(" [PHONE] ", clean)
    clean = re.sub(r"(.)\1{3,}", r"\1\1", clean)
    clean = re.sub(r"\s+", " ", clean).strip().lower()
    return clean, language


def redact_for_display(text: str) -> str:
    clean = EMAIL_RE.sub("[redacted email]", str(text))
    clean = URL_RE.sub("[redacted URL]", clean)
    return PHONE_RE.sub("[redacted phone]", clean)
