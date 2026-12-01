import pandas as pd

from src.ingest import validate_dataframe
from src.nlp.preprocess import prepare_text, redact_for_display


def test_valid_rows_are_redacted_only_in_analytics_copy():
    source = pd.DataFrame([{
        "case_id": "PILOT-01", "submitted_at": "2026-11-01", "complaint_text": "Status pending; call 9876543210 or a.person@example.org",
    }])
    rows, errors = validate_dataframe(source)
    assert errors.empty
    assert rows[0]["case_id"] == "PILOT-01"
    assert "9876543210" in rows[0]["complaint_text"]  # retained for local review
    assert "9876543210" not in rows[0]["analytics_text"]
    assert "example.org" not in rows[0]["analytics_text"]


def test_personal_identifier_columns_reject_the_file():
    source = pd.DataFrame([{
        "case_id": "PILOT-01", "submitted_at": "2026-11-01", "complaint_text": "test",
        "Email Address": "person@example.org",
    }])
    rows, errors = validate_dataframe(source)
    assert rows == []
    assert "personal identifier columns" in errors.iloc[0]["error"]


def test_invalid_rows_are_reported_and_not_accepted():
    source = pd.DataFrame([{
        "case_id": "PILOT-01", "submitted_at": "not-a-date", "complaint_text": "",
    }])
    rows, errors = validate_dataframe(source)
    assert rows == []
    assert len(errors) == 1
    assert "submitted_at" in errors.iloc[0]["error"]
    assert "complaint_text" in errors.iloc[0]["error"]


def test_display_redaction_covers_email_phone_and_url():
    result = redact_for_display("Email a@b.com phone 9876543210 https://example.com/case")
    assert "a@b.com" not in result
    assert "9876543210" not in result
    assert "https://" not in result


def test_language_hint_marks_mixed_script():
    _, language = prepare_text("प्रमाणपत्र status pending")
    assert language == "Mixed Hindi-English"
