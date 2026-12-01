from src.contributions import contains_obvious_personal_data, validate_research_submission


def valid_values(**overrides):
    values = {"title": "Certificate queue delays", "description": "Residents report repeated delays when checking the status of public certificates.",
              "state_code": "23", "district_code": "390", "evidence_url": "https://example.gov.in/report",
              "no_personal_data_confirmed": True}
    values.update(overrides)
    return values


def test_valid_local_research_contribution_passes():
    assert validate_research_submission(valid_values()) == []


def test_submission_rejects_obvious_personal_identifiers():
    values = valid_values(description="Call me at 9876543210 about this certificate delay and status.")
    assert contains_obvious_personal_data(values["description"])
    assert any("personal identifiers" in error for error in validate_research_submission(values))


def test_submission_requires_confirmation_and_safe_evidence_url():
    values = valid_values(no_personal_data_confirmed=False, evidence_url="javascript:alert(1)")
    errors = validate_research_submission(values)
    assert any("HTTPS" in error for error in errors)
    assert any("Confirm" in error for error in errors)


def test_submission_rejects_non_numeric_geography_codes():
    assert any("LGD directory" in error for error in validate_research_submission(valid_values(state_code="23&x=1")))
