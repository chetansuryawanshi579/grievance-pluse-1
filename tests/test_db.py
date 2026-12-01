from datetime import date, datetime

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from src.db import (add_intervention, add_research_submission, add_review, get_engine, has_synthetic, history_for, init_db,
                    insert_grievance_rows, list_interventions, list_research_submissions, list_reviews, load_grievances,
                    load_latest_analysis, reset_synthetic, resolve_database_url, save_analysis,
                    moderate_research_submission, update_intervention)


def test_demo_reset_preserves_imported_rows():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    init_db(engine)
    base = {"case_id": "SYN-1", "submitted_at": datetime(2026, 1, 1), "complaint_text": "synthetic",
            "analytics_text": "synthetic"}
    insert_grievance_rows([base], source="synthetic", engine=engine)
    imported = {**base, "case_id": "PILOT-1", "complaint_text": "imported", "analytics_text": "imported"}
    insert_grievance_rows([imported], source="imported", engine=engine)
    assert has_synthetic(engine)
    assert reset_synthetic(engine) == 1
    result = load_grievances(engine)
    assert result["case_id"].tolist() == ["PILOT-1"]


def test_reviews_interventions_and_analysis_survive_database_reload():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    init_db(engine)
    frame = pd.DataFrame([
        {"case_id": "P-1", "submitted_at": datetime(2026, 1, 1), "analytics_text": "pending verification"},
        {"case_id": "P-2", "submitted_at": datetime(2026, 1, 2), "analytics_text": "verification pending"},
    ])
    groups = [{"members": [0, 1], "member_scores": {0: 1.0, 1: 0.84}, "label": "Verification delay",
               "summary": "Two distinct example cases", "cohesion": 0.84}]
    save_analysis(frame, groups, "TF-IDF fallback", 0.62, {"recurrence_min_cases": 3}, "demo-hash", engine)
    run, clusters = load_latest_analysis("demo-hash", engine)
    cluster_id = clusters[0]["cluster_id"]
    assert run["model_label"] == "TF-IDF fallback"
    assert len(clusters[0]["members"]) == 2

    add_review(cluster_id, "confirmed", "Verification backlog", "Five records checked", engine)
    assert list_reviews(engine).iloc[0]["decision"] == "confirmed"
    intervention_id = add_intervention({
        "cluster_id": cluster_id, "action_description": "Review pending queue", "linked_hypothesis": "Verification backlog",
        "owner_team": "Revenue desk", "due_date": date(2026, 2, 1), "review_date": date(2026, 2, 7),
        "started_on": date(2026, 1, 5), "status": "proposed", "notes": "", "outcome_review": "",
    }, engine)
    update_intervention(intervention_id, {"status": "in progress", "outcome_review": "Queue reviewed"}, engine)
    assert list_interventions(engine).iloc[0]["status"] == "in progress"
    assert len(history_for(intervention_id, engine)) >= 3


def test_postgres_url_is_normalized_for_psycopg(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgres://demo-user@db.example/demo")
    assert resolve_database_url() == "postgresql+psycopg://demo-user@db.example/demo"


def test_local_research_submission_and_moderation_are_persisted():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    init_db(engine)
    values = {"title": "Certificate service delay", "description": "Example evidence describes delays in certificate processing.",
              "state_code": "23", "state_name": "Madhya Pradesh", "district_code": "390",
              "district_name": "Anuppur", "department": "Revenue", "category": "Service delay",
              "observed_on": date(2026, 1, 1), "evidence_url": None}
    submission_id = add_research_submission(values, engine)
    queued = list_research_submissions(engine)
    assert queued.iloc[0]["submission_id"] == submission_id
    assert queued.iloc[0]["provenance"] == "user-submitted, unverified"
    assert queued.iloc[0]["status"] == "pending review"
    moderate_research_submission(submission_id, "needs clarification", "Evidence link is missing.", engine)
    reviewed = list_research_submissions(engine).iloc[0]
    assert reviewed["status"] == "needs clarification"
    assert reviewed["moderation_note"] == "Evidence link is missing."
