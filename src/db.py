"""Portable persistence layer: SQLite locally and PostgreSQL on hosted deploys."""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import Boolean, Column, Date, DateTime, Float, Integer, MetaData, String, Table, Text, create_engine, delete, insert, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

ROOT = Path(__file__).resolve().parents[1]
metadata = MetaData()

ingestion_batches = Table(
    "ingestion_batches", metadata,
    Column("batch_id", String(36), primary_key=True), Column("created_at", DateTime, nullable=False),
    Column("source_label", String(120), nullable=False), Column("accepted_rows", Integer, nullable=False),
    Column("rejected_rows", Integer, nullable=False), Column("file_name", String(255)),
)
grievances = Table(
    "grievances", metadata,
    Column("case_id", String(120), primary_key=True), Column("submitted_at", DateTime, nullable=False),
    Column("department", String(160)), Column("service", String(160)), Column("category", String(160)),
    Column("subcategory", String(160)), Column("complaint_text", Text, nullable=False),
    Column("analytics_text", Text, nullable=False), Column("language", String(40)), Column("district", String(160)),
    Column("status", String(100)), Column("service_stage", String(160)), Column("resolution_code", String(160)),
    Column("resolution_summary", Text), Column("days_open", Integer), Column("reopened", Boolean),
    Column("appealed", Boolean), Column("feedback_rating", Float), Column("service_standard_days", Integer),
    Column("service_volume", Float), Column("source", String(20), nullable=False),
    Column("batch_id", String(36)), Column("imported_at", DateTime, nullable=False),
)
analysis_runs = Table(
    "analysis_runs", metadata,
    Column("run_id", String(36), primary_key=True), Column("created_at", DateTime, nullable=False),
    Column("model_label", String(255), nullable=False), Column("similarity_threshold", Float, nullable=False),
    Column("case_hash", String(64), nullable=False), Column("settings_json", Text, nullable=False),
)
clusters = Table(
    "clusters", metadata,
    Column("cluster_id", String(80), primary_key=True), Column("run_id", String(36), nullable=False),
    Column("label", String(255), nullable=False), Column("summary", Text), Column("cohesion", Float),
    Column("case_count", Integer), Column("start_date", DateTime), Column("end_date", DateTime),
)
cluster_members = Table(
    "cluster_members", metadata,
    Column("cluster_id", String(80), primary_key=True), Column("case_id", String(120), primary_key=True),
    Column("similarity_to_representative", Float),
)
officer_reviews = Table(
    "officer_reviews", metadata,
    Column("review_id", String(36), primary_key=True), Column("cluster_id", String(80), nullable=False),
    Column("decision", String(30), nullable=False), Column("hypothesis", Text, nullable=False),
    Column("reason", Text, nullable=False), Column("reviewed_at", DateTime, nullable=False),
)
interventions = Table(
    "interventions", metadata,
    Column("intervention_id", String(36), primary_key=True), Column("cluster_id", String(80), nullable=False),
    Column("action_description", Text, nullable=False), Column("linked_hypothesis", Text),
    Column("owner_team", String(255)), Column("due_date", Date), Column("review_date", Date),
    Column("started_on", Date), Column("status", String(30), nullable=False), Column("notes", Text),
    Column("outcome_review", Text), Column("created_at", DateTime, nullable=False),
    Column("updated_at", DateTime, nullable=False),
)
intervention_history = Table(
    "intervention_history", metadata,
    Column("history_id", String(36), primary_key=True), Column("intervention_id", String(36), nullable=False),
    Column("changed_at", DateTime, nullable=False), Column("field_name", String(80), nullable=False),
    Column("old_value", Text), Column("new_value", Text),
)
research_submissions = Table(
    "research_submissions", metadata,
    Column("submission_id", String(36), primary_key=True), Column("title", String(120), nullable=False),
    Column("description", Text, nullable=False), Column("state_code", String(16), nullable=False),
    Column("state_name", String(160), nullable=False), Column("district_code", String(16), nullable=False),
    Column("district_name", String(160), nullable=False), Column("department", String(160), nullable=False),
    Column("category", String(160), nullable=False), Column("observed_on", Date, nullable=False),
    Column("evidence_url", String(500)), Column("provenance", String(40), nullable=False),
    Column("status", String(30), nullable=False), Column("moderation_note", Text),
    Column("created_at", DateTime, nullable=False), Column("moderated_at", DateTime),
)

TABLES = [ingestion_batches, grievances, analysis_runs, clusters, cluster_members, officer_reviews,
          interventions, intervention_history, research_submissions]


def resolve_database_url(secrets: Any | None = None) -> str:
    """Read hosted credentials from env/Streamlit secrets; use an ignored SQLite file locally."""
    url = os.environ.get("DATABASE_URL")
    if not url and secrets is not None:
        try:
            url = secrets.get("DATABASE_URL")
        except Exception:
            url = None
    if url:
        if url.startswith("postgres://"):
            return "postgresql+psycopg://" + url[len("postgres://"):]
        if url.startswith("postgresql://"):
            return "postgresql+psycopg://" + url[len("postgresql://"):]
        return url
    return "sqlite:///" + (ROOT / "data" / "grievance_pulse.db").as_posix()


@lru_cache(maxsize=8)
def get_engine(url: str | None = None) -> Engine:
    url = url or resolve_database_url()
    if url.startswith("sqlite:///") and ":memory:" not in url:
        Path(url.removeprefix("sqlite:///" )).parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        if ":memory:" in url:
            kwargs["poolclass"] = StaticPool
    return create_engine(url, **kwargs)


def init_db(engine: Engine | None = None) -> Engine:
    engine = engine or get_engine()
    metadata.create_all(engine)
    return engine


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def load_grievances(engine: Engine | None = None) -> pd.DataFrame:
    engine = init_db(engine)
    with engine.connect() as connection:
        rows = connection.execute(select(grievances).order_by(grievances.c.submitted_at)).mappings().all()
    frame = pd.DataFrame([dict(row) for row in rows])
    if not frame.empty:
        frame["submitted_at"] = pd.to_datetime(frame["submitted_at"], errors="coerce")
        for col in ("imported_at",):
            frame[col] = pd.to_datetime(frame[col], errors="coerce")
    return frame


def insert_grievance_rows(rows: list[dict[str, Any]], source: str, batch_id: str | None = None, engine: Engine | None = None) -> int:
    if not rows:
        return 0
    engine = init_db(engine)
    now = utcnow()
    payload = []
    for row in rows:
        item = {key: row.get(key) for key in grievances.c.keys()}
        item.update(source=source, batch_id=batch_id, imported_at=now)
        payload.append(item)
    with engine.begin() as connection:
        connection.execute(insert(grievances), payload)
    return len(payload)


def add_ingestion_batch(accepted: int, rejected: int, file_name: str, engine: Engine | None = None) -> str:
    engine = init_db(engine)
    batch_id = str(uuid.uuid4())
    with engine.begin() as connection:
        connection.execute(insert(ingestion_batches).values(
            batch_id=batch_id, created_at=utcnow(), source_label="Imported pilot data",
            accepted_rows=accepted, rejected_rows=rejected, file_name=file_name[:255],
        ))
    return batch_id


def reset_synthetic(engine: Engine | None = None) -> int:
    engine = init_db(engine)
    with engine.begin() as connection:
        result = connection.execute(delete(grievances).where(grievances.c.source == "synthetic"))
    return result.rowcount or 0


def has_synthetic(engine: Engine | None = None) -> bool:
    engine = init_db(engine)
    with engine.connect() as connection:
        return connection.execute(select(grievances.c.case_id).where(grievances.c.source == "synthetic").limit(1)).first() is not None


def save_analysis(df: pd.DataFrame, groups: list[dict[str, Any]], model_label: str, threshold: float,
                  settings: dict[str, Any], case_hash: str, engine: Engine | None = None) -> str:
    engine = init_db(engine)
    run_id = str(uuid.uuid4())
    now = utcnow()
    with engine.begin() as connection:
        connection.execute(insert(analysis_runs).values(
            run_id=run_id, created_at=now, model_label=model_label, similarity_threshold=threshold,
            case_hash=case_hash, settings_json=json.dumps(settings, ensure_ascii=False),
        ))
        for index, group in enumerate(groups, 1):
            cluster_id = f"{run_id[:8]}-C{index:03d}"
            members = group["members"]
            member_rows = [{"cluster_id": cluster_id, "case_id": str(df.iloc[i]["case_id"]),
                            "similarity_to_representative": float(group["member_scores"].get(i, 1.0))} for i in members]
            dates = pd.to_datetime(df.iloc[members]["submitted_at"], errors="coerce")
            connection.execute(insert(clusters).values(
                cluster_id=cluster_id, run_id=run_id, label=group["label"], summary=group["summary"],
                cohesion=float(group["cohesion"]), case_count=len(members),
                start_date=dates.min().to_pydatetime() if dates.notna().any() else None,
                end_date=dates.max().to_pydatetime() if dates.notna().any() else None,
            ))
            if member_rows:
                connection.execute(insert(cluster_members), member_rows)
    return run_id


def load_latest_analysis(case_hash: str, engine: Engine | None = None) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    engine = init_db(engine)
    with engine.connect() as connection:
        run = connection.execute(select(analysis_runs).where(analysis_runs.c.case_hash == case_hash)
                                 .order_by(analysis_runs.c.created_at.desc()).limit(1)).mappings().first()
        if not run:
            return None, []
        rows = connection.execute(select(clusters).where(clusters.c.run_id == run["run_id"])
                                  .order_by(clusters.c.cluster_id)).mappings().all()
        output = []
        for row in rows:
            members = connection.execute(select(cluster_members).where(cluster_members.c.cluster_id == row["cluster_id"])).mappings().all()
            output.append({**dict(row), "members": [dict(member) for member in members]})
        return dict(run), output


def list_reviews(engine: Engine | None = None) -> pd.DataFrame:
    engine = init_db(engine)
    with engine.connect() as connection:
        rows = connection.execute(select(officer_reviews).order_by(officer_reviews.c.reviewed_at.desc())).mappings().all()
    return pd.DataFrame([dict(row) for row in rows])


def list_research_submissions(engine: Engine | None = None) -> pd.DataFrame:
    engine = init_db(engine)
    with engine.connect() as connection:
        rows = connection.execute(select(research_submissions).order_by(research_submissions.c.created_at.desc())).mappings().all()
    return pd.DataFrame([dict(row) for row in rows])


def add_research_submission(values: dict[str, Any], engine: Engine | None = None) -> str:
    engine = init_db(engine)
    submission_id = str(uuid.uuid4())
    payload = {key: values.get(key) for key in research_submissions.c.keys()}
    payload.update(submission_id=submission_id, provenance="user-submitted, unverified", status="pending review",
                   moderation_note="", created_at=utcnow(), moderated_at=None)
    with engine.begin() as connection:
        connection.execute(insert(research_submissions).values(payload))
    return submission_id


def moderate_research_submission(submission_id: str, status: str, note: str,
                                 engine: Engine | None = None) -> None:
    allowed = {"pending review", "approved for research", "rejected", "needs clarification"}
    if status not in allowed:
        raise ValueError("Unsupported moderation status.")
    engine = init_db(engine)
    with engine.begin() as connection:
        connection.execute(update(research_submissions).where(
            research_submissions.c.submission_id == submission_id).values(
                status=status, moderation_note=note.strip(), moderated_at=utcnow()))


def add_review(cluster_id: str, decision: str, hypothesis: str, reason: str, engine: Engine | None = None) -> None:
    engine = init_db(engine)
    with engine.begin() as connection:
        connection.execute(insert(officer_reviews).values(
            review_id=str(uuid.uuid4()), cluster_id=cluster_id, decision=decision,
            hypothesis=hypothesis.strip(), reason=reason.strip(), reviewed_at=utcnow(),
        ))


def list_interventions(engine: Engine | None = None) -> pd.DataFrame:
    engine = init_db(engine)
    with engine.connect() as connection:
        rows = connection.execute(select(interventions).order_by(interventions.c.updated_at.desc())).mappings().all()
    return pd.DataFrame([dict(row) for row in rows])


def add_intervention(values: dict[str, Any], engine: Engine | None = None) -> str:
    engine = init_db(engine)
    intervention_id, now = str(uuid.uuid4()), utcnow()
    payload = dict(values, intervention_id=intervention_id, created_at=now, updated_at=now)
    with engine.begin() as connection:
        connection.execute(insert(interventions).values(**payload))
        connection.execute(insert(intervention_history).values(
            history_id=str(uuid.uuid4()), intervention_id=intervention_id, changed_at=now,
            field_name="created", old_value=None, new_value=values.get("status", "proposed"),
        ))
    return intervention_id


def update_intervention(intervention_id: str, updates: dict[str, Any], engine: Engine | None = None) -> None:
    engine = init_db(engine)
    now = utcnow()
    with engine.begin() as connection:
        old = connection.execute(select(interventions).where(interventions.c.intervention_id == intervention_id)).mappings().first()
        if not old:
            return
        for field, value in updates.items():
            if field in old and old[field] != value:
                connection.execute(insert(intervention_history).values(
                    history_id=str(uuid.uuid4()), intervention_id=intervention_id, changed_at=now,
                    field_name=field, old_value=str(old[field]) if old[field] is not None else None,
                    new_value=str(value) if value is not None else None,
                ))
        connection.execute(update(interventions).where(interventions.c.intervention_id == intervention_id)
                           .values(**updates, updated_at=now))


def history_for(intervention_id: str, engine: Engine | None = None) -> pd.DataFrame:
    engine = init_db(engine)
    with engine.connect() as connection:
        rows = connection.execute(select(intervention_history).where(intervention_history.c.intervention_id == intervention_id)
                                  .order_by(intervention_history.c.changed_at.desc())).mappings().all()
    return pd.DataFrame([dict(row) for row in rows])
