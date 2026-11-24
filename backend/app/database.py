"""Relational store (SQLite by default, PostgreSQL via DATABASE_URL).

Tables follow report Section 13: datasets, samples, models, experiments,
transformations, intervention_attempts, validation_records, predictions,
diagnoses, annotations, metrics, artifacts. Flexible payloads (model responses,
feature vectors, evidence) use JSON (JSONB on PostgreSQL)."""
from __future__ import annotations

import os
from datetime import datetime, timezone

from sqlalchemy import (JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text,
                        create_engine)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from research.utils import DATA

URL = os.environ.get("DATABASE_URL", f"sqlite:///{(DATA / 'forensics.db').as_posix()}")
engine = create_engine(URL, connect_args={"check_same_thread": False} if URL.startswith("sqlite") else {})
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
J = JSON().with_variant(JSONB(), "postgresql")


def now():
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Dataset(Base):
    __tablename__ = "datasets"
    name: Mapped[str] = mapped_column(String(64), primary_key=True)
    task: Mapped[str] = mapped_column(String(16))
    version: Mapped[str | None] = mapped_column(String(128))
    n_samples: Mapped[int] = mapped_column(Integer, default=0)
    manifest: Mapped[dict] = mapped_column(J, default=dict)


class SampleRow(Base):
    __tablename__ = "samples"
    sample_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    dataset: Mapped[str] = mapped_column(ForeignKey("datasets.name"), index=True)
    premise: Mapped[str | None] = mapped_column(Text)
    hypothesis: Mapped[str | None] = mapped_column(Text)
    text: Mapped[str | None] = mapped_column(Text)
    gold_label: Mapped[str] = mapped_column(String(32))
    split: Mapped[str] = mapped_column(String(32))
    meta: Mapped[dict] = mapped_column(J, default=dict)


class ModelRow(Base):
    __tablename__ = "models"
    name: Mapped[str] = mapped_column(String(64), primary_key=True)
    hub_id: Mapped[str | None] = mapped_column(String(256))
    revision: Mapped[str | None] = mapped_column(String(64))
    description: Mapped[dict] = mapped_column(J, default=dict)


class Experiment(Base):
    __tablename__ = "experiments"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(16), default="queued")  # queued|running|completed|failed|cancelled
    config: Mapped[dict] = mapped_column(J)            # experiment_configs, stored inline
    progress: Mapped[dict] = mapped_column(J, default=dict)
    manifest: Mapped[dict] = mapped_column(J, default=dict)
    error: Mapped[str | None] = mapped_column(Text)
    created: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    finished: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Transformation(Base):
    __tablename__ = "transformations"
    candidate_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiments.id"), primary_key=True)
    parent_sample_id: Mapped[str] = mapped_column(String(128), index=True)
    intervention: Mapped[str] = mapped_column(String(32), index=True)
    variant: Mapped[str] = mapped_column(String(32))
    test_type: Mapped[str] = mapped_column(String(32))
    premise: Mapped[str | None] = mapped_column(Text)
    hypothesis: Mapped[str | None] = mapped_column(Text)
    expected_label: Mapped[str | None] = mapped_column(String(32))
    label_rule: Mapped[str] = mapped_column(Text)
    edit: Mapped[dict] = mapped_column(J, default=dict)


class ValidationRecord(Base):
    __tablename__ = "validation_records"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiments.id"), index=True)
    candidate_id: Mapped[str] = mapped_column(String(32), index=True)
    state: Mapped[str] = mapped_column(String(16))
    method: Mapped[str] = mapped_column(String(64))
    confidence: Mapped[float | None] = mapped_column(Float)
    checks: Mapped[dict] = mapped_column(J, default=dict)
    reasons: Mapped[list] = mapped_column(J, default=list)


class InterventionAttempt(Base):
    __tablename__ = "intervention_attempts"
    attempt_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiments.id"), index=True)
    model: Mapped[str] = mapped_column(String(64), index=True)
    policy: Mapped[str] = mapped_column(String(16))
    step: Mapped[int] = mapped_column(Integer)
    sample_id: Mapped[str] = mapped_column(String(128), index=True)
    intervention: Mapped[str] = mapped_column(String(32))
    candidate_id: Mapped[str | None] = mapped_column(String(32))
    selection_prob: Mapped[float] = mapped_column(Float)
    context: Mapped[list] = mapped_column(J, default=list)
    validation_state: Mapped[str | None] = mapped_column(String(16))
    target_queried: Mapped[bool] = mapped_column(Boolean, default=False)
    failure: Mapped[bool | None] = mapped_column(Boolean)
    unique_failure: Mapped[bool | None] = mapped_column(Boolean)
    reward: Mapped[float] = mapped_column(Float, default=0.0)
    target_queries: Mapped[int] = mapped_column(Integer)
    record: Mapped[dict] = mapped_column(J)           # full attempt record


class PredictionRow(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiments.id"), index=True)
    model: Mapped[str] = mapped_column(String(64))
    sample_id: Mapped[str] = mapped_column(String(128))
    candidate_id: Mapped[str | None] = mapped_column(String(32))   # None = original input
    label: Mapped[str] = mapped_column(String(32))
    probs: Mapped[dict] = mapped_column(J)
    latency_ms: Mapped[float | None] = mapped_column(Float)


class Diagnosis(Base):
    __tablename__ = "diagnoses"
    attempt_id: Mapped[str] = mapped_column(ForeignKey("intervention_attempts.attempt_id"), primary_key=True)
    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiments.id"), index=True)
    model: Mapped[str] = mapped_column(String(64))
    categories: Mapped[list] = mapped_column(J)
    evidence: Mapped[list] = mapped_column(J)
    verification: Mapped[str] = mapped_column(String(32))
    features: Mapped[dict] = mapped_column(J)


class Annotation(Base):
    __tablename__ = "annotations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    candidate_id: Mapped[str] = mapped_column(String(32), index=True)
    experiment_id: Mapped[str | None] = mapped_column(String(64))
    annotator: Mapped[str] = mapped_column(String(64))
    valid: Mapped[bool] = mapped_column(Boolean)
    label: Mapped[str | None] = mapped_column(String(32))
    category: Mapped[str | None] = mapped_column(String(64))
    notes: Mapped[str | None] = mapped_column(Text)
    created: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Metric(Base):
    __tablename__ = "metrics"
    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiments.id"), primary_key=True)
    payload: Mapped[dict] = mapped_column(J)


class Artifact(Base):
    __tablename__ = "artifacts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiments.id"), index=True)
    kind: Mapped[str] = mapped_column(String(32))
    path: Mapped[str] = mapped_column(Text)
    sha256: Mapped[str] = mapped_column(String(64))


def init_db():
    DATA.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(engine)
