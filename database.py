"""
Database layer
==============
SQLAlchemy ORM model and CRUD helpers for transcription jobs.
Uses psycopg2 as the underlying driver (DATABASE_URL must be a postgres:// URI).
"""

import os
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Integer, String, Text, create_engine
from sqlalchemy.dialects.postgresql import JSON, UUID as PgUUID
from sqlalchemy.orm import declarative_base, sessionmaker

Base = declarative_base()


# ---------------------------------------------------------------------------
# ORM model
# ---------------------------------------------------------------------------

class Job(Base):
    __tablename__ = "jobs"

    job_id        = Column(PgUUID(as_uuid=False), primary_key=True)
    file_reference = Column(Text, nullable=False)
    status        = Column(String(20), nullable=False, default="pending")
    transcript_text = Column(Text)
    segments_json = Column(JSON)
    language      = Column(String(10))
    model_size    = Column(String(20), nullable=False)
    output_format = Column(String(10), nullable=False)
    created_at    = Column(DateTime(timezone=True), nullable=False)
    completed_at  = Column(DateTime(timezone=True))
    retry_count   = Column(Integer, nullable=False, default=0)
    error_message = Column(Text)


# ---------------------------------------------------------------------------
# Engine / session factory (lazy-initialised so tests can swap DATABASE_URL)
# ---------------------------------------------------------------------------

_engine = None
_SessionLocal = None


def _get_engine():
    global _engine, _SessionLocal
    if _engine is None:
        _engine = create_engine(
            os.environ["DATABASE_URL"],
            pool_size=5,
            max_overflow=10,
            pool_pre_ping=True,  # reconnect after idle timeout
        )
        _SessionLocal = sessionmaker(bind=_engine, autocommit=False, autoflush=False)
    return _engine


@contextmanager
def _session():
    _get_engine()
    session = _SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def init_db() -> None:
    """Create tables if they don't exist. Safe to call on every startup."""
    Base.metadata.create_all(_get_engine(), checkfirst=True)


def create_job(
    file_reference: str,
    language: str | None,
    model_size: str,
    output_format: str,
) -> str:
    job_id = str(uuid.uuid4())
    with _session() as s:
        s.add(Job(
            job_id=job_id,
            file_reference=file_reference,
            status="pending",
            language=language,
            model_size=model_size,
            output_format=output_format,
            created_at=datetime.now(timezone.utc),
            retry_count=0,
        ))
    return job_id


def get_job(job_id: str) -> dict | None:
    with _session() as s:
        job = s.get(Job, job_id)
        if job is None:
            return None
        return {
            "job_id":          str(job.job_id),
            "file_reference":  job.file_reference,
            "status":          job.status,
            "transcript_text": job.transcript_text,
            "segments_json":   job.segments_json,
            "language":        job.language,
            "model_size":      job.model_size,
            "output_format":   job.output_format,
            "created_at":      job.created_at,
            "completed_at":    job.completed_at,
            "retry_count":     job.retry_count,
            "error_message":   job.error_message,
        }


def update_job_status(
    job_id: str,
    status: str,
    error_message: str | None = None,
) -> None:
    with _session() as s:
        job = s.get(Job, job_id)
        if job is None:
            return
        job.status = status
        if status in ("completed", "failed"):
            job.completed_at = datetime.now(timezone.utc)
        if error_message is not None:
            job.error_message = error_message


def save_transcript(
    job_id: str,
    transcript_text: str,
    segments: list,
    language: str,
) -> None:
    with _session() as s:
        job = s.get(Job, job_id)
        if job is None:
            return
        job.transcript_text = transcript_text
        job.segments_json   = segments
        job.language        = language
        job.status          = "completed"
        job.completed_at    = datetime.now(timezone.utc)


def increment_retry(job_id: str, error_message: str) -> int:
    """Increment retry_count, record the error, return new count."""
    with _session() as s:
        job = s.get(Job, job_id)
        if job is None:
            return 0
        job.retry_count  += 1
        job.error_message = error_message
        return job.retry_count
