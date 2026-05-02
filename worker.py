"""
RQ Worker
=========
Consumes jobs from the 'transcription' Redis queue, calls run_pipeline()
from transcribe.py, and writes results back to PostgreSQL.

Retry policy
------------
On failure the job is re-enqueued with exponential backoff:
  attempt 1 → retry in  30 s
  attempt 2 → retry in   2 min
  attempt 3 → retry in  10 min
After 3 failures the job is marked 'failed' in the DB and a record is
pushed to the 'transcription:dead_letter' queue for manual inspection.

Run
---
    python worker.py
or via docker-compose (see docker-compose.yml).
"""

import json
import logging
import os
from datetime import timedelta
from pathlib import Path

import redis
from rq import Queue, Worker

from database import increment_retry, save_transcript, update_job_status
from transcribe import (
    Segment,
    TranscriptionResult,
    format_srt,
    run_pipeline,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

REDIS_URL           = os.environ.get("REDIS_URL", "redis://redis:6379/0")
TRANSCRIPTION_QUEUE = "transcription"
DEAD_LETTER_QUEUE   = "transcription:dead_letter"
MAX_RETRIES         = 3
RETRY_INTERVALS     = [30, 120, 600]   # seconds for attempts 1, 2, 3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Redis / queue handles (module-level so they are reused across jobs)
# ---------------------------------------------------------------------------

_redis_conn = redis.from_url(REDIS_URL)
_queue      = Queue(TRANSCRIPTION_QUEUE, connection=_redis_conn)
_dlq        = Queue(DEAD_LETTER_QUEUE,   connection=_redis_conn)


# ---------------------------------------------------------------------------
# Job function
# ---------------------------------------------------------------------------

def process_transcription(
    job_id: str,
    file_path: str,
    language: str | None,
    model_size: str,
    output_format: str,
) -> None:
    """
    Transcribe the audio file at file_path and persist the result.

    All exceptions are handled internally so RQ always sees a 'success';
    retry logic and DB status updates are managed here rather than via
    RQ's built-in retry mechanism, giving us finer-grained DB visibility.
    """
    log.info("[%s] Starting — file=%s model=%s format=%s", job_id, file_path, model_size, output_format)
    update_job_status(job_id, "processing")

    try:
        # Always request JSON internally to obtain structured segments and
        # detected language, then re-format to the caller's preferred format.
        raw_json = run_pipeline(
            file_path=file_path,
            language=language,
            model_size=model_size,
            output_format="json",
        )

        data             = json.loads(raw_json)
        segments         = data.get("segments", [])
        detected_lang    = data.get("language") or language or "unknown"
        full_text        = data.get("full_text", "")

        transcript_text = _format_output(
            output_format, raw_json, full_text, segments, detected_lang, file_path
        )

        save_transcript(
            job_id=job_id,
            transcript_text=transcript_text,
            segments=segments,
            language=detected_lang,
        )

        # Remove the uploaded source file once it is safely stored in the DB.
        Path(file_path).unlink(missing_ok=True)
        log.info("[%s] Completed — %d segment(s)", job_id, len(segments))

    except Exception as exc:  # noqa: BLE001
        _handle_failure(job_id, file_path, language, model_size, output_format, exc)


def _format_output(
    output_format: str,
    raw_json: str,
    full_text: str,
    segments: list[dict],
    language: str,
    file_path: str,
) -> str:
    """Convert the always-JSON pipeline output to the caller's requested format."""
    if output_format == "json":
        return raw_json

    seg_objects = [Segment(s["start"], s["end"], s["text"]) for s in segments]
    result = TranscriptionResult(
        file_path=file_path,
        language=language,
        segments=seg_objects,
        full_text=full_text,
    )

    if output_format == "srt":
        return format_srt(result)

    # txt
    return full_text


def _handle_failure(
    job_id: str,
    file_path: str,
    language: str | None,
    model_size: str,
    output_format: str,
    exc: Exception,
) -> None:
    error_msg    = f"{type(exc).__name__}: {exc}"
    retry_count  = increment_retry(job_id, error_msg)

    log.error("[%s] Failed (attempt %d/%d): %s", job_id, retry_count, MAX_RETRIES, error_msg)

    if retry_count < MAX_RETRIES:
        delay = RETRY_INTERVALS[retry_count - 1]
        log.info("[%s] Re-enqueueing in %ds", job_id, delay)
        update_job_status(job_id, "pending")
        _queue.enqueue_in(
            timedelta(seconds=delay),
            process_transcription,
            job_id, file_path, language, model_size, output_format,
            job_id=f"{job_id}:retry{retry_count}",
            job_timeout=3_600,
        )
    else:
        log.error("[%s] Max retries reached — moving to dead-letter queue", job_id)
        update_job_status(job_id, "failed", error_msg)
        _dlq.enqueue(
            dead_letter_handler,
            args=(job_id, error_msg),
            job_id=f"dlq:{job_id}",
        )


# ---------------------------------------------------------------------------
# Dead-letter handler (no active consumer — records are kept for inspection)
# ---------------------------------------------------------------------------

def dead_letter_handler(job_id: str, error_message: str) -> None:
    """Placeholder; extend to trigger alerts, archive files, open incidents, etc."""
    log.error("[DLQ] Permanently failed job — job_id=%s error=%s", job_id, error_message)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    log.info("Worker starting — listening on queue '%s'", TRANSCRIPTION_QUEUE)
    worker = Worker([_queue], connection=_redis_conn)
    worker.work()
