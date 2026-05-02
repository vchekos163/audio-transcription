"""
REST API
========
FastAPI service that accepts audio uploads, creates transcription jobs,
and returns results.  Designed to be stateless — all state lives in
PostgreSQL (via database.py) and Redis (via RQ).

Endpoints
---------
POST /transcriptions   Upload audio, enqueue job, return job_id immediately.
GET  /transcriptions/{job_id}   Poll job status and retrieve transcript.

Auth
----
Every request must carry the API key in the X-API-Key header.

Rate limiting
-------------
10 requests / minute per API key (backed by an in-process counter; swap
SlowAPI storage to Redis for multi-instance deployments).
"""

import os
import uuid
from pathlib import Path

import redis as redis_lib
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from rq import Queue
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from database import create_job, get_job, init_db

# ---------------------------------------------------------------------------
# Configuration (from environment)
# ---------------------------------------------------------------------------

API_KEY       = os.environ["API_KEY"]
REDIS_URL     = os.environ.get("REDIS_URL", "redis://redis:6379/0")
UPLOAD_DIR    = Path(os.environ.get("UPLOAD_DIR", "/data/uploads"))
MAX_FILE_SIZE = 500 * 1024 * 1024   # 500 MB

SUPPORTED_FORMATS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".mp4", ".webm"}
VALID_MODEL_SIZES  = {"tiny", "base", "small", "medium", "large"}
VALID_FORMATS      = {"json", "srt", "txt"}

# ---------------------------------------------------------------------------
# FastAPI + rate limiter setup
# ---------------------------------------------------------------------------


def _key_from_api_key(request: Request) -> str:
    """Rate-limit bucket is the caller's API key (falls back to IP)."""
    return request.headers.get("x-api-key", request.client.host)


limiter = Limiter(key_func=_key_from_api_key)

app = FastAPI(title="Audio Transcription API", version="1.0.0")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# ---------------------------------------------------------------------------
# Redis / RQ
# ---------------------------------------------------------------------------

_redis_conn: redis_lib.Redis | None = None
_queue: Queue | None = None


def _get_queue() -> Queue:
    global _redis_conn, _queue
    if _queue is None:
        _redis_conn = redis_lib.from_url(REDIS_URL)
        _queue = Queue("transcription", connection=_redis_conn)
    return _queue


# ---------------------------------------------------------------------------
# Middleware: reject oversized requests before reading the body
# ---------------------------------------------------------------------------

@app.middleware("http")
async def enforce_max_body_size(request: Request, call_next):
    cl = request.headers.get("content-length")
    if cl and int(cl) > MAX_FILE_SIZE:
        return JSONResponse(status_code=413, content={"detail": "Request body too large (max 500 MB)"})
    return await call_next(request)


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------

@app.on_event("startup")
def startup() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    init_db()
    _get_queue()   # eagerly validate Redis connection


# ---------------------------------------------------------------------------
# Auth dependency
# ---------------------------------------------------------------------------

def verify_api_key(x_api_key: str = Header(...)) -> str:
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return x_api_key


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/transcriptions", status_code=202)
@limiter.limit("10/minute")
async def create_transcription(
    request: Request,
    file: UploadFile = File(...),
    language: str | None = None,
    model_size: str = "base",
    output_format: str = "json",
    _: str = Depends(verify_api_key),
):
    """
    Accept an audio file upload and enqueue a transcription job.

    Returns a job_id and status URL immediately; the caller polls
    GET /transcriptions/{job_id} to retrieve the result.
    """
    # --- Input validation ---
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        raise HTTPException(400, f"Unsupported audio format '{suffix}'. "
                                 f"Accepted: {', '.join(sorted(SUPPORTED_FORMATS))}")
    if model_size not in VALID_MODEL_SIZES:
        raise HTTPException(400, f"Invalid model_size '{model_size}'. "
                                 f"Accepted: {', '.join(sorted(VALID_MODEL_SIZES))}")
    if output_format not in VALID_FORMATS:
        raise HTTPException(400, f"Invalid output_format '{output_format}'. "
                                 f"Accepted: {', '.join(sorted(VALID_FORMATS))}")

    # --- Stream file to disk (avoids loading 500 MB into memory) ---
    file_id   = str(uuid.uuid4())
    file_path = UPLOAD_DIR / f"{file_id}{suffix}"
    total     = 0
    try:
        with open(file_path, "wb") as fh:
            while chunk := await file.read(65_536):   # 64 KB reads
                total += len(chunk)
                if total > MAX_FILE_SIZE:
                    raise HTTPException(413, "File too large (max 500 MB)")
                fh.write(chunk)
    except HTTPException:
        file_path.unlink(missing_ok=True)
        raise

    # --- Persist job record ---
    job_id = create_job(
        file_reference=str(file_path),
        language=language,
        model_size=model_size,
        output_format=output_format,
    )

    # --- Enqueue; RQ job ID matches DB job_id for easy cross-referencing ---
    _get_queue().enqueue(
        "worker.process_transcription",
        args=(job_id, str(file_path), language, model_size, output_format),
        job_id=job_id,
        job_timeout=3_600,     # 1 h — large files through a big model can be slow
        result_ttl=86_400,     # keep RQ result 24 h
        failure_ttl=604_800,   # keep RQ failure record 7 days
    )

    return {
        "job_id":     job_id,
        "status":     "pending",
        "status_url": f"/transcriptions/{job_id}",
    }


@app.get("/transcriptions/{job_id}")
def get_transcription(
    job_id: str,
    _: str = Depends(verify_api_key),
):
    """Return the current status of a job, plus the transcript when complete."""
    job = get_job(job_id)
    if job is None:
        raise HTTPException(404, "Job not found")

    response: dict = {
        "job_id":      job["job_id"],
        "status":      job["status"],
        "language":    job["language"],
        "model_size":  job["model_size"],
        "created_at":  job["created_at"],
        "completed_at": job["completed_at"],
        "retry_count": job["retry_count"],
    }

    if job["status"] == "completed":
        response["transcript"] = {
            "format":    job["output_format"],
            "full_text": job["transcript_text"],
            "segments":  job["segments_json"],
        }
    elif job["status"] == "failed":
        response["error"] = job["error_message"]

    return response
