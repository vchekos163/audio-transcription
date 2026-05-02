# Transcription Pipeline

A production-ready audio transcription service using [OpenAI Whisper](https://github.com/openai/whisper).

Accepts an audio file, normalizes the format, handles long files via chunking, and returns a timestamped transcript in JSON, SRT, or plain text format.

Run as a **REST API + async worker** via Docker Compose, or as a **standalone CLI** for local use.

---

## Architecture

```
Client
  │
  │  POST /transcriptions  (multipart audio upload)
  ▼
┌─────────────────────────────────┐
│            API  (FastAPI)       │  ← validates, stores file, creates DB job
└────────────────┬────────────────┘
                 │  enqueue job_id
                 ▼
┌─────────────────────────────────┐
│         Redis Queue  (RQ)       │
└────────────────┬────────────────┘
                 │  dequeue
                 ▼
┌─────────────────────────────────┐
│       Worker  (worker.py)       │  ← runs transcribe.run_pipeline()
│                                 │    retries up to 3× with backoff
└──────┬────────────────┬─────────┘
       │                │
       ▼                ▼
┌────────────┐   ┌─────────────────┐
│  Whisper   │   │   PostgreSQL    │  ← stores transcript + segments JSON
│  (local)   │   │  (database.py)  │
└────────────┘   └─────────────────┘

Client polls:  GET /transcriptions/{job_id}
```

---

## Quick start (Docker Compose)

### 1. Configure environment

```bash
cp .env.example .env
# Edit .env — set API_KEY and POSTGRES_PASSWORD at minimum
```

### 2. Start all services

```bash
docker-compose up --build
```

This starts:
- **api** — FastAPI on http://localhost:8000
- **worker** — RQ worker consuming the transcription queue
- **postgresql** — job metadata and transcripts
- **redis** — queue broker

Whisper model weights are downloaded to a named volume on first use and reused across restarts.

### 3. Scale workers

```bash
docker-compose up --scale worker=3
```

---

## API usage

### Authentication

All requests require an `X-API-Key` header matching the `API_KEY` in your `.env`.

### POST /transcriptions

Upload an audio file and get a job ID back immediately.

```bash
curl -X POST http://localhost:8000/transcriptions \
  -H "X-API-Key: your-api-key" \
  -F "file=@meeting.mp3" \
  -F "language=en" \
  -F "model_size=base" \
  -F "output_format=json"
```

Response (HTTP 202):
```json
{
  "job_id": "3f4a1b2c-...",
  "status": "pending",
  "status_url": "/transcriptions/3f4a1b2c-..."
}
```

Parameters:

| Parameter | Default | Description |
|---|---|---|
| `file` | required | Audio file (WAV, MP3, M4A, OGG, FLAC, MP4, WEBM) |
| `language` | auto-detect | ISO 639-1 code e.g. `en`, `ru` |
| `model_size` | `base` | `tiny` / `base` / `small` / `medium` / `large` |
| `output_format` | `json` | `json` / `srt` / `txt` |

### GET /transcriptions/{job_id}

Poll for status and retrieve the transcript when ready.

```bash
curl http://localhost:8000/transcriptions/3f4a1b2c-... \
  -H "X-API-Key: your-api-key"
```

**Pending / processing:**
```json
{ "job_id": "3f4a1b2c-...", "status": "pending", "language": null, ... }
```

**Completed:**
```json
{
  "job_id": "3f4a1b2c-...",
  "status": "completed",
  "language": "en",
  "created_at": "2024-01-15T10:00:00Z",
  "completed_at": "2024-01-15T10:00:42Z",
  "transcript": {
    "format": "json",
    "full_text": "Hello, welcome to the meeting...",
    "segments": [
      { "start": 0.0, "end": 3.2, "text": "Hello, welcome to the meeting." }
    ]
  }
}
```

**Failed:**
```json
{ "job_id": "3f4a1b2c-...", "status": "failed", "error": "ffmpeg conversion failed: ..." }
```

---

## Standalone CLI usage

No Docker required. Needs Python 3.9+ and `ffmpeg` on `$PATH`.

```bash
pip install -r requirements.txt

# Basic usage
python transcribe.py --file_path audio/meeting.mp3

# With options
python transcribe.py \
  --file_path audio/lecture.wav \
  --language en \
  --model_size base \
  --output_format srt \
  --output_file transcript.srt
```

### Parameters

| Parameter | Default | Description |
|---|---|---|
| `--file_path` | required | Path to audio file |
| `--language` | auto-detect | ISO 639-1 language code e.g. `en`, `ru` |
| `--model_size` | `base` | Whisper model: `tiny`, `base`, `small`, `medium`, `large` |
| `--output_format` | `json` | Output format: `json`, `srt`, `txt` |
| `--output_file` | stdout | Save output to file |

### Model size tradeoff

| Model | Speed | Accuracy | VRAM |
|---|---|---|---|
| tiny | fastest | lowest | ~1 GB |
| base | fast | good | ~1 GB |
| small | medium | better | ~2 GB |
| medium | slow | high | ~5 GB |
| large | slowest | highest | ~10 GB |

---

## Output examples

### JSON
```json
{
  "file": "audio/meeting.mp3",
  "language": "en",
  "full_text": "Hello, welcome to the meeting. Today we will discuss the agenda.",
  "segments": [
    { "start": 0.0, "end": 3.2, "text": "Hello, welcome to the meeting." },
    { "start": 3.2, "end": 7.45, "text": "Today we will discuss the agenda." }
  ]
}
```

### SRT
```
1
00:00:00,000 --> 00:00:03,200
Hello, welcome to the meeting.

2
00:00:03,200 --> 00:00:07,450
Today we will discuss the agenda.
```

---

## Architecture decisions

### Why Whisper?
Open-source, runs locally with no external API calls, handles multilingual audio and background noise well. Ideal for air-gapped environments where data cannot leave the network.

### Why RQ over Celery?
RQ is simpler to configure (pure Python, Redis-only) and has a lower operational footprint for a single-queue pipeline. Swap for Celery if you need multiple brokers, complex routing, or canvas workflows.

### Why ffmpeg for format handling?
All input formats are normalised to WAV 16kHz mono before processing. This single conversion step is the format-agnostic entry point — the transcription logic never needs to know the original format.

### Why 30-second chunks with overlap?
Whisper's internal context window is 30 seconds. A 2-second overlap (~7%) between chunks prevents words from being cut off at boundaries. The overlap is deduplicated before the final output is assembled.

### Why validate at the API layer?
Format, size, and MIME validation happen before the job enters the queue. This rejects obviously broken requests immediately rather than consuming a worker slot.

---

## Project structure

```
audio-transcription/
├── transcribe.py        # Core Whisper pipeline (CLI-runnable)
├── api.py               # FastAPI REST API
├── worker.py            # RQ worker
├── database.py          # SQLAlchemy models + CRUD helpers
├── Dockerfile           # Shared image for api and worker
├── docker-compose.yml   # Full stack: api, worker, postgresql, redis
├── .env.example         # Environment variable template
└── requirements.txt     # Python dependencies
```
