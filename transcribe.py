"""
Transcription Pipeline
======================
Accepts an audio file, normalizes format, splits long files into chunks,
transcribes using OpenAI Whisper, and returns timestamped segments.

Usage:
    python transcribe.py --file_path audio/meeting.mp3
    python transcribe.py --file_path audio/lecture.wav --language en --model_size base --output_format srt
"""

import argparse
import json
import os
import sys
import tempfile
import subprocess
from dataclasses import dataclass
from typing import Optional
from pathlib import Path

import whisper

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SUPPORTED_FORMATS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".mp4", ".webm"}
CHUNK_DURATION_SEC = 30       # Whisper context window
CHUNK_OVERLAP_SEC = 2         # ~7% overlap to prevent word cutoff at boundaries
MAX_FILE_SIZE_MB = 500
SAMPLE_RATE = 16000           # Whisper expects 16kHz mono WAV


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class TranscriptionResult:
    file_path: str
    language: str
    segments: list[Segment]
    full_text: str


# ---------------------------------------------------------------------------
# Step 1: Validation
# ---------------------------------------------------------------------------

def validate_file(file_path: str) -> None:
    """Validate file exists, has supported format, and is within size limit."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported format: {path.suffix}. "
            f"Supported: {', '.join(SUPPORTED_FORMATS)}"
        )

    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise ValueError(f"File too large: {size_mb:.1f}MB. Max: {MAX_FILE_SIZE_MB}MB")

    print(f"[✓] File validated: {path.name} ({size_mb:.1f}MB)")


# ---------------------------------------------------------------------------
# Step 2: Format normalization
# ---------------------------------------------------------------------------

def normalize_audio(file_path: str) -> str:
    """
    Convert any supported audio format to WAV 16kHz mono using ffmpeg.
    Returns path to the normalized temp file.

    This single conversion step acts as a format-agnostic entry point —
    the transcription logic never needs to know the original format.
    """
    suffix = Path(file_path).suffix.lower()

    # WAV files may still need resampling to 16kHz mono
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()

    cmd = [
        "ffmpeg", "-y",
        "-i", file_path,
        "-ar", str(SAMPLE_RATE),  # 16kHz sample rate
        "-ac", "1",               # mono
        "-f", "wav",
        tmp.name
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg conversion failed:\n{result.stderr}")

    print(f"[✓] Audio normalized to WAV 16kHz mono")
    return tmp.name


# ---------------------------------------------------------------------------
# Step 3: Chunking for long files
# ---------------------------------------------------------------------------

def get_audio_duration(file_path: str) -> float:
    """Get audio duration in seconds using ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        file_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return float(result.stdout.strip())


def split_audio(file_path: str, duration: float) -> list[tuple[str, float]]:
    """
    Split audio into 30-second chunks with 2-second overlap.

    Overlap prevents words from being cut off at chunk boundaries.
    Returns list of (chunk_file_path, start_offset_seconds).
    """
    chunks = []
    start = 0.0

    while start < duration:
        end = min(start + CHUNK_DURATION_SEC, duration)

        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()

        cmd = [
            "ffmpeg", "-y",
            "-i", file_path,
            "-ss", str(start),
            "-t", str(end - start),
            "-ar", str(SAMPLE_RATE),
            "-ac", "1",
            tmp.name
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        chunks.append((tmp.name, start))

        # Advance by chunk size minus overlap
        start += CHUNK_DURATION_SEC - CHUNK_OVERLAP_SEC
        if start >= duration:
            break

    print(f"[✓] Split into {len(chunks)} chunk(s) ({CHUNK_DURATION_SEC}s + {CHUNK_OVERLAP_SEC}s overlap)")
    return chunks


# ---------------------------------------------------------------------------
# Step 4: Transcription
# ---------------------------------------------------------------------------

def transcribe_chunk(
    model: whisper.Whisper,
    chunk_path: str,
    start_offset: float,
    language: Optional[str]
) -> tuple[list[Segment], str]:
    """Transcribe a single audio chunk and adjust timestamps by offset.
    Returns (segments, detected_language)."""
    options = {}
    if language:
        options["language"] = language

    result = model.transcribe(chunk_path, **options)

    segments = []
    for seg in result["segments"]:
        # Adjust timestamps relative to original file
        adjusted_start = seg["start"] + start_offset
        adjusted_end = seg["end"] + start_offset

        segments.append(Segment(
            start=round(adjusted_start, 2),
            end=round(adjusted_end, 2),
            text=seg["text"].strip()
        ))

    return segments, result.get("language", "unknown")


def deduplicate_segments(segments: list[Segment]) -> list[Segment]:
    """
    Remove duplicate segments caused by chunk overlap.
    Keep the first occurrence of each text segment.
    """
    seen_texts = set()
    unique = []
    for seg in segments:
        if seg.text not in seen_texts:
            seen_texts.add(seg.text)
            unique.append(seg)
    return unique


# ---------------------------------------------------------------------------
# Step 5: Output formatting
# ---------------------------------------------------------------------------

def format_json(result: TranscriptionResult) -> str:
    return json.dumps({
        "file": result.file_path,
        "language": result.language,
        "full_text": result.full_text,
        "segments": [
            {"start": s.start, "end": s.end, "text": s.text}
            for s in result.segments
        ]
    }, indent=2, ensure_ascii=False)


def format_srt(result: TranscriptionResult) -> str:
    """Standard SRT subtitle format."""
    def to_srt_time(seconds: float) -> str:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        ms = int((seconds % 1) * 1000)
        return f"{h:02}:{m:02}:{s:02},{ms:03}"

    lines = []
    for i, seg in enumerate(result.segments, 1):
        lines.append(str(i))
        lines.append(f"{to_srt_time(seg.start)} --> {to_srt_time(seg.end)}")
        lines.append(seg.text)
        lines.append("")
    return "\n".join(lines)


def format_txt(result: TranscriptionResult) -> str:
    return result.full_text


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    file_path: str,
    language: Optional[str] = None,
    model_size: str = "base",
    output_format: str = "json",
    max_segment_length: Optional[int] = None,
) -> str:
    """
    Full transcription pipeline:
    1. Validate input file
    2. Normalize audio format via ffmpeg
    3. Split long files into chunks with overlap
    4. Transcribe each chunk with Whisper
    5. Merge and deduplicate segments
    6. Return formatted output
    """

    # Step 1: Validate
    validate_file(file_path)

    # Step 2: Normalize
    normalized_path = normalize_audio(file_path)

    duration = 0.0
    chunks: list[tuple[str, float]] = []
    try:
        # Step 3: Check duration and split if needed
        duration = get_audio_duration(normalized_path)
        print(f"[✓] Audio duration: {duration:.1f}s")

        if duration <= CHUNK_DURATION_SEC:
            chunks = [(normalized_path, 0.0)]
        else:
            chunks = split_audio(normalized_path, duration)

        # Step 4: Load model and transcribe
        print(f"[→] Loading Whisper model: {model_size}")
        model = whisper.load_model(model_size)

        all_segments = []
        detected_language = language or "unknown"

        for i, (chunk_path, offset) in enumerate(chunks):
            print(f"[→] Transcribing chunk {i + 1}/{len(chunks)} (offset: {offset:.1f}s)")
            segments, chunk_language = transcribe_chunk(model, chunk_path, offset, language)
            all_segments.extend(segments)

            if i == 0 and not language:
                detected_language = chunk_language

        # Step 5: Deduplicate overlapping segments
        if len(chunks) > 1:
            all_segments = deduplicate_segments(all_segments)

        full_text = " ".join(s.text for s in all_segments)

        transcription = TranscriptionResult(
            file_path=file_path,
            language=detected_language,
            segments=all_segments,
            full_text=full_text
        )

        # Step 6: Format output
        formatters = {
            "json": format_json,
            "srt": format_srt,
            "txt": format_txt,
        }

        if output_format not in formatters:
            raise ValueError(f"Unknown output format: {output_format}. Choose: json, srt, txt")

        output = formatters[output_format](transcription)
        print(f"[✓] Transcription complete — {len(all_segments)} segment(s)")
        return output

    finally:
        # Clean up temp files
        if normalized_path != file_path and os.path.exists(normalized_path):
            os.unlink(normalized_path)
        if duration > CHUNK_DURATION_SEC:
            for chunk_path, _ in chunks:
                if os.path.exists(chunk_path):
                    os.unlink(chunk_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Transcription Pipeline using Whisper")
    parser.add_argument("--file_path", required=True, help="Path to audio file")
    parser.add_argument("--language", default=None, help="Language code e.g. en, ru (auto-detect if not set)")
    parser.add_argument("--model_size", default="base", choices=["tiny", "base", "small", "medium", "large"], help="Whisper model size")
    parser.add_argument("--output_format", default="json", choices=["json", "srt", "txt"], help="Output format")
    parser.add_argument("--output_file", default=None, help="Save output to file (optional)")

    args = parser.parse_args()

    output = run_pipeline(
        file_path=args.file_path,
        language=args.language,
        model_size=args.model_size,
        output_format=args.output_format,
    )

    if args.output_file:
        with open(args.output_file, "w", encoding="utf-8") as f:
            f.write(output)
        print(f"[✓] Saved to {args.output_file}")
    else:
        print("\n--- OUTPUT ---")
        print(output)


if __name__ == "__main__":
    main()
