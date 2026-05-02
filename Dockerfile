FROM python:3.12-slim

# ffmpeg is required by transcribe.py for audio normalisation and chunking
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Whisper downloads model weights to this directory on first use.
# Mount a named volume here (see docker-compose.yml) so weights survive restarts.
ENV WHISPER_CACHE_DIR=/data/whisper_cache
RUN mkdir -p /data/uploads /data/whisper_cache
