FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models WHISPER_MODEL=base PORT=3000

WORKDIR /app
COPY backend/requirements.txt backend/requirements.txt
RUN pip install -r backend/requirements.txt

# Pre-download the open Whisper weights at build time so the app works offline,
# with no API keys, and is ready as soon as the container starts.
ARG WHISPER_MODEL=base
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('${WHISPER_MODEL}', device='cpu', compute_type='int8')"

COPY backend backend
COPY frontend frontend

WORKDIR /app/backend
EXPOSE 3000
CMD ["python", "app.py"]
