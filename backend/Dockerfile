# syntax=docker/dockerfile:1
# Multi-arch (linux/amd64, linux/arm64), CPU-only, fully offline at runtime.
FROM python:3.11.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models/hf

WORKDIR /srv

# Fully pinned, per-architecture lock (torch from the PyTorch CPU index; no CUDA wheels)
COPY requirements-amd64.lock requirements-arm64.lock ./
# Architecture detected inside the build (works with BuildKit and the legacy builder alike)
RUN case "$(uname -m)" in \
      x86_64|amd64) LOCK=requirements-amd64.lock ;; \
      aarch64|arm64) LOCK=requirements-arm64.lock ;; \
      *) echo "unsupported architecture: $(uname -m)" >&2; exit 1 ;; \
    esac && pip install --only-binary=llama-cpp-python -r "$LOCK"

# Bake pinned model revisions into the image (downloaded as the runtime user so the HF cache is consistent)
RUN useradd -u 1000 -m app && mkdir -p /models /state && chown app /models /state
COPY scripts/download_models.py scripts/download_models.py
COPY src/app/model_registry.py src/app/model_registry.py
USER app
RUN python scripts/download_models.py && python -c "import transformers"
USER root

ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONPATH=/srv/src

COPY . .
USER app

EXPOSE 8000 8080
HEALTHCHECK --interval=15s --timeout=5s --start-period=45m --retries=5 \
  CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
