# syntax=docker/dockerfile:1
# API image: FastAPI plus ffmpeg. Base tag is pinned to a digest by `make pin-digests`.
FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
COPY requirements.txt .
RUN python -m venv /opt/venv && /opt/venv/bin/pip install --require-hashes -r requirements.txt
# CPU build of PyTorch for TraceNet; same version as development.
RUN /opt/venv/bin/pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml ./
COPY src ./src
RUN /opt/venv/bin/pip install --no-deps .

FROM python:3.12-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/* \
 && ffmpeg -version | head -1 \
 && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
COPY --from=builder /opt/venv /opt/venv
COPY config /app/config
WORKDIR /app
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp NUMBA_CACHE_DIR=/tmp/numba MPLCONFIGDIR=/tmp/mpl \
    TRUTHLENS_CONFIG_PATH=/app/config/truthlens.toml \
    TRUTHLENS_PROJECT_ROOT=/app TRUTHLENS_DATA_ROOT=/mnt/data \
    TRUTHLENS_SAMPLE_DIR=/mnt/sample TRUTHLENS_TEST_DIR=/mnt/testdata \
    TRUTHLENS_MODEL_DIR=/models TRUTHLENS_CACHE_DIR=/features_cache \
    TRUTHLENS_WORK_DIR=/work
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"
CMD ["uvicorn", "--factory", "truthlens.api.main:app_factory", "--host", "0.0.0.0", "--port", "8000", "--no-server-header"]
