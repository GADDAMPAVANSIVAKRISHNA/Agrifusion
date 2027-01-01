# Isolated CPU-Only AI Soil Inference Worker (Option D — Phase 8 Step 6)
# Separate from openfarm-api, openfarm-processor, and openfarm-ml-processor.
# Zero exposed ports, non-root UID/GID 10001:10001, read-only model mounts.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    HOME=/tmp \
    TMPDIR=/tmp

WORKDIR /app

COPY requirements.txt /app/requirements.txt

# Install CPU-only PyTorch wheel first (no CUDA/GPU bloat), then pinned scientific/worker deps.
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch==2.10.0+cpu --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r /app/requirements.txt

COPY worker.py /app/worker.py

RUN groupadd --gid 10001 aiworker && \
    useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin aiworker && \
    chown -R 10001:10001 /app

USER 10001:10001

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, redis; r=redis.from_url(os.environ['REDIS_URL'], socket_timeout=2); raise SystemExit(0 if r.exists('ai_soil_inference:heartbeat') else 1)"

CMD ["python", "/app/worker.py"]
