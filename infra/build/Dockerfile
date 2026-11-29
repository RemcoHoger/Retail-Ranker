# Multi-stage CPU serving image for retail-ranker FastAPI service.
# Stage 1 installs serving-only dependencies and packages retail_ranker.
# Stage 2 runs as a non-root user with mounted artifacts at /app/models.

FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install pinned runtime dependencies first to maximize layer cache reuse.
COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt

# Install only the retail_ranker package (without pulling dev/training deps).
COPY pyproject.toml .
COPY src/retail_ranker ./src/retail_ranker
RUN pip install --no-cache-dir --no-deps .


FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/app" \
    MODELS_DIR="/app/models" \
    MAX_CANDIDATES="500" \
    TORCH_NUM_THREADS="2"

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --shell /usr/sbin/nologin --create-home appuser

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
# pyproject.toml packages src/, so configs/ must be copied explicitly into PYTHONPATH.
COPY --chown=appuser:appgroup configs ./configs

RUN mkdir -p /app/models && chown appuser:appgroup /app/models

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=2)"]

# Single Uvicorn worker per container keeps PyTorch RAM bounded and Prometheus metrics consistent;
# scale horizontally across replicas in Kubernetes.
CMD ["uvicorn", "retail_ranker.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
