# Stage 1: Build stage
FROM python:3.11-slim AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.lock .
RUN pip install --no-cache-dir --prefix=/install -r requirements.lock

# Stage 2: Runtime stage
FROM python:3.11-slim

WORKDIR /app

# Copy installed python packages from builder
COPY --from=builder /install /usr/local

# Copy application source code
COPY . /app

ENV HF_HOME=/app/data/.cache/huggingface \
    FASTEMBED_CACHE_PATH=/app/data/.cache/fastembed \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1

# Create non-root user
RUN useradd -m -u 1000 citeguard && \
    mkdir -p /app/data/indexes /app/data/cache /app/data/uploads /app/data/sample_docs \
             /app/data/.cache/huggingface /app/data/.cache/fastembed && \
    chown -R citeguard:citeguard /app /home/citeguard

USER citeguard

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]