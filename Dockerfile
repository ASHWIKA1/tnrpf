# =============================================================================
# NEXUS Edge Intelligence Platform — Dockerfile
# Target: Raspberry Pi 4 (ARM64) and x86_64 development machines
# =============================================================================

FROM python:3.11-slim AS base

# Metadata
LABEL maintainer="NEXUS Edge Intelligence"
LABEL description="AI-Driven Non-Intrusive Edge Intelligence Platform"
LABEL version="1.0.0"

# Environment
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libffi-dev \
    libsqlite3-dev \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY config/ config/
COPY src/ src/
COPY scripts/ scripts/
COPY models/ models/

# Create data directory
RUN mkdir -p /app/data /app/models

# Expose API port
EXPOSE 8420

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8420/api/system/health')" || exit 1

# Default command
CMD ["python", "-m", "src.main", "run", "--config", "config/default.yaml"]
