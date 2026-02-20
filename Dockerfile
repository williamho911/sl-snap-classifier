# Multi-stage Dockerfile for CMRS Classifier
# Stage 1: Base image with dependencies
FROM python:3.11-slim AS base

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    curl \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Poetry (latest version that supports package-mode)
RUN pip install poetry==1.8.3

# Configure Poetry
ENV POETRY_NO_INTERACTION=1 \
    POETRY_VENV_IN_PROJECT=1 \
    POETRY_CACHE_DIR=/tmp/poetry_cache \
    POETRY_VENV_PATH=/app/.venv

# Set work directory
WORKDIR /app

# Copy dependency files
COPY pyproject.toml poetry.lock ./

# Create virtual environment and install dependencies
# Run `poetry lock` first to ensure lock file is compatible with the Docker Poetry version
RUN python -m venv /app/.venv && \
    . /app/.venv/bin/activate && \
    poetry lock && \
    poetry install --only=main --no-root && \
    rm -rf $POETRY_CACHE_DIR

# Stage 2: Production image
FROM python:3.11-slim AS production

# Install system runtime dependencies + supervisor
RUN apt-get update && apt-get install -y \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && pip install supervisor

# Create app user
RUN groupadd -r appuser && useradd -r -g appuser appuser

# Set work directory
WORKDIR /app

# Copy virtual environment from base stage
COPY --from=base /app/.venv /app/.venv

# Make sure to use venv
ENV PATH="/app/.venv/bin:$PATH"

# Copy application code
COPY . .

# Make scripts executable
RUN chmod +x /app/entrypoint.sh && \
    chmod +x /app/entrypoint-combined.sh && \
    chmod +x /app/start_api.py

# Create necessary directories
RUN mkdir -p /app/logs && \
    mkdir -p /app/temp && \
    chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/classifier/health || exit 1

# Default command - runs both API and Celery worker via supervisord
# Use bash to execute script (bypasses execute permission issues)
CMD ["/bin/bash", "/app/entrypoint-combined.sh"]

# Stage 3: Development image
FROM base AS development

# Install development dependencies
RUN poetry install --no-root

# Copy application code
COPY . .

# Create directories
RUN mkdir -p /app/logs /app/temp

# Default command for development  
CMD ["python", "main.py"]
