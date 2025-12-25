#!/bin/bash

# Exit on any error
set -e

echo "🚀 Starting CMRS Classifier (API + Celery Worker)...."
echo "📍 Current working directory: $(pwd)"

# Explicitly activate virtual environment
echo "⚡ Activating virtual environment..."
source /app/.venv/bin/activate

# Verify virtual environment is active
echo "🔍 Activated Python: $(which python)"
echo "🔍 Python version: $(python --version)"

# Test critical imports
echo "🧪 Testing imports..."
python -c "import uvicorn; print('✅ uvicorn imported successfully')"
python -c "import celery; print('✅ celery imported successfully')"

# Create logs directory if not exists
mkdir -p /app/logs

echo "🎯 Starting Supervisord (API + Celery Worker)..."
exec /app/.venv/bin/supervisord -c /app/supervisord.docker.conf
