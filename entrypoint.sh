#!/bin/bash

# Exit on any error
set -e

echo "🚀 Starting CMRS Classifier API..."
echo "📍 Current working directory: $(pwd)"
echo "🐍 Python location: $(which python || echo 'python not found in PATH')"
echo "📦 Virtual environment: /app/.venv"

# Explicitly activate virtual environment
echo "⚡ Activating virtual environment..."
source /app/.venv/bin/activate

# Verify virtual environment is active
echo "🔍 Activated Python: $(which python)"
echo "🔍 Python version: $(python --version)"

# Test uvicorn import
echo "🧪 Testing uvicorn import..."
python -c "import uvicorn; print('✅ uvicorn imported successfully')"

# Test other critical imports
echo "🧪 Testing other imports..."
python -c "import fastapi; print('✅ fastapi imported successfully')"
python -c "import sqlalchemy; print('✅ sqlalchemy imported successfully')"

echo "🎯 Starting FastAPI application..."
exec python main.py