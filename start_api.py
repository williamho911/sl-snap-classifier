#!/usr/bin/env python3
"""
ECS-compatible startup script for CMRS Classifier API
This ensures the virtual environment is properly activated
"""

import os
import sys
import subprocess

def main():
    print("🚀 Starting CMRS Classifier API...")
    print(f"📍 Current working directory: {os.getcwd()}")
    print(f"🐍 Python executable: {sys.executable}")
    print(f"🐍 Python version: {sys.version}")
    
    # Add virtual environment to Python path
    venv_path = "/app/.venv"
    site_packages = f"{venv_path}/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    
    if os.path.exists(site_packages):
        print(f"📦 Adding to Python path: {site_packages}")
        sys.path.insert(0, site_packages)
    
    # Verify critical imports
    try:
        import uvicorn
        print("✅ uvicorn imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import uvicorn: {e}")
        print(f"🔍 Python path: {sys.path}")
        sys.exit(1)
    
    try:
        import fastapi
        print("✅ fastapi imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import fastapi: {e}")
        sys.exit(1)
    
    print("🎯 Starting main.py...")
    
    # Import and run main
    try:
        import main
    except Exception as e:
        print(f"❌ Failed to run main.py: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()