#!/usr/bin/env python3
"""
Start Celery worker for classification tasks.
Usage: python start_worker.py
"""

import os
import sys
from worker import celery_app

if __name__ == '__main__':
    # Set log level
    os.environ.setdefault('CELERY_LOG_LEVEL', 'INFO')
    
    # Start worker
    celery_app.worker_main([
        'worker',
        '--loglevel=info',
        '--concurrency=2',  # Adjust based on your system
        '--queues=classification-queue,test-queue'
    ])