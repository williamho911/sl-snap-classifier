from uuid import uuid4
from enum import Enum

from core.utils.datetime import utcnow

from sqlalchemy import Column, String, DateTime, Text, JSON, Integer, BigInteger, Boolean
from sqlalchemy.dialects.postgresql import UUID

from core.database import Base
from core.database.mixins import TimestampMixin


class JobStatus(str, Enum):
    PENDING = "PENDING"
    STARTED = "STARTED"
    PROGRESS = "PROGRESS"
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"
    REVOKED = "REVOKED"


class ClassificationJob(Base, TimestampMixin):
    """
    Stores classification job status and results in the database.
    This persists job data that would otherwise only be in Redis (Celery).
    """
    __tablename__ = "classification_jobs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)

    # Celery task tracking
    celery_task_id = Column(String(255), unique=True, nullable=False, index=True)
    status = Column(String(50), default=JobStatus.PENDING.value, nullable=False)

    # Job configuration
    s3_file_key = Column(String(500), nullable=False)
    dataset_name = Column(String(255), nullable=True)
    batch_size = Column(Integer, default=100)
    save_to_database = Column(String(10), default="true")

    # Progress tracking
    total_rows = Column(BigInteger, default=0)
    processed_rows = Column(BigInteger, default=0)
    total_batches = Column(Integer, default=0)
    current_batch = Column(Integer, default=0)
    progress_percentage = Column(Integer, default=0)

    # Results summary
    total_saved_comments = Column(BigInteger, default=0)
    valid_records = Column(BigInteger, default=0)
    invalid_records = Column(BigInteger, default=0)
    brand_name = Column(Text, nullable=True)
    country = Column(String(50), nullable=True)

    # Timing
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    processing_time_seconds = Column(Integer, nullable=True)

    # Error handling
    error_message = Column(Text, nullable=True)

    # Full results (JSON blob for complete job output)
    results = Column(JSON, nullable=True)

    # Validation summary
    validation_summary = Column(JSON, nullable=True)

    # Batch API fields
    is_batch_mode = Column(Boolean, default=False, nullable=False, server_default="false")
    gemini_batch_job_name = Column(Text, nullable=True)

    # Token usage tracking (accumulated per-batch)
    token_usage = Column(JSON, nullable=True)

    # Pipeline fields (resilient two-phase architecture)
    batch_manifest = Column(JSON, nullable=True)
    completed_batches = Column(Integer, default=0, nullable=False, server_default="0")

    __mapper_args__ = {"eager_defaults": True}

    def __repr__(self):
        return f"<ClassificationJob(id={self.id}, celery_task_id='{self.celery_task_id}', status='{self.status}')>"

    def mark_started(self):
        """Mark job as started."""
        self.status = JobStatus.STARTED.value
        self.started_at = utcnow()

    def update_progress(self, current_batch: int, processed_rows: int, total_rows: int,
                        token_usage: dict = None):
        """Update job progress."""
        self.status = JobStatus.PROGRESS.value
        self.current_batch = current_batch
        self.processed_rows = processed_rows
        self.total_rows = total_rows
        self.progress_percentage = int((processed_rows / total_rows * 100)) if total_rows > 0 else 0

        if token_usage:
            existing = self.token_usage or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
            self.token_usage = {
                "input_tokens": existing["input_tokens"] + token_usage["input_tokens"],
                "output_tokens": existing["output_tokens"] + token_usage["output_tokens"],
                "total_tokens": existing["total_tokens"] + token_usage["total_tokens"],
            }

    def mark_completed(self, results: dict):
        """Mark job as completed successfully."""
        self.status = JobStatus.SUCCESS.value
        self.completed_at = utcnow()
        self.results = results

        # Extract summary fields
        self.total_rows = results.get('total_rows', 0)
        self.processed_rows = results.get('total_processed_rows', 0)
        self.total_saved_comments = results.get('total_saved_comments', 0)
        self.total_batches = results.get('batches_processed', 0)
        self.brand_name = results.get('brand_name')
        self.country = results.get('country')
        self.progress_percentage = 100

        # Calculate processing time
        if self.started_at:
            self.processing_time_seconds = int((self.completed_at - self.started_at).total_seconds())

        # Copy accumulated token usage into results for convenience
        if self.token_usage:
            results['token_usage'] = self.token_usage

        # Extract validation summary
        if 'validation_summary' in results:
            self.validation_summary = results['validation_summary']
            self.valid_records = results['validation_summary'].get('valid_records', 0)
            self.invalid_records = results['validation_summary'].get('invalid_records', 0)

    def mark_failed(self, error_message: str):
        """Mark job as failed."""
        self.status = JobStatus.FAILURE.value
        self.completed_at = utcnow()
        self.error_message = error_message

        if self.started_at:
            self.processing_time_seconds = int((self.completed_at - self.started_at).total_seconds())
