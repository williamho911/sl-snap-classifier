import logging
from typing import Optional, List
from uuid import UUID
from datetime import datetime

from sqlalchemy import select, desc
from sqlalchemy.ext.asyncio import AsyncSession

from core.repository import BaseRepository
from app.models.classification_job import ClassificationJob, JobStatus

logger = logging.getLogger(__name__)


class ClassificationJobRepository(BaseRepository[ClassificationJob]):
    """Repository for ClassificationJob database operations."""

    async def create_job(
        self,
        celery_task_id: str,
        s3_file_key: str,
        dataset_name: Optional[str] = None,
        batch_size: int = 100,
        save_to_database: bool = True
    ) -> ClassificationJob:
        """Create a new classification job record."""
        job = ClassificationJob(
            celery_task_id=celery_task_id,
            s3_file_key=s3_file_key,
            dataset_name=dataset_name,
            batch_size=batch_size,
            save_to_database=str(save_to_database).lower(),
            status=JobStatus.PENDING.value
        )
        self.session.add(job)
        await self.session.commit()
        await self.session.refresh(job)
        logger.info(f"Created classification job: {job.id} for task: {celery_task_id}")
        return job

    async def find_by_celery_task_id(self, celery_task_id: str) -> Optional[ClassificationJob]:
        """Find a job by its Celery task ID."""
        query = select(ClassificationJob).where(
            ClassificationJob.celery_task_id == celery_task_id
        )
        result = await self.session.execute(query)
        return result.scalar_one_or_none()

    async def update_status(
        self,
        celery_task_id: str,
        status: str,
        **kwargs
    ) -> Optional[ClassificationJob]:
        """Update job status and optional fields."""
        job = await self.find_by_celery_task_id(celery_task_id)
        if not job:
            logger.warning(f"Job not found for task_id: {celery_task_id}")
            return None

        job.status = status

        # Update optional fields
        for key, value in kwargs.items():
            if hasattr(job, key):
                setattr(job, key, value)

        await self.session.commit()
        await self.session.refresh(job)
        return job

    async def mark_started(self, celery_task_id: str, total_rows: int = 0) -> Optional[ClassificationJob]:
        """Mark job as started."""
        job = await self.find_by_celery_task_id(celery_task_id)
        if not job:
            return None

        job.mark_started()
        job.total_rows = total_rows
        await self.session.commit()
        await self.session.refresh(job)
        return job

    async def update_progress(
        self,
        celery_task_id: str,
        current_batch: int,
        processed_rows: int,
        total_rows: int,
        total_saved_comments: int = 0,
        token_usage: dict = None,
    ) -> Optional[ClassificationJob]:
        """Update job progress."""
        job = await self.find_by_celery_task_id(celery_task_id)
        if not job:
            return None

        job.update_progress(current_batch, processed_rows, total_rows, token_usage=token_usage)
        job.total_saved_comments = total_saved_comments
        await self.session.commit()
        return job

    async def mark_completed(
        self,
        celery_task_id: str,
        results: dict
    ) -> Optional[ClassificationJob]:
        """Mark job as completed with results."""
        job = await self.find_by_celery_task_id(celery_task_id)
        if not job:
            return None

        job.mark_completed(results)
        await self.session.commit()
        await self.session.refresh(job)
        logger.info(f"Job completed: {celery_task_id}")
        return job

    async def mark_failed(
        self,
        celery_task_id: str,
        error_message: str
    ) -> Optional[ClassificationJob]:
        """Mark job as failed."""
        job = await self.find_by_celery_task_id(celery_task_id)
        if not job:
            return None

        job.mark_failed(error_message)
        await self.session.commit()
        await self.session.refresh(job)
        logger.error(f"Job failed: {celery_task_id} - {error_message}")
        return job

    async def get_recent_jobs(self, limit: int = 50) -> List[ClassificationJob]:
        """Get recent classification jobs."""
        query = select(ClassificationJob).order_by(
            desc(ClassificationJob.created_at)
        ).limit(limit)
        result = await self.session.execute(query)
        return list(result.scalars().all())

    async def get_jobs_by_status(self, status: str, limit: int = 50) -> List[ClassificationJob]:
        """Get jobs by status."""
        query = select(ClassificationJob).where(
            ClassificationJob.status == status
        ).order_by(
            desc(ClassificationJob.created_at)
        ).limit(limit)
        result = await self.session.execute(query)
        return list(result.scalars().all())
