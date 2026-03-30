"""
API endpoints for the resilient two-phase classification pipeline.

Provides queue-pipeline (ingest), pause, resume, and start endpoints.
The existing /job-status/{job_id} endpoint works for pipeline jobs too
(same ClassificationJob model).
"""
import json
import logging
import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from fastapi import APIRouter, HTTPException, Form

from core.services.s3_client import S3Client
from core.fastapi.dependencies.s3_client import get_s3_client
from app.models.classification_job import JobStatus

logger = logging.getLogger(__name__)

classification_pipeline_router = APIRouter()

# Thread pool for running sync Celery helpers that create their own event loops
_thread_pool = ThreadPoolExecutor(max_workers=4)


async def _in_thread(fn, *args, **kwargs):
    """Run a sync function in a thread (avoids event-loop-in-event-loop)."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(_thread_pool, partial(fn, *args, **kwargs))


def _sync_get_job(job_id: str):
    """Sync wrapper: fetch job from DB (creates its own event loop)."""
    from worker.tasks.classification_pipeline import _run_async, _get_job_by_task_id
    return _run_async(_get_job_by_task_id(job_id))


def _sync_reset_job_status(job_id: str):
    """Sync wrapper: reset job status to STARTED (creates its own event loop)."""
    from worker.tasks.classification_pipeline import _run_async, _create_db_session
    from app.repositories.classification_job import ClassificationJobRepository
    from app.models.classification_job import ClassificationJob

    async def _do_reset():
        engine, factory = _create_db_session()
        try:
            async with factory() as session:
                repo = ClassificationJobRepository(ClassificationJob, session)
                await repo.update_status(job_id, JobStatus.STARTED.value, error_message=None)
        finally:
            await engine.dispose()

    _run_async(_do_reset())


@classification_pipeline_router.post("/queue-pipeline")
async def queue_pipeline(
    s3_file_key: str = Form(...),
    dataset_name: str = Form(None),
    sentiment_prompt: str = Form(...),
    category_prompt: str = Form(...),
    product_prompt: str = Form(...),
    batch_size: int = Form(500),
    column_mapping: str = Form(None),
    tenant_slug: str = Form(...),
    tenant_id: str = Form(""),
    subscription_id: str = Form(""),
    model_name: str = Form(None),
    sentiment_options: str = Form(None),
    category_options: str = Form(None),
    product_options: str = Form(None),
    target_dataset_id: str = Form(None),
):
    """Queue an S3 file for the resilient two-phase pipeline.

    Phase 1 (ingest) runs immediately: S3 → DB with NULL classification columns.
    Phase 2 (classify) runs as resumable per-batch tasks if no other job is active.
    """
    try:
        from worker.tasks.classification_pipeline import ingest_s3_file_pipeline

        # Validate S3 file exists
        s3_client = get_s3_client()
        if not s3_client.file_exists(s3_file_key):
            raise HTTPException(status_code=404, detail=f"File not found in S3: {s3_file_key}")

        # Parse column_mapping
        parsed_column_mapping = None
        if column_mapping:
            try:
                parsed_column_mapping = json.loads(column_mapping)
            except json.JSONDecodeError as e:
                raise HTTPException(status_code=400, detail=f"Invalid column_mapping JSON: {str(e)}")

        # Validate model_name
        ALLOWED_MODELS = {
            "gemini/gemini-2.5-flash",
            "gemini/gemini-2.5-flash-lite",
            "gemini/gemini-3-flash-preview",
        }
        if model_name and model_name not in ALLOWED_MODELS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid model_name: {model_name}. Allowed: {', '.join(sorted(ALLOWED_MODELS))}",
            )

        # Build filter_options
        filter_options = None
        if sentiment_options or category_options or product_options:
            filter_options = {}
            if sentiment_options:
                try:
                    filter_options['sentiments'] = json.loads(sentiment_options)
                except json.JSONDecodeError:
                    pass
            if category_options:
                try:
                    filter_options['categories'] = json.loads(category_options)
                except json.JSONDecodeError:
                    pass
            if product_options:
                try:
                    filter_options['products'] = json.loads(product_options)
                except json.JSONDecodeError:
                    pass

        # Queue the ingest task
        task_kwargs = dict(
            s3_file_key=s3_file_key,
            dataset_name=dataset_name,
            sentiment_prompt=sentiment_prompt,
            category_prompt=category_prompt,
            product_prompt=product_prompt,
            batch_size=batch_size,
            column_mapping=parsed_column_mapping,
            tenant_slug=tenant_slug,
            tenant_id=tenant_id,
            subscription_id=subscription_id,
        )
        if model_name:
            task_kwargs['model_name'] = model_name
        if filter_options:
            task_kwargs['filter_options'] = filter_options
        if target_dataset_id:
            task_kwargs['target_dataset_id'] = target_dataset_id

        task = ingest_s3_file_pipeline.apply_async(kwargs=task_kwargs)

        logger.info(f"Queued pipeline ingest task: {task.id} for file: {s3_file_key}")

        return {
            "job_id": task.id,
            "status": "PENDING",
            "message": "Pipeline job queued — Phase 1 (ingest) will start immediately",
            "s3_file_key": s3_file_key,
            "batch_size": batch_size,
            "pipeline": True,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error queuing pipeline: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to queue pipeline: {str(e)}")


@classification_pipeline_router.post("/job/{job_id}/pause")
async def pause_job(job_id: str):
    """Pause classification for a pipeline job."""
    from worker.tasks.classification_pipeline import (
        _set_pipeline_paused,
        _is_pipeline_cancelled,
    )

    if _is_pipeline_cancelled(job_id):
        raise HTTPException(status_code=409, detail="Job is already cancelled")

    _set_pipeline_paused(job_id)
    logger.info(f"Paused pipeline job: {job_id}")

    return {
        "job_id": job_id,
        "status": "paused",
        "message": "Classification paused. In-flight batches will finish, then pause takes effect.",
    }


@classification_pipeline_router.post("/job/{job_id}/resume")
async def resume_job(job_id: str):
    """Resume a paused pipeline job."""
    from worker.tasks.classification_pipeline import (
        _clear_pipeline_paused,
        _is_pipeline_cancelled,
        _acquire_classification_lock,
        _get_active_job_id,
        _dispatch_classify_tasks,
    )

    if _is_pipeline_cancelled(job_id):
        raise HTTPException(status_code=409, detail="Job is cancelled and cannot be resumed")

    _clear_pipeline_paused(job_id)

    job = await _in_thread(_sync_get_job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if not job.batch_manifest:
        raise HTTPException(status_code=400, detail="Job has no manifest — ingest may not have completed")

    if _acquire_classification_lock(job_id):
        logger.info(f"Resumed pipeline job {job_id} — lock acquired, dispatching classify tasks")
        await _in_thread(_dispatch_classify_tasks, job_id, job.batch_manifest)
        return {
            "job_id": job_id,
            "status": "resumed",
            "message": "Classification resumed and running.",
        }
    else:
        active = _get_active_job_id()
        logger.info(f"Resumed pipeline job {job_id} — lock held by {active}, will start when free")
        return {
            "job_id": job_id,
            "status": "queued",
            "message": f"Pause cleared. Another job ({active}) is active — this job will start when it finishes.",
        }


@classification_pipeline_router.post("/dataset/{dataset_name}/reindex-opensearch")
async def reindex_dataset_opensearch(
    dataset_name: str,
    tenant_slug: str = Form("cmrs"),
):
    """Re-push classified comments from PostgreSQL to OpenSearch for a dataset.

    Useful when OpenSearch data is stale or was indexed with missing fields.
    """
    try:
        from worker.tasks.classification_pipeline import _run_async, _reindex_dataset_to_opensearch
        result = await _in_thread(
            _run_async, _reindex_dataset_to_opensearch(dataset_name, tenant_slug)
        )
        return result
    except Exception as e:
        logger.error(f"Reindex failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@classification_pipeline_router.post("/job/{job_id}/start")
async def start_job(job_id: str):
    """Start (or restart) classification for a STARTED job."""
    from worker.tasks.classification_pipeline import (
        _clear_pipeline_paused,
        _is_pipeline_cancelled,
        _acquire_classification_lock,
        _get_active_job_id,
        _dispatch_classify_tasks,
    )

    if _is_pipeline_cancelled(job_id):
        raise HTTPException(status_code=409, detail="Job is cancelled")

    _clear_pipeline_paused(job_id)

    job = await _in_thread(_sync_get_job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if not job.batch_manifest:
        raise HTTPException(status_code=400, detail="Job has no manifest — ingest may not have completed")
    if job.status == JobStatus.SUCCESS.value:
        raise HTTPException(status_code=409, detail="Job is already completed")

    if _acquire_classification_lock(job_id):
        logger.info(f"Starting pipeline job {job_id}")
        await _in_thread(_dispatch_classify_tasks, job_id, job.batch_manifest)
        return {
            "job_id": job_id,
            "status": "started",
            "message": "Classification started.",
        }
    else:
        active = _get_active_job_id()
        return {
            "job_id": job_id,
            "status": "queued",
            "message": f"Another job ({active}) is active. This job will start when it finishes.",
        }


@classification_pipeline_router.post("/job/{job_id}/retry")
async def retry_failed_job(job_id: str):
    """Retry a failed pipeline job — reset status and re-dispatch classification for remaining unclassified rows."""
    from worker.tasks.classification_pipeline import (
        _clear_pipeline_paused,
        _acquire_classification_lock,
        _get_active_job_id,
        _dispatch_classify_tasks,
        _get_redis_client,
    )

    job = await _in_thread(_sync_get_job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if not job.batch_manifest:
        raise HTTPException(status_code=400, detail="Job has no manifest — ingest may not have completed")
    if job.status == JobStatus.SUCCESS.value:
        raise HTTPException(status_code=409, detail="Job already completed successfully")

    # Reset job status from FAILURE back to STARTED
    await _in_thread(_sync_reset_job_status, job_id)

    # Clear Redis stall counters and cancellation flags
    r = _get_redis_client()
    r.delete(f"pipeline_stall:{job_id}")
    r.delete(f"pipeline_redispatch_count:{job_id}")
    r.delete(f"pipeline_last_classified:{job_id}")
    r.delete(f"cancelled:classification:{job_id}")

    _clear_pipeline_paused(job_id)

    if _acquire_classification_lock(job_id):
        logger.info(f"Retrying failed pipeline job {job_id}")
        await _in_thread(_dispatch_classify_tasks, job_id, job.batch_manifest)
        return {
            "job_id": job_id,
            "status": "retrying",
            "message": "Classification re-dispatched for remaining unclassified rows.",
        }
    else:
        active = _get_active_job_id()
        return {
            "job_id": job_id,
            "status": "queued",
            "message": f"Another job ({active}) is active. Retry will start when it finishes.",
        }
