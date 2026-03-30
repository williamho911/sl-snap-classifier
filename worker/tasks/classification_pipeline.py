"""
Resilient two-phase classification pipeline.

Phase 1 (ingest): S3 → DB with NULL classification columns (~30-60s).
Phase 2 (classify): DB → Gemini → UPDATE → OpenSearch (per-batch, resumable).

Each phase is an independent Celery task.  The DB is the checkpoint — if the
worker dies mid-classify, unclassified rows (sentiment_classification IS NULL)
are simply re-dispatched by the monitor.
"""
import json
import math
import time
import traceback
import logging
import asyncio
from typing import Optional, Dict, Any
from uuid import UUID

import pandas as pd
import redis as redis_lib
from celery import current_task
from celery.exceptions import SoftTimeLimitExceeded
from sqlalchemy import select, func, update, or_, cast, String

from worker import celery_app
from core.config import config
from core.services.s3_client import S3Client
from core.services.gemini_client import GeminiClient, ClassificationCancelledError
from core.services.llm_utils import is_rate_limit_error
from app.models.comment import Comment
from app.models.dataset import Dataset
from app.models.classification_job import ClassificationJob, JobStatus
from app.repositories.comment import CommentRepository
from app.repositories.dataset import DatasetRepository
from app.repositories.classification_job import ClassificationJobRepository

# Reuse pure helpers from classification.py (no side effects)
from worker.tasks.classification import (
    _process_single_batch_v2,
    _iterate_s3_batches_v2,
    _extract_file_metadata_v2,
)

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────
INGEST_BATCH_SIZE = 500       # rows per DB insert during ingest
CLASSIFY_BATCH_SIZE = 250     # rows per Gemini call during classify
MONITOR_INTERVAL = 60         # seconds between monitor checks
STALL_THRESHOLD = 10          # consecutive zero-progress checks before re-dispatch (~10 min)
MAX_STALL_REDISPATCHES = 5    # max re-dispatches before marking job FAILURE
LOCK_TTL = 3600               # single-job lock TTL (1 hour, refreshed by monitor)
CLASSIFY_STAGGER = 10         # seconds between dispatched classify tasks
ORPHAN_CHECK_INTERVAL = 300   # seconds between orphan queue checks (5 min)

REDIS_KEY_ACTIVE_JOB = "active_classification_job"
REDIS_KEY_PAUSED_PREFIX = "paused:classification:"
REDIS_KEY_CANCELLED_PREFIX = "cancelled:classification:"


# ── Infrastructure helpers ───────────────────────────────────────────────────

def _get_redis_client():
    """Sync Redis client (general cache DB)."""
    ssl_config = {}
    if config.redis_tls_enabled:
        ssl_config = {
            'ssl_cert_reqs': None,
            'ssl_check_hostname': False,
            'ssl_ca_certs': None,
        }
    return redis_lib.from_url(
        config.redis_url,
        socket_connect_timeout=10,
        socket_timeout=30,
        **ssl_config,
    )


def _create_db_session():
    """Fresh async engine + session factory.  Caller must dispose engine."""
    from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
    from sqlalchemy.orm import sessionmaker

    engine = create_async_engine(config.database_url, echo=False)
    factory = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    return engine, factory


def _run_async(coro):
    """Run async coroutine in a new event loop (Celery-safe)."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _sync_get_job_status(task_id: str):
    """Sync DB query to get job status — safe to call from any context (no event loop needed)."""
    from sqlalchemy import create_engine, text as sa_text
    sync_url = config.database_url.replace('postgresql+asyncpg://', 'postgresql://')
    engine = create_engine(sync_url)
    try:
        with engine.connect() as conn:
            row = conn.execute(
                sa_text("SELECT status FROM classification_jobs WHERE celery_task_id = :tid LIMIT 1"),
                {"tid": task_id},
            ).fetchone()
            if row:
                return {"status": row[0]}
            return None
    finally:
        engine.dispose()


# ── Redis: single-job lock ───────────────────────────────────────────────────

def _acquire_classification_lock(job_id: str) -> bool:
    """Try to acquire the single-active-job lock.

    If the lock is held by a job that is in a terminal state (SUCCESS,
    FAILURE, REVOKED) or no longer exists in the DB, force-release the
    stale lock first.  This prevents restarts from leaving orphan locks.
    """
    r = _get_redis_client()

    # Fast path: lock is free
    if r.set(REDIS_KEY_ACTIVE_JOB, job_id, nx=True, ex=LOCK_TTL):
        return True

    # Lock is held — check if the holder is still alive
    holder = r.get(REDIS_KEY_ACTIVE_JOB)
    if not holder:
        # Race: disappeared between SET NX and GET — retry once
        return bool(r.set(REDIS_KEY_ACTIVE_JOB, job_id, nx=True, ex=LOCK_TTL))

    holder_id = holder.decode()
    if holder_id == job_id:
        # We already hold the lock (e.g. re-dispatching after stall)
        r.expire(REDIS_KEY_ACTIVE_JOB, LOCK_TTL)
        return True

    # Check if holder's job is stale (sync DB query to avoid event-loop conflicts)
    TERMINAL_STATES = {JobStatus.SUCCESS.value, JobStatus.FAILURE.value, JobStatus.REVOKED.value}
    try:
        holder_job = _sync_get_job_status(holder_id)
        is_stale = False

        if holder_job is None:
            is_stale = True
            reason = "NOT_FOUND"
        elif holder_job['status'] in TERMINAL_STATES:
            is_stale = True
            reason = holder_job['status']
        elif holder_job['status'] in (JobStatus.STARTED.value, JobStatus.PROGRESS.value):
            ttl = r.ttl(REDIS_KEY_ACTIVE_JOB)
            if ttl >= 0 and ttl < LOCK_TTL // 2:
                is_stale = True
                reason = f"{holder_job['status']} with TTL={ttl}s (stale)"

        if is_stale:
            logger.warning(
                f"[Pipeline] Stale lock held by {holder_id} ({reason}). Force-releasing."
            )
            r.delete(REDIS_KEY_ACTIVE_JOB)
            return bool(r.set(REDIS_KEY_ACTIVE_JOB, job_id, nx=True, ex=LOCK_TTL))
    except Exception as e:
        logger.warning(f"[Pipeline] Failed to check lock holder status: {e}")

    return False


def _release_classification_lock(job_id: str) -> bool:
    """Release the lock only if we own it (compare-and-delete)."""
    r = _get_redis_client()
    pipe = r.pipeline(True)
    try:
        pipe.watch(REDIS_KEY_ACTIVE_JOB)
        current = pipe.get(REDIS_KEY_ACTIVE_JOB)
        if current and current.decode() == job_id:
            pipe.multi()
            pipe.delete(REDIS_KEY_ACTIVE_JOB)
            pipe.execute()
            return True
        pipe.unwatch()
        return False
    except redis_lib.WatchError:
        return False


def _refresh_classification_lock(job_id: str):
    """Refresh TTL if we still own the lock."""
    r = _get_redis_client()
    current = r.get(REDIS_KEY_ACTIVE_JOB)
    if current and current.decode() == job_id:
        r.expire(REDIS_KEY_ACTIVE_JOB, LOCK_TTL)


def _get_active_job_id() -> Optional[str]:
    """Return the job_id that currently holds the lock, or None."""
    r = _get_redis_client()
    val = r.get(REDIS_KEY_ACTIVE_JOB)
    return val.decode() if val else None


# ── Redis: pause / cancel flags ──────────────────────────────────────────────

def _is_pipeline_paused(job_id: str) -> bool:
    r = _get_redis_client()
    return r.get(f"{REDIS_KEY_PAUSED_PREFIX}{job_id}") == b"true"


def _set_pipeline_paused(job_id: str):
    r = _get_redis_client()
    r.set(f"{REDIS_KEY_PAUSED_PREFIX}{job_id}", "true", ex=86400)


def _clear_pipeline_paused(job_id: str):
    r = _get_redis_client()
    r.delete(f"{REDIS_KEY_PAUSED_PREFIX}{job_id}")


def _is_pipeline_cancelled(job_id: str) -> bool:
    r = _get_redis_client()
    return r.get(f"{REDIS_KEY_CANCELLED_PREFIX}{job_id}") == b"true"


# ── DB helpers (async, run via _run_async) ───────────────────────────────────

async def _create_job_record(
    celery_task_id: str,
    s3_file_key: str,
    dataset_name: Optional[str],
    batch_size: int,
):
    engine, factory = _create_db_session()
    try:
        async with factory() as session:
            repo = ClassificationJobRepository(ClassificationJob, session)
            return await repo.create_job(
                celery_task_id=celery_task_id,
                s3_file_key=s3_file_key,
                dataset_name=dataset_name,
                batch_size=batch_size,
                save_to_database=True,
            )
    finally:
        await engine.dispose()


async def _update_job_manifest(celery_task_id: str, manifest: dict, total_rows: int, total_batches: int):
    """Mark job STARTED and attach batch_manifest."""
    engine, factory = _create_db_session()
    try:
        async with factory() as session:
            repo = ClassificationJobRepository(ClassificationJob, session)
            job = await repo.find_by_celery_task_id(celery_task_id)
            if not job:
                return
            job.mark_started()
            job.total_rows = total_rows
            job.total_batches = total_batches
            job.batch_manifest = manifest
            await session.commit()
    finally:
        await engine.dispose()


async def _update_job_progress(celery_task_id: str, processed_rows: int, completed_batches: int,
                               total_rows: int, token_usage: dict = None):
    engine, factory = _create_db_session()
    try:
        async with factory() as session:
            repo = ClassificationJobRepository(ClassificationJob, session)
            job = await repo.find_by_celery_task_id(celery_task_id)
            if not job:
                return
            job.status = JobStatus.PROGRESS.value
            job.processed_rows = processed_rows
            job.completed_batches = completed_batches
            job.total_rows = total_rows
            job.progress_percentage = int((processed_rows / total_rows) * 100) if total_rows > 0 else 0
            job.total_saved_comments = processed_rows

            # Accumulate token usage across batches
            if token_usage:
                existing = job.token_usage or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
                job.token_usage = {
                    "input_tokens": existing["input_tokens"] + token_usage.get("input_tokens", 0),
                    "output_tokens": existing["output_tokens"] + token_usage.get("output_tokens", 0),
                    "total_tokens": existing["total_tokens"] + token_usage.get("total_tokens", 0),
                }

            await session.commit()
    finally:
        await engine.dispose()


async def _mark_job_completed(celery_task_id: str, results: dict):
    engine, factory = _create_db_session()
    try:
        async with factory() as session:
            repo = ClassificationJobRepository(ClassificationJob, session)
            await repo.mark_completed(celery_task_id, results)
    finally:
        await engine.dispose()


async def _mark_job_failed(celery_task_id: str, error_message: str):
    engine, factory = _create_db_session()
    try:
        async with factory() as session:
            repo = ClassificationJobRepository(ClassificationJob, session)
            await repo.mark_failed(celery_task_id, error_message)
    finally:
        await engine.dispose()


async def _mark_job_revoked(celery_task_id: str, message: str):
    engine, factory = _create_db_session()
    try:
        async with factory() as session:
            repo = ClassificationJobRepository(ClassificationJob, session)
            await repo.update_status(celery_task_id, status=JobStatus.REVOKED.value, error_message=message)
    finally:
        await engine.dispose()


async def _get_job_by_task_id(celery_task_id: str) -> Optional[ClassificationJob]:
    engine, factory = _create_db_session()
    try:
        async with factory() as session:
            repo = ClassificationJobRepository(ClassificationJob, session)
            return await repo.find_by_celery_task_id(celery_task_id)
    finally:
        await engine.dispose()


def _ensure_uuid(val):
    """Convert string to UUID if needed."""
    if isinstance(val, str):
        return UUID(val)
    return val


def _sentiment_is_unclassified():
    """Condition: sentiment_classification is SQL NULL or JSON null literal."""
    return or_(
        Comment.sentiment_classification.is_(None),
        cast(Comment.sentiment_classification, String) == 'null',
    )


async def _count_unclassified_rows(dataset_id) -> int:
    """Count comments with NULL/json-null sentiment_classification for a dataset."""
    dataset_id = _ensure_uuid(dataset_id)
    engine, factory = _create_db_session()
    try:
        async with factory() as session:
            result = await session.execute(
                select(func.count()).select_from(Comment).where(
                    Comment.dataset_id == dataset_id,
                    _sentiment_is_unclassified(),
                    Comment.has_error == False,
                )
            )
            return result.scalar() or 0
    finally:
        await engine.dispose()


async def _count_classified_rows(dataset_id) -> int:
    """Count comments with actual (non-null) sentiment_classification for a dataset."""
    dataset_id = _ensure_uuid(dataset_id)
    engine, factory = _create_db_session()
    try:
        async with factory() as session:
            result = await session.execute(
                select(func.count()).select_from(Comment).where(
                    Comment.dataset_id == dataset_id,
                    Comment.sentiment_classification.isnot(None),
                    cast(Comment.sentiment_classification, String) != 'null',
                )
            )
            return result.scalar() or 0
    finally:
        await engine.dispose()


async def _claim_unclassified_rows(dataset_id, limit: int = CLASSIFY_BATCH_SIZE) -> list:
    """Fetch rows needing classification, ordered by row_number."""
    dataset_id = _ensure_uuid(dataset_id)
    engine, factory = _create_db_session()
    try:
        async with factory() as session:
            result = await session.execute(
                select(
                    Comment.id,
                    Comment.uid,
                    Comment.comment_message,
                    Comment.original_post_title,
                    Comment.commenter_name,
                    Comment.original_sentiment,
                    Comment.comment_date,
                    Comment.brand_name,
                    Comment.country,
                    Comment.row_number,
                ).where(
                    Comment.dataset_id == dataset_id,
                    _sentiment_is_unclassified(),
                    Comment.has_error == False,
                ).order_by(Comment.row_number).limit(limit)
            )
            return [row._asdict() for row in result.all()]
    finally:
        await engine.dispose()


async def _update_classified_rows(classified_df: pd.DataFrame, dataset_id):
    """UPDATE classification columns for rows by primary key ID, with idempotency guard."""
    dataset_id = _ensure_uuid(dataset_id)
    engine, factory = _create_db_session()
    try:
        async with factory() as session:
            updated = 0
            for _, row in classified_df.iterrows():
                comment_id = row.get('id')
                if not comment_id:
                    continue

                values = {}
                for col in ['sentiment_classification', 'category_classification', 'product_classification']:
                    val = row.get(col)
                    if val is None:
                        continue
                    # Reject bare NaN/Inf — not valid JSON
                    if isinstance(val, float) and not math.isfinite(val):
                        continue
                    if isinstance(val, str):
                        stripped = val.strip()
                        if stripped in ('NaN', 'Infinity', '-Infinity', ''):
                            continue
                        try:
                            val = json.loads(stripped)
                        except (json.JSONDecodeError, TypeError):
                            pass
                    # Sanitize any NaN/Inf nested inside dicts/lists from Gemini
                    if isinstance(val, (dict, list)):
                        try:
                            json.dumps(val, allow_nan=False)
                        except (ValueError, TypeError):
                            sanitized = json.dumps(val, default=str)
                            for token in ('NaN', '-Infinity', 'Infinity'):
                                sanitized = sanitized.replace(token, 'null')
                            val = json.loads(sanitized)
                    values[col] = val

                if not values:
                    continue

                stmt = (
                    update(Comment)
                    .where(
                        Comment.id == comment_id,
                        _sentiment_is_unclassified(),  # idempotency guard
                    )
                    .values(**values)
                )
                result = await session.execute(stmt)
                updated += result.rowcount

            await session.commit()
            return updated
    finally:
        await engine.dispose()


async def _get_validation_summary(dataset_id):
    engine, factory = _create_db_session()
    try:
        async with factory() as session:
            repo = CommentRepository(Comment, session)
            return await repo.get_validation_summary(dataset_id)
    finally:
        await engine.dispose()


async def _find_next_queued_job() -> Optional[ClassificationJob]:
    """Find oldest non-paused STARTED/PROGRESS job with a batch_manifest (ready for classification)."""
    engine, factory = _create_db_session()
    try:
        async with factory() as session:
            result = await session.execute(
                select(ClassificationJob).where(
                    or_(
                        ClassificationJob.status == JobStatus.STARTED.value,
                        ClassificationJob.status == JobStatus.PROGRESS.value,
                    ),
                    ClassificationJob.batch_manifest.isnot(None),
                ).order_by(ClassificationJob.created_at).limit(20)
            )
            jobs = result.scalars().all()
            for job in jobs:
                if not _is_pipeline_paused(job.celery_task_id):
                    return job
                logger.info(f"[Pipeline] Skipping paused job {job.celery_task_id}")
            return None
    finally:
        await engine.dispose()


# ── OpenSearch helper ────────────────────────────────────────────────────────

def _push_to_opensearch(comments_data: list, dataset_name: str, tenant_slug: str):
    """Index classified comments to OpenSearch (non-blocking, log errors)."""
    if not config.OPENSEARCH_ENABLED or not comments_data:
        return
    try:
        from core.services.opensearch_service import get_opensearch_service
        os_service = get_opensearch_service()
        os_service.create_index(tenant_slug)
        os_docs = [
            os_service.transform_comment_for_indexing(
                c, dataset_name=dataset_name, tenant_slug=tenant_slug,
            )
            for c in comments_data
        ]
        if os_docs:
            os_result = os_service.bulk_index(tenant_slug, os_docs)
            logger.info(
                f"[Pipeline] OpenSearch indexed: {os_result['success']} docs, "
                f"{os_result['errors']} errors"
            )
    except Exception as e:
        logger.warning(f"[Pipeline] OpenSearch error: {e}")


async def _reindex_dataset_to_opensearch(dataset_name: str, tenant_slug: str):
    """Read all classified comments for a dataset from DB and push to OpenSearch."""
    from core.services.opensearch_service import get_opensearch_service

    engine, factory = _create_db_session()
    try:
        async with factory() as session:
            # Find the dataset
            ds_result = await session.execute(
                select(Dataset).where(Dataset.name == dataset_name)
            )
            dataset = ds_result.scalars().first()
            if not dataset:
                return {"error": f"Dataset '{dataset_name}' not found"}

            # Fetch all classified rows
            result = await session.execute(
                select(Comment).where(
                    Comment.dataset_id == dataset.id,
                    Comment.has_error == False,
                )
            )
            rows = result.scalars().all()

            if not rows:
                return {"message": "No rows found", "indexed": 0}

            # Convert to dicts for OpenSearch
            os_service = get_opensearch_service()
            os_service.create_index(tenant_slug)

            os_docs = []
            for row in rows:
                comment_dict = {
                    'id': row.id,
                    'uid': row.uid,
                    'dataset_id': row.dataset_id,
                    'comment_message': row.comment_message,
                    'original_post_title': row.original_post_title,
                    'commenter_name': row.commenter_name,
                    'comment_date': row.comment_date,
                    'brand_name': row.brand_name,
                    'country': row.country,
                    'row_number': row.row_number,
                    'has_error': row.has_error,
                    'original_sentiment': row.original_sentiment,
                    'sentiment_classification': row.sentiment_classification,
                    'category_classification': row.category_classification,
                    'product_classification': row.product_classification,
                    'chunk': row.chunk,
                    'created_at': row.created_at,
                }
                doc = os_service.transform_comment_for_indexing(
                    comment_dict, dataset_name=dataset_name, tenant_slug=tenant_slug,
                )
                os_docs.append(doc)

            if os_docs:
                os_result = os_service.bulk_index(tenant_slug, os_docs)
                return {
                    "message": f"Re-indexed {len(os_docs)} docs",
                    "success": os_result.get('success', 0),
                    "errors": os_result.get('errors', 0),
                }
            return {"message": "No docs to index", "indexed": 0}
    finally:
        await engine.dispose()


# ── Start next queued job ────────────────────────────────────────────────────

def _start_next_queued_job():
    """Find and start the next queued job if the lock is free (skip paused jobs)."""
    next_job = _run_async(_find_next_queued_job())
    if not next_job:
        logger.info("[Pipeline] No queued jobs to start")
        return

    job_id = next_job.celery_task_id

    if not _acquire_classification_lock(job_id):
        logger.info(f"[Pipeline] Lock held by another job, cannot start {job_id}")
        return

    logger.info(f"[Pipeline] Starting next queued job: {job_id}")
    manifest = next_job.batch_manifest
    if not manifest:
        _release_classification_lock(job_id)
        return

    _dispatch_classify_tasks(job_id, manifest)


def _dispatch_classify_tasks(job_id: str, manifest: dict):
    """Dispatch classify_batch_pipeline tasks + monitor for a job."""
    dataset_id = manifest.get('dataset_id')
    if not dataset_id:
        logger.error(f"[Pipeline] No dataset_id in manifest for job {job_id}")
        return

    logger.info(f"[Pipeline] Checking unclassified rows for dataset_id={dataset_id} (type={type(dataset_id).__name__})")

    remaining = _run_async(_count_unclassified_rows(dataset_id))
    if remaining == 0:
        logger.info(f"[Pipeline] No unclassified rows for job {job_id} (dataset_id={dataset_id})")

        # Debug: count total rows and error rows for this dataset
        try:
            async def _debug_counts():
                ds_id = _ensure_uuid(dataset_id)
                engine, factory = _create_db_session()
                try:
                    async with factory() as session:
                        total = await session.execute(
                            select(func.count()).select_from(Comment).where(Comment.dataset_id == ds_id)
                        )
                        errors = await session.execute(
                            select(func.count()).select_from(Comment).where(
                                Comment.dataset_id == ds_id, Comment.has_error == True
                            )
                        )
                        null_sentiment = await session.execute(
                            select(func.count()).select_from(Comment).where(
                                Comment.dataset_id == ds_id, Comment.sentiment_classification.is_(None)
                            )
                        )
                        return total.scalar(), errors.scalar(), null_sentiment.scalar()
                finally:
                    await engine.dispose()

            total, errors, null_sent = _run_async(_debug_counts())
            logger.info(
                f"[Pipeline] Debug: total_rows={total}, has_error=True: {errors}, "
                f"sentiment_classification IS NULL: {null_sent}"
            )
        except Exception as e:
            logger.warning(f"[Pipeline] Debug count failed: {e}")

        # All rows already classified — mark job complete, release lock, start next
        try:
            _run_async(_mark_job_completed(job_id, {'status': 'SUCCESS', 'total_rows': 0}))
        except Exception as e:
            logger.warning(f"[Pipeline] Failed to mark job completed: {e}")
        _release_classification_lock(job_id)
        logger.info(f"[Pipeline] Job {job_id} completed (no unclassified rows). Lock released.")
        _start_next_queued_job()
        return

    num_tasks = max(1, (remaining + CLASSIFY_BATCH_SIZE - 1) // CLASSIFY_BATCH_SIZE)
    # Cap at a reasonable number to avoid flooding the queue
    num_tasks = min(num_tasks, 50)

    logger.info(f"[Pipeline] Dispatching {num_tasks} classify tasks for job {job_id} ({remaining} rows remaining)")

    for i in range(num_tasks):
        classify_batch_pipeline.apply_async(
            kwargs={'job_id': job_id},
            countdown=i * CLASSIFY_STAGGER,
        )

    # Dispatch monitor
    monitor_classification_pipeline.apply_async(
        kwargs={'job_id': job_id},
        countdown=MONITOR_INTERVAL,
    )


# ═════════════════════════════════════════════════════════════════════════════
# TASK 1: INGEST S3 FILE → DB (Phase 1)
# ═════════════════════════════════════════════════════════════════════════════

@celery_app.task(bind=True, name="ingest_s3_file_pipeline", soft_time_limit=600, time_limit=660)
def ingest_s3_file_pipeline(
    self,
    s3_file_key: str,
    dataset_name: Optional[str] = None,
    sentiment_prompt: str = "",
    category_prompt: str = "",
    product_prompt: str = "",
    batch_size: int = INGEST_BATCH_SIZE,
    column_mapping: Optional[Dict[str, str]] = None,
    tenant_slug: str = "",
    tenant_id: str = "",
    subscription_id: str = "",
    model_name: Optional[str] = None,
    filter_options: Optional[Dict[str, Any]] = None,
    target_dataset_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Phase 1: Download S3 file, standardize columns, bulk INSERT raw rows to DB.

    Classification columns stay NULL — Phase 2 fills them in.
    """
    column_mapping = column_mapping or {}
    if not tenant_slug:
        raise ValueError("tenant_slug is required")

    celery_task_id = current_task.request.id
    logger.info(f"[Pipeline Ingest] Starting: {celery_task_id}, file={s3_file_key}")

    try:
        # 1. Create job record
        _run_async(_create_job_record(celery_task_id, s3_file_key, dataset_name, batch_size))

        # 2. Extract metadata from first batch
        metadata = _extract_file_metadata_v2(s3_file_key, batch_size, column_mapping)
        brand_name = metadata.get('brand_name') or "BRAND"
        country = metadata.get('country') or "HK"
        total_rows = metadata.get('total_rows', 0)

        logger.info(f"[Pipeline Ingest] Metadata: brand={brand_name}, country={country}, rows={total_rows}")

        # 3. Create or look up dataset record
        row_offset = 0

        dataset = None
        if target_dataset_id:
            # APPEND MODE — look up existing dataset, get row offset
            try:
                async def _get_target_dataset():
                    engine, factory = _create_db_session()
                    try:
                        async with factory() as session:
                            ds = await session.get(Dataset, UUID(target_dataset_id))
                            if not ds:
                                raise ValueError(f"Target dataset {target_dataset_id} not found")
                            repo = DatasetRepository(Dataset, session)
                            max_row = await repo.get_max_row_number(UUID(target_dataset_id))
                            return ds, max_row
                    finally:
                        await engine.dispose()

                dataset, row_offset = _run_async(_get_target_dataset())
                final_dataset_name = dataset.name
                logger.info(f"[Pipeline Ingest] APPEND MODE: dataset={final_dataset_name} (ID: {dataset.id}), row_offset={row_offset}")
            except Exception as e:
                logger.error(f"[Pipeline Ingest] Target dataset lookup failed: {e}")
                raise
        else:
            # CREATE MODE — existing behavior
            final_dataset_name = dataset_name or f"{brand_name} {country} Classification Data"
            dataset_description = f"Classification data for {brand_name} in {country} from {s3_file_key}"

            try:
                async def _create_dataset():
                    engine, factory = _create_db_session()
                    try:
                        async with factory() as session:
                            repo = DatasetRepository(Dataset, session)
                            return await repo.create_or_get_dataset(
                                identifier=s3_file_key,
                                name=final_dataset_name,
                                description=dataset_description,
                                filter_options=filter_options,
                            )
                    finally:
                        await engine.dispose()

                dataset = _run_async(_create_dataset())
                logger.info(f"[Pipeline Ingest] Dataset: {dataset.identifier} (ID: {dataset.id})")
            except Exception as e:
                logger.error(f"[Pipeline Ingest] Dataset creation failed: {e}")
                raise

        # 4. Build classification prompts (stored in manifest, used by Phase 2)
        gemini_client = GeminiClient(model_name=model_name) if model_name else GeminiClient()
        classifications_to_run = gemini_client.get_classification_prompts(
            brand_name, sentiment_prompt, category_prompt, product_prompt,
        )

        # 5. Iterate S3 batches and INSERT raw rows (no Gemini, no OpenSearch)
        total_ingested = 0
        batch_count = 0
        all_brands = set()

        for standardised, info in _iterate_s3_batches_v2(s3_file_key, batch_size, column_mapping):
            batch_count += 1
            all_brands.update(info.get('brands', set()))

            start_row = info.get('start_row', 1)
            if target_dataset_id:
                start_row += row_offset

            try:
                async def _save_raw_batch(df=standardised, ds_id=dataset.id, sr=start_row):
                    engine, factory = _create_db_session()
                    try:
                        async with factory() as session:
                            repo = CommentRepository(Comment, session)
                            return await repo.create_from_dataframe_batch(
                                df, dataset_id=ds_id, session=session, start_row_number=sr,
                            )
                    finally:
                        await engine.dispose()

                saved = _run_async(_save_raw_batch())
                total_ingested += len(saved) if saved else 0
            except Exception as e:
                logger.error(f"[Pipeline Ingest] DB insert error batch {batch_count}: {e}")
                logger.error(traceback.format_exc())

            del standardised

            # Progress update
            if batch_count % 5 == 0:
                current_task.update_state(
                    state='PROGRESS',
                    meta={
                        'status': f'Ingesting batch {batch_count}',
                        'total_rows': total_rows,
                        'total_processed_rows': total_ingested,
                    },
                )

        if total_ingested == 0:
            raise Exception("No rows were ingested from the S3 file")

        # 6. Build manifest — everything Phase 2 needs
        manifest = {
            'dataset_id': str(dataset.id),
            'dataset_name': final_dataset_name,
            's3_file_key': s3_file_key,
            'brand_name': ', '.join(sorted(all_brands)) if all_brands else brand_name,
            'country': country,
            'tenant_slug': tenant_slug,
            'tenant_id': tenant_id,
            'subscription_id': subscription_id,
            'model_name': model_name,
            'classifications_to_run': {
                k: v for k, v in classifications_to_run.items()
            },
            'total_rows': total_rows,
        }

        # 7. Update job: STARTED + manifest + totals
        _run_async(_update_job_manifest(celery_task_id, manifest, total_rows, batch_count))

        logger.info(
            f"[Pipeline Ingest] Done: {total_ingested} rows ingested in {batch_count} batches. "
            f"Job {celery_task_id} ready for classification."
        )

        # 8. Try to start classification (acquire single-job lock)
        if _acquire_classification_lock(celery_task_id):
            logger.info(f"[Pipeline Ingest] Lock acquired, dispatching classify tasks")
            _dispatch_classify_tasks(celery_task_id, manifest)
        else:
            active = _get_active_job_id()
            logger.info(
                f"[Pipeline Ingest] Lock held by {active}, job {celery_task_id} queued "
                f"(will start when current job finishes)"
            )

        return {
            'status': 'INGESTED',
            'job_id': celery_task_id,
            'total_rows': total_rows,
            'total_ingested': total_ingested,
            'total_batches': batch_count,
            'dataset_id': str(dataset.id),
            'dataset_name': final_dataset_name,
            'brand_name': manifest['brand_name'],
            'country': country,
        }

    except SoftTimeLimitExceeded:
        logger.error("[Pipeline Ingest] Soft time limit exceeded")
        try:
            _run_async(_mark_job_failed(celery_task_id, "Ingest exceeded time limit"))
        except Exception:
            pass
        raise

    except Exception as e:
        logger.error(f"[Pipeline Ingest] Failed: {e}\n{traceback.format_exc()}")
        try:
            _run_async(_mark_job_failed(celery_task_id, str(e)))
        except Exception:
            pass
        raise


# ═════════════════════════════════════════════════════════════════════════════
# TASK 2: CLASSIFY ONE BATCH (Phase 2, repeatable)
# ═════════════════════════════════════════════════════════════════════════════

@celery_app.task(bind=True, name="classify_batch_pipeline", soft_time_limit=600, time_limit=660)
def classify_batch_pipeline(self, job_id: str) -> Dict[str, Any]:
    """Classify one batch of rows for a pipeline job.

    Claims CLASSIFY_BATCH_SIZE rows with NULL sentiment_classification,
    classifies them via Gemini, UPDATEs the DB, and pushes to OpenSearch.
    """
    logger.info(f"[Pipeline Classify] Starting batch for job {job_id}")

    try:
        # 1. Check cancellation
        if _is_pipeline_cancelled(job_id):
            logger.info(f"[Pipeline Classify] Job {job_id} is cancelled, exiting")
            return {'status': 'cancelled'}

        # 2. Check pause
        if _is_pipeline_paused(job_id):
            logger.info(f"[Pipeline Classify] Job {job_id} is paused, exiting")
            return {'status': 'paused'}

        # 3. Check we're the active job
        active = _get_active_job_id()
        if active != job_id:
            logger.info(f"[Pipeline Classify] Job {job_id} is not active (active={active}), exiting")
            return {'status': 'not_active'}

        # 4. Load job manifest from DB
        job = _run_async(_get_job_by_task_id(job_id))
        if not job or not job.batch_manifest:
            logger.error(f"[Pipeline Classify] No job or manifest for {job_id}")
            return {'status': 'error', 'message': 'No manifest found'}

        manifest = job.batch_manifest
        dataset_id = manifest['dataset_id']
        if isinstance(dataset_id, str):
            dataset_id = UUID(dataset_id)

        # 5. Claim rows
        rows = _run_async(_claim_unclassified_rows(dataset_id, CLASSIFY_BATCH_SIZE))
        if not rows:
            logger.info(f"[Pipeline Classify] No unclassified rows for job {job_id}")
            return {'status': 'no_rows'}

        logger.info(f"[Pipeline Classify] Claimed {len(rows)} rows for job {job_id}")

        # 6. Build DataFrame for Gemini
        df = pd.DataFrame(rows)

        # 7. Build classification prompts
        classifications_to_run = manifest.get('classifications_to_run', {})
        model_name = manifest.get('model_name')
        gemini_client = GeminiClient(model_name=model_name) if model_name else GeminiClient()

        # Rebuild prompts from manifest — classifications_to_run already has the prompts
        # but GeminiClient.classify_dataframe expects the format from get_classification_prompts
        cancel_check = lambda: _is_pipeline_cancelled(job_id) or _is_pipeline_paused(job_id)

        # 8. Classify with rate-limit retry
        results_df = None
        usage_collector = []
        for retry in range(config.RATE_LIMIT_MAX_RETRIES):
            usage_collector = []  # Reset on each attempt to avoid double-counting
            try:
                results_df = gemini_client.classify_dataframe(
                    df=df,
                    classifications=classifications_to_run,
                    is_cancelled=cancel_check,
                    dataset_name=manifest.get('dataset_name'),
                    usage_collector=usage_collector,
                )
                break
            except ClassificationCancelledError:
                if _is_pipeline_paused(job_id):
                    logger.info(f"[Pipeline Classify] Paused during Gemini call for job {job_id}")
                    return {'status': 'paused'}
                logger.info(f"[Pipeline Classify] Cancelled during Gemini call for job {job_id}")
                return {'status': 'cancelled'}
            except Exception as e:
                if is_rate_limit_error(e) and retry < config.RATE_LIMIT_MAX_RETRIES - 1:
                    cooldown = config.RATE_LIMIT_COOLDOWN_SECONDS
                    logger.warning(
                        f"[Pipeline Classify] Rate limit (attempt {retry + 1}), "
                        f"cooldown {cooldown}s"
                    )
                    time.sleep(cooldown)
                    continue
                else:
                    logger.error(f"[Pipeline Classify] Gemini error: {e}")
                    logger.error(traceback.format_exc())
                    return {'status': 'error', 'message': str(e)}

        if results_df is None:
            return {'status': 'error', 'message': 'Classification returned no results'}

        # 9. Merge classification results back with IDs
        # results_df has uid + classification columns; we need the original row IDs
        results_df['id'] = df['id']

        # 10. UPDATE rows in DB
        updated = _run_async(_update_classified_rows(results_df, dataset_id))
        logger.info(f"[Pipeline Classify] Updated {updated} rows for job {job_id}")

        # 10b. Aggregate and save token usage for this batch
        batch_token_usage = None
        if usage_collector:
            from core.services.litellm_client import aggregate_usage
            batch_token_usage = aggregate_usage(usage_collector)
            logger.info(
                f"[Pipeline Classify] Token usage for job {job_id}: "
                f"input={batch_token_usage['input_tokens']}, "
                f"output={batch_token_usage['output_tokens']}, "
                f"total={batch_token_usage['total_tokens']}"
            )

        # 10c. Update job progress with token usage
        try:
            _run_async(_update_job_progress(
                job_id, updated, job.completed_batches or 0,
                manifest.get('total_rows', 0),
                token_usage=batch_token_usage,
            ))
        except Exception:
            pass

        # 11. Push to OpenSearch
        try:
            dataset_name = manifest.get('dataset_name', '')
            tenant_slug = manifest.get('tenant_slug', '')

            # Build comment dicts for OpenSearch from results.
            # classify_dataframe stores classification values as JSON strings
            # (via json.dumps), but transform_comment_for_indexing expects dicts.
            # Parse them back so OpenSearch gets proper denormalized fields.
            _json_cols = ('sentiment_classification', 'category_classification',
                          'product_classification', 'chunk')
            os_data = []
            for _, row in results_df.iterrows():
                comment_dict = row.to_dict()
                for jcol in _json_cols:
                    val = comment_dict.get(jcol)
                    if isinstance(val, str):
                        try:
                            comment_dict[jcol] = json.loads(val)
                        except (json.JSONDecodeError, TypeError):
                            pass
                # Merge original row data
                orig_idx = df.index[df['id'] == row['id']]
                if len(orig_idx) > 0:
                    orig = df.loc[orig_idx[0]]
                    for k, v in orig.items():
                        if k not in comment_dict or comment_dict[k] is None:
                            comment_dict[k] = v
                # Add dataset_id so OpenSearch doc has it
                comment_dict['dataset_id'] = str(dataset_id)
                os_data.append(comment_dict)

            _push_to_opensearch(os_data, dataset_name, tenant_slug)
        except Exception as e:
            logger.warning(f"[Pipeline Classify] OpenSearch push error: {e}")

        # 12. Update job progress atomically
        #     Use file's total_rows (not full dataset count) so progress reflects this job only
        try:
            file_total = manifest.get('total_rows', 0)
            classified_count = _run_async(_count_classified_rows(dataset_id))
            # In append mode, classified_count includes previously classified rows;
            # cap processed_rows at this file's total so progress doesn't exceed 100%
            processed_for_job = min(classified_count, file_total) if file_total > 0 else classified_count
            _run_async(_update_job_progress(
                job_id,
                processed_rows=processed_for_job,
                completed_batches=(job.completed_batches or 0) + 1,
                total_rows=file_total,
            ))
        except Exception as e:
            logger.warning(f"[Pipeline Classify] Progress update error: {e}")

        return {
            'status': 'success',
            'rows_classified': updated,
        }

    except SoftTimeLimitExceeded:
        logger.error(f"[Pipeline Classify] Soft time limit for job {job_id}")
        return {'status': 'timeout'}

    except Exception as e:
        logger.error(f"[Pipeline Classify] Unexpected error: {e}\n{traceback.format_exc()}")
        return {'status': 'error', 'message': str(e)}


# ═════════════════════════════════════════════════════════════════════════════
# TASK 3: MONITOR (self-rescheduling watchdog)
# ═════════════════════════════════════════════════════════════════════════════

@celery_app.task(bind=True, name="monitor_classification_pipeline")
def monitor_classification_pipeline(self, job_id: str) -> Dict[str, Any]:
    """Monitor a pipeline job.  Self-reschedules every MONITOR_INTERVAL seconds.

    Responsibilities:
    - Detect completion → mark SUCCESS, release lock, start next job
    - Detect cancellation → mark REVOKED, release lock
    - Detect pause → release lock, stop monitoring
    - Detect stalls → re-dispatch classify tasks
    - Refresh the single-job lock TTL
    """
    logger.debug(f"[Pipeline Monitor] Checking job {job_id}")

    try:
        # 1. Cancellation check
        if _is_pipeline_cancelled(job_id):
            logger.info(f"[Pipeline Monitor] Job {job_id} cancelled")
            try:
                _run_async(_mark_job_revoked(job_id, "Cancelled by user"))
            except Exception:
                pass
            _release_classification_lock(job_id)
            _start_next_queued_job()
            return {'status': 'cancelled'}

        # 2. Pause check
        if _is_pipeline_paused(job_id):
            logger.info(f"[Pipeline Monitor] Job {job_id} paused, releasing lock")
            _release_classification_lock(job_id)
            _start_next_queued_job()
            return {'status': 'paused'}

        # 3. Load job from DB
        job = _run_async(_get_job_by_task_id(job_id))
        if not job or not job.batch_manifest:
            logger.warning(f"[Pipeline Monitor] No job found for {job_id}")
            _release_classification_lock(job_id)
            return {'status': 'not_found'}

        # Job already completed/failed/revoked — don't keep monitoring
        if job.status in (JobStatus.SUCCESS.value, JobStatus.FAILURE.value, JobStatus.REVOKED.value):
            logger.info(f"[Pipeline Monitor] Job {job_id} already in terminal state: {job.status}")
            _release_classification_lock(job_id)
            _start_next_queued_job()
            return {'status': job.status}

        manifest = job.batch_manifest
        dataset_id = manifest['dataset_id']
        if isinstance(dataset_id, str):
            dataset_id = UUID(dataset_id)

        # 4. Count remaining unclassified rows
        remaining = _run_async(_count_unclassified_rows(dataset_id))
        classified = _run_async(_count_classified_rows(dataset_id))
        total_rows = manifest.get('total_rows', 0)

        logger.info(
            f"[Pipeline Monitor] Job {job_id}: {classified} classified, "
            f"{remaining} remaining, {total_rows} total"
        )

        # 5. Completion check
        if remaining == 0:
            logger.info(f"[Pipeline Monitor] Job {job_id} complete!")

            # Validation summary
            validation_summary = None
            try:
                validation_summary = _run_async(_get_validation_summary(dataset_id))
            except Exception as e:
                logger.warning(f"[Pipeline Monitor] Validation summary error: {e}")

            results = {
                'status': 'SUCCESS',
                'total_rows': total_rows or classified,
                'total_rows_classified': classified,
                'total_processed_rows': classified,
                'total_saved_comments': classified,
                'total_dataset_rows': classified,  # Actual total in dataset (may be higher in append mode)
                'batches_processed': job.completed_batches or 0,
                'brand_name': manifest.get('brand_name'),
                'country': manifest.get('country'),
                's3_file_key': manifest.get('s3_file_key'),
                'validation_summary': validation_summary,
                'token_usage': job.token_usage,
            }

            try:
                _run_async(_mark_job_completed(job_id, results))
            except Exception as e:
                logger.error(f"[Pipeline Monitor] Failed to mark completed: {e}")

            # Publish token deduction event to Redis Stream
            try:
                token_usage = job.token_usage or {}
                if token_usage.get('input_tokens') or token_usage.get('output_tokens'):
                    r = _get_redis_client()
                    r.xadd("classification:token_deduction", {
                        "job_id": job_id,
                        "tenant_slug": manifest.get("tenant_slug", ""),
                        "tenant_id": manifest.get("tenant_id", ""),
                        "subscription_id": manifest.get("subscription_id", ""),
                        "input_tokens": str(token_usage.get("input_tokens", 0)),
                        "output_tokens": str(token_usage.get("output_tokens", 0)),
                        "total_tokens": str(token_usage.get("total_tokens", 0)),
                    }, maxlen=1000)
                    logger.info(
                        f"[Pipeline Monitor] Published token deduction event for job {job_id}: "
                        f"input={token_usage.get('input_tokens', 0)}, "
                        f"output={token_usage.get('output_tokens', 0)}"
                    )
            except Exception as e:
                logger.error(f"[Pipeline Monitor] Failed to publish token deduction event: {e}")

            _release_classification_lock(job_id)
            _start_next_queued_job()
            return {'status': 'completed', 'classified': classified}

        # 6. Update progress
        try:
            _run_async(_update_job_progress(job_id, classified, job.completed_batches or 0, total_rows))
        except Exception:
            pass

        # 7. Refresh lock TTL
        _refresh_classification_lock(job_id)

        # 8. Stall detection: compare with last known processed count
        # Use Redis to track consecutive zero-progress checks
        r = _get_redis_client()
        stall_key = f"pipeline_stall:{job_id}"
        last_classified_key = f"pipeline_last_classified:{job_id}"

        last_classified = r.get(last_classified_key)
        last_classified = int(last_classified) if last_classified else 0

        if classified == last_classified:
            stall_count = r.incr(stall_key)
            r.expire(stall_key, 300)  # expire after 5 min
        else:
            r.set(last_classified_key, str(classified), ex=600)
            r.delete(stall_key)
            stall_count = 0

        if stall_count >= STALL_THRESHOLD:
            # Track how many times we've re-dispatched due to stalls
            redispatch_key = f"pipeline_redispatch_count:{job_id}"
            redispatch_count = int(r.get(redispatch_key) or 0) + 1
            r.set(redispatch_key, str(redispatch_count), ex=7200)  # 2h expiry

            if redispatch_count > MAX_STALL_REDISPATCHES:
                logger.error(
                    f"[Pipeline Monitor] Job {job_id} permanently stalled after "
                    f"{redispatch_count} re-dispatches. Marking as FAILURE."
                )
                r.delete(stall_key)
                r.delete(redispatch_key)
                r.delete(last_classified_key)
                stall_error = (
                    f"Job stalled: no progress after {redispatch_count} re-dispatch attempts "
                    f"({classified}/{total_rows or classified} rows classified). "
                    f"You can re-dispatch to continue classifying the remaining rows."
                )
                try:
                    # Save partial results so the UI shows classified count
                    async def _fail_with_partial_results():
                        engine, factory = _create_db_session()
                        try:
                            async with factory() as session:
                                repo = ClassificationJobRepository(ClassificationJob, session)
                                j = await repo.find_by_celery_task_id(job_id)
                                if j:
                                    j.results = {
                                        'status': 'PARTIAL',
                                        'total_rows': total_rows or classified,
                                        'total_rows_classified': classified,
                                        'total_processed_rows': classified,
                                    }
                                    j.mark_failed(stall_error)
                                    await session.commit()
                        finally:
                            await engine.dispose()
                    _run_async(_fail_with_partial_results())
                except Exception:
                    # Fallback: at least mark as failed
                    try:
                        _run_async(_mark_job_failed(job_id, stall_error))
                    except Exception:
                        pass
                _release_classification_lock(job_id)
                _start_next_queued_job()
                return {'status': 'failed', 'reason': 'permanently_stalled'}

            logger.warning(
                f"[Pipeline Monitor] Stall detected for job {job_id} "
                f"({stall_count} consecutive checks, re-dispatch #{redispatch_count}/{MAX_STALL_REDISPATCHES}). Re-dispatching."
            )
            r.delete(stall_key)
            _dispatch_classify_tasks(job_id, manifest)

        # 9. Reschedule self
        monitor_classification_pipeline.apply_async(
            kwargs={'job_id': job_id},
            countdown=MONITOR_INTERVAL,
        )

        return {'status': 'monitoring', 'remaining': remaining, 'classified': classified}

    except Exception as e:
        logger.error(f"[Pipeline Monitor] Error: {e}\n{traceback.format_exc()}")
        # Still reschedule — monitor should be resilient
        try:
            monitor_classification_pipeline.apply_async(
                kwargs={'job_id': job_id},
                countdown=MONITOR_INTERVAL,
            )
        except Exception:
            pass
        return {'status': 'error', 'message': str(e)}


# ═════════════════════════════════════════════════════════════════════════════
# TASK 4: ORPHAN QUEUE CHECK (periodic self-rescheduling watchdog)
# ═════════════════════════════════════════════════════════════════════════════

@celery_app.task(bind=True, name="check_orphaned_jobs")
def check_orphaned_jobs(self) -> Dict[str, Any]:
    """Periodic check for orphaned queued jobs that have no active monitor.

    Handles the case where:
    - The lock expired naturally (TTL) but no one called _start_next_queued_job
    - A worker crashed between releasing a lock and starting the next job
    - ECS restart left jobs in STARTED state with no monitor running

    Self-reschedules every ORPHAN_CHECK_INTERVAL seconds.
    """
    try:
        active = _get_active_job_id()

        if active:
            # Lock is held — verify the holder is still being monitored
            # by checking if the lock TTL is being refreshed (not stale)
            r = _get_redis_client()
            ttl = r.ttl(REDIS_KEY_ACTIVE_JOB)
            if ttl >= 0 and ttl < LOCK_TTL // 3:
                # Lock TTL is low — monitor might be dead.
                # _acquire_classification_lock will handle stale lock detection,
                # but only if someone calls it. Force a check:
                logger.warning(
                    f"[Orphan Check] Active lock for {active} has low TTL ({ttl}s). "
                    f"Checking if job is stale..."
                )
                holder_job = _sync_get_job_status(active)
                TERMINAL = {JobStatus.SUCCESS.value, JobStatus.FAILURE.value, JobStatus.REVOKED.value}
                if holder_job is None or holder_job.get('status') in TERMINAL:
                    logger.warning(f"[Orphan Check] Stale lock for {active} — releasing")
                    r.delete(REDIS_KEY_ACTIVE_JOB)
                    _start_next_queued_job()
            else:
                logger.debug(f"[Orphan Check] Lock held by {active}, TTL={ttl}s — OK")
        else:
            # No lock held — check if there are queued jobs waiting
            _start_next_queued_job()

    except Exception as e:
        logger.error(f"[Orphan Check] Error: {e}")
        import traceback
        traceback.print_exc()

    # Self-reschedule — use Redis NX to ensure only one chain runs globally
    try:
        r = _get_redis_client()
        acquired = r.set(
            "orphan_checker_scheduled", "1",
            ex=ORPHAN_CHECK_INTERVAL, nx=True,
        )
        if acquired:
            check_orphaned_jobs.apply_async(countdown=ORPHAN_CHECK_INTERVAL)
        else:
            logger.debug("[Orphan Check] Another checker chain is already scheduled — skipping")
    except Exception:
        pass

    return {'status': 'checked'}
