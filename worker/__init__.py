import os
import faulthandler
import sys

# Enable faulthandler to print Python traceback on SIGSEGV/SIGBUS/SIGFPE.
# This writes to stderr which supervisord captures.
faulthandler.enable(file=sys.stderr, all_threads=True)

from celery import Celery

from core.config import config

# Validate LLM providers are configured at worker startup
config.validate_llm_providers()

celery_app = Celery(
    "worker",
    backend=config.celery_backend_url,
    broker=config.celery_broker_url,
)

# =============================================================================
# TASK ROUTING
# =============================================================================
celery_app.conf.task_routes = {
    "worker.celery_worker.test_celery": "test-queue",
    "classify_s3_file": "classification-queue",
    "process_rag_with_celery": "ama-queue",
    "worker.tasks.ama.process_rag_with_celery": "ama-queue",
    "worker.tasks.ama.process_single_chunk_parallel": "ama-queue",
    "worker.tasks.ama.combine_chunk_results": "ama-queue",
    "process_analytics_with_celery": "ama-queue",
    "worker.tasks.analytics.process_analytics_with_celery": "ama-queue",
    "process_ama_agent": "ama-queue",
    "worker.tasks.ama_agent.process_ama_agent": "ama-queue",
    "poll_batch_classification": "classification-queue",
    "worker.tasks.classification.poll_batch_classification": "classification-queue",
    "ingest_s3_file_pipeline": "classification-queue",
    "classify_batch_pipeline": "classification-queue",
    "monitor_classification_pipeline": "classification-queue",
    "check_orphaned_jobs": "classification-queue",
}

# =============================================================================
# CORE SETTINGS
# =============================================================================
celery_app.conf.update(
    # Task tracking
    task_track_started=True,

    # Default queue settings
    task_default_queue='classification-queue',
    task_default_exchange='classification-queue',
    task_default_exchange_type='direct',
    task_default_routing_key='classification-queue',

    # Serialization - use JSON for security (avoid pickle)
    task_serializer='json',
    result_serializer='json',
    accept_content=['json'],

    # Timezone
    timezone='UTC',
    enable_utc=True,
)

# =============================================================================
# RELIABILITY & FAULT TOLERANCE (Critical for Production)
# =============================================================================
celery_app.conf.update(
    # Acknowledge task AFTER it completes (prevents task loss on worker crash)
    task_acks_late=True,

    # Reject and requeue task if worker is killed unexpectedly
    task_reject_on_worker_lost=True,

    # Retry connecting to broker on startup
    broker_connection_retry_on_startup=True,

    # Broker connection retry settings
    broker_connection_retry=True,
    broker_connection_max_retries=10,

    # Visibility timeout: how long a task is invisible after being picked up
    # Must be longer than your longest task but not so long that dead-worker
    # tasks are stuck for hours.  Tasks have a hard time limit of 2h, so 2.5h
    # gives enough headroom while recovering faster from crashes.
    broker_transport_options={
        'visibility_timeout': 9000,  # 2.5 hours in seconds
    },
)

# =============================================================================
# TIME LIMITS (Prevent runaway tasks)
# =============================================================================
celery_app.conf.update(
    # Hard time limit - task is killed after this (2 hours)
    task_time_limit=7200,

    # Soft time limit - raises SoftTimeLimitExceeded exception (1 hour 50 mins)
    # Gives task time to cleanup before hard kill
    task_soft_time_limit=6600,
)

# =============================================================================
# RETRY SETTINGS
# =============================================================================
celery_app.conf.update(
    # Default retry delay (60 seconds)
    task_default_retry_delay=60,

    # Max retries for failed tasks
    task_max_retries=3,

    # Exponential backoff for retries
    task_retry_backoff=True,
    task_retry_backoff_max=600,  # Max 10 minutes between retries
    task_retry_jitter=True,  # Add randomness to prevent thundering herd
)

# =============================================================================
# WORKER SETTINGS
# =============================================================================
celery_app.conf.update(
    # Prefetch multiplier: 1 for long-running tasks (classification)
    # This means each worker only reserves 1 task at a time
    worker_prefetch_multiplier=1,

    # Use 'threads' pool to avoid Bad file descriptor errors with LiteLLM/httpx
    # fork() doesn't work well with HTTP connections and threaded native libraries
    worker_pool='threads',

    # Disable task result for tasks that don't need it (saves memory/redis space)
    # task_ignore_result=False,  # We need results for job status tracking

    # Maximum tasks a worker can execute before being replaced (prevents memory leaks)
    worker_max_tasks_per_child=100,

    # Maximum memory per child before being replaced (500MB)
    worker_max_memory_per_child=512000,  # in KB

    # Disable rate limits by default (enable per-task if needed)
    worker_disable_rate_limits=True,

    # Send task-related events for monitoring (Flower, etc.)
    worker_send_task_events=True,
    task_send_sent_event=True,
)

# =============================================================================
# RESULT BACKEND SETTINGS
# =============================================================================
celery_app.conf.update(
    # Result expiration (24 hours) - clean up old results
    result_expires=86400,

    # Store extended task metadata (useful for debugging)
    result_extended=True,

    # Compression for results (saves Redis memory)
    result_compression='gzip',
)

# =============================================================================
# ERROR HANDLING & MONITORING
# =============================================================================
celery_app.conf.update(
    # Store errors even if task_ignore_result is True
    task_store_errors_even_if_ignored=True,

    # Include traceback in results
    task_eager_propagates=True,
)

# =============================================================================
# REDIS TLS SETTINGS (for AWS ElastiCache, etc.)
# =============================================================================
if config.redis_tls_enabled:
    # Use keyword args for SSL configuration (consistent with redis_backend.py, redis_stream_manager.py)
    # kombu/redis transport expects these options, not an ssl.SSLContext object
    celery_app.conf.update(
        redis_retry_on_timeout=True,
        redis_socket_timeout=30,
        redis_socket_connect_timeout=30,
        broker_transport_options={
            'visibility_timeout': 10800,
            'ssl_cert_reqs': None,  # Don't verify SSL certs for AWS ElastiCache
            'ssl_check_hostname': False,
            'ssl_ca_certs': None,
        },
        result_backend_transport_options={
            'ssl_cert_reqs': None,
            'ssl_check_hostname': False,
            'ssl_ca_certs': None,
        }
    )

# =============================================================================
# ENVIRONMENT-SPECIFIC OVERRIDES
# =============================================================================
if os.getenv('ENV', 'development') == 'production':
    celery_app.conf.update(
        # In production, be more aggressive with retries
        broker_connection_max_retries=None,  # Retry forever

        # Longer timeouts for production Redis (ElastiCache)
        redis_socket_timeout=60,
        redis_socket_connect_timeout=60,
    )

# Import tasks to register them
from worker.tasks import classification, ama, analytics, ama_agent

# Explicitly import specific tasks to ensure registration.
# NOTE: process_rag_with_celery and process_analytics_with_celery are kept for
# backwards compatibility (existing queued tasks / Celery beat schedules) but are
# no longer called from the API.  All new /ask traffic is routed through
# process_ama_agent, which supersedes both old tasks.  These can be removed once
# all in-flight tasks have drained and no external callers remain.
from worker.tasks.ama import process_rag_with_celery, process_single_chunk_parallel, combine_chunk_results  # noqa: F401 — legacy
from worker.tasks.analytics import process_analytics_with_celery  # noqa: F401 — legacy
from worker.tasks.ama_agent import process_ama_agent
from worker.tasks.classification import poll_batch_classification  # noqa: F401 — batch API polling
from worker.tasks.classification_pipeline import (  # noqa: F401 — resilient pipeline
    ingest_s3_file_pipeline,
    classify_batch_pipeline,
    monitor_classification_pipeline,
    check_orphaned_jobs,
)


# =============================================================================
# WORKER STARTUP HOOK — Recover stale tasks & resume pipeline monitors
# =============================================================================
from celery.signals import worker_ready

@worker_ready.connect
def _recover_stale_tasks_on_startup(sender=None, **kwargs):
    """Recover unacked tasks from dead workers on startup.

    When a worker dies while holding tasks (acks_late=True), those tasks sit
    in Redis 'unacked' hash until visibility_timeout (3h) expires. This hook
    force-requeues them immediately so new workers can pick them up.
    """
    import logging
    logger = logging.getLogger(__name__)

    try:
        import json
        import redis as redis_lib
        r = redis_lib.Redis.from_url(config.celery_broker_url)

        # Acquire an exclusive lock so only one worker performs recovery.
        # Without this, concurrent workers during rolling deploys would each
        # lpush the same tasks, causing duplicate execution.
        lock_acquired = r.set("startup_recovery_lock", "1", ex=60, nx=True)
        if not lock_acquired:
            logger.info("[Startup Recovery] Another worker is already handling recovery — skipping")
            return

        unacked_count = r.hlen('unacked')
        if unacked_count > 0:
            logger.warning(
                f"[Startup Recovery] Found {unacked_count} unacked tasks from dead workers — requeuing..."
            )
            requeued = 0
            for delivery_tag in r.hkeys('unacked'):
                raw = r.hget('unacked', delivery_tag)
                if not raw:
                    continue
                task_data = json.loads(raw)
                # task_data is [message_dict, exchange, routing_key]
                if isinstance(task_data, list) and len(task_data) >= 3:
                    message = task_data[0]  # Full message dict with body/headers/properties
                    queue_name = task_data[2] or 'classification-queue'
                    # Re-publish the original message back to the queue
                    r.lpush(queue_name, json.dumps(message))
                    requeued += 1
                    task_name = message.get('headers', {}).get('task', '?') if isinstance(message, dict) else '?'
                    logger.info(f"[Startup Recovery] Requeued task: {task_name} -> {queue_name}")

            # Clear the unacked state
            r.delete('unacked')
            r.delete('unacked_index')
            logger.info(f"[Startup Recovery] Requeued {requeued}/{unacked_count} stale tasks")
        else:
            logger.info("[Startup Recovery] No stale unacked tasks found")
    except Exception as e:
        logger.error(f"[Startup Recovery] Error recovering stale tasks: {e}")
        import traceback
        traceback.print_exc()


@worker_ready.connect
def _resume_pipeline_monitors_on_startup(sender=None, **kwargs):
    """After worker restarts, check for in-progress pipeline jobs and restart monitors.

    Without this, a worker restart kills all scheduled monitor tasks, leaving
    in-progress jobs orphaned until manual intervention.
    """
    import logging
    logger = logging.getLogger(__name__)
    logger.info("[Pipeline Startup] Checking for in-progress pipeline jobs to resume...")

    try:
        from worker.tasks.classification_pipeline import (
            _run_async, _get_active_job_id, _start_next_queued_job,
            _acquire_classification_lock, _dispatch_classify_tasks,
        )

        active_job_id = _get_active_job_id()
        if active_job_id:
            # There's a lock holder — restart its monitor
            from worker.tasks.classification_pipeline import _get_job_by_task_id
            job = _run_async(_get_job_by_task_id(active_job_id))
            if job and job.batch_manifest:
                logger.info(
                    f"[Pipeline Startup] Resuming monitor for active job {active_job_id} "
                    f"(dataset={job.batch_manifest.get('dataset_name')})"
                )
                monitor_classification_pipeline.apply_async(
                    kwargs={'job_id': active_job_id},
                    countdown=5,
                )
            else:
                # Lock points to a job with no manifest — stale, let acquire handle it
                logger.info(f"[Pipeline Startup] Active lock for {active_job_id} but no manifest, trying next job")
                _start_next_queued_job()
        else:
            # No lock — check if there's a queued job to start
            _start_next_queued_job()
    except Exception as e:
        logger.error(f"[Pipeline Startup] Error resuming monitors: {e}")
        import traceback
        traceback.print_exc()

    # Start the periodic orphan job checker — use Redis NX so only one chain
    # runs globally, regardless of how many workers start up.
    try:
        import redis as redis_lib
        r = redis_lib.Redis.from_url(config.celery_broker_url)
        acquired = r.set("orphan_checker_scheduled", "1", ex=300, nx=True)
        if acquired:
            check_orphaned_jobs.apply_async(countdown=30)
            logger.info("[Pipeline Startup] Orphan job checker scheduled")
        else:
            logger.info("[Pipeline Startup] Orphan job checker already running — skipping")
    except Exception as e:
        logger.error(f"[Pipeline Startup] Failed to schedule orphan checker: {e}")
