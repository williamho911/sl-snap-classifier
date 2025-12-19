from celery import Celery

from core.config import config

celery_app = Celery(
    "worker",
    backend=config.celery_backend_url,
    broker=config.celery_broker_url,
)

celery_app.conf.task_routes = {
    "worker.celery_worker.test_celery": "test-queue",
    "classify_s3_file": "classification-queue",
    "process_rag_with_celery": "ama-queue",
    "worker.tasks.ama.process_rag_with_celery": "ama-queue",
    "worker.tasks.ama.process_single_chunk_parallel": "ama-queue",
    "worker.tasks.ama.combine_chunk_results": "ama-queue"
}
celery_app.conf.update(
    task_track_started=True,
    task_default_queue='classification-queue',
    task_default_exchange='classification-queue',
    task_default_exchange_type='direct',
    task_default_routing_key='classification-queue',
)

# Configure Redis TLS settings for production
if config.redis_tls_enabled:
    celery_app.conf.update(
        redis_retry_on_timeout=True,
        redis_socket_timeout=10,
        redis_socket_connect_timeout=10,
        broker_connection_retry_on_startup=True,
        broker_transport_options={
            'ssl_cert_reqs': None,
            'ssl_check_hostname': False,
            'ssl_ca_certs': None,
        },
        result_backend_transport_options={
            'ssl_cert_reqs': None,
            'ssl_check_hostname': False,
            'ssl_ca_certs': None,
        }
    )

# Import tasks to register them
from worker.tasks import classification, ama

# Explicitly import specific tasks to ensure registration
from worker.tasks.ama import process_rag_with_celery, process_single_chunk_parallel, combine_chunk_results
