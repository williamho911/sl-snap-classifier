from celery import Celery

from core.config import config

celery_app = Celery(
    "worker",
    backend=config.celery_backend_url,
    broker=config.celery_broker_url,
)

celery_app.conf.task_routes = {
    "worker.celery_worker.test_celery": "test-queue",
    "classify_s3_file": "classification-queue"
}
celery_app.conf.update(
    task_track_started=True,
    task_default_queue='classification-queue',
    task_default_exchange='classification-queue',
    task_default_exchange_type='direct',
    task_default_routing_key='classification-queue',
)

# Import tasks to register them
from worker.tasks import classification
