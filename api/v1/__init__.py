from fastapi import APIRouter

from .monitoring import monitoring_router
from .tasks import tasks_router
from .users import users_router
from .classification import classification_router
from .ama import ama_router
from .datasets import datasets_router
from .column_mapping import column_mapping_router
from .chats import chat_router

v1_router = APIRouter()
v1_router.include_router(monitoring_router, prefix="/monitoring")
v1_router.include_router(tasks_router, prefix="/tasks")
v1_router.include_router(users_router, prefix="/users")
v1_router.include_router(classification_router, prefix="/classification")
v1_router.include_router(ama_router, prefix="/ama")
v1_router.include_router(datasets_router, prefix="/datasets")
v1_router.include_router(column_mapping_router, prefix="/column-mapping")
v1_router.include_router(chat_router, prefix="/chats")
