from fastapi import APIRouter

from .ama import ama_router as ama_base_router

ama_router = APIRouter()
ama_router.include_router(
    ama_base_router,
    tags=["AMA"],
)

__all__ = ["ama_router"]