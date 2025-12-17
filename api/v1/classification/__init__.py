from fastapi import APIRouter

from .classification import classification_router as classification_base_router

classification_router = APIRouter()
classification_router.include_router(
    classification_base_router,
    tags=["Classification"],
)

__all__ = ["classification_router"]