from fastapi import APIRouter

from .classification import classification_router as classification_base_router
from .classification_pipeline import classification_pipeline_router

classification_router = APIRouter()
classification_router.include_router(
    classification_base_router,
    tags=["Classification"],
)
classification_router.include_router(
    classification_pipeline_router,
    tags=["Classification Pipeline"],
)

__all__ = ["classification_router"]