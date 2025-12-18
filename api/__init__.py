from fastapi import APIRouter

from .v1 import v1_router

router = APIRouter()
router.include_router(v1_router, prefix="/classifier/v1")


__all__ = ["router"]
