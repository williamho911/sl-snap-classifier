from fastapi import APIRouter
from .datasets import datasets_router as datasets_base_router

datasets_router = APIRouter()
datasets_router.include_router(datasets_base_router, tags=["Datasets"])

__all__ = ["datasets_router"]
