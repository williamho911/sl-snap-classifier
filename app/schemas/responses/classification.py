from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class CategoryClassification(BaseModel):
    category: str = Field(..., description="Classified category")
    confidence: Optional[float] = Field(None, description="Confidence score")


class SentimentClassification(BaseModel):
    sentiment: str = Field(..., description="Sentiment classification")
    confidence: Optional[float] = Field(None, description="Confidence score")


class ProductClassification(BaseModel):
    product: str = Field(..., description="Product classification")
    confidence: Optional[float] = Field(None, description="Confidence score")


class ClassificationResult(BaseModel):
    original_text: str = Field(..., description="Original text that was classified")
    category: CategoryClassification = Field(..., description="Category classification result")
    sentiment: SentimentClassification = Field(..., description="Sentiment classification result")
    product: ProductClassification = Field(..., description="Product classification result")
    processing_time_ms: Optional[float] = Field(None, description="Processing time in milliseconds")


class BulkClassificationResponse(BaseModel):
    results: List[ClassificationResult] = Field(..., description="Classification results")
    total_processed: int = Field(..., description="Total number of items processed")
    total_time_ms: float = Field(..., description="Total processing time in milliseconds")
    success_rate: float = Field(..., description="Success rate percentage")