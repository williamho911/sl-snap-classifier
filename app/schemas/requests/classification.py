from typing import List, Optional
from pydantic import BaseModel, Field


class ClassificationRequest(BaseModel):
    verbatim_en: str = Field(..., description="English verbatim text to classify")
    verbatim_cn: Optional[str] = Field(None, description="Chinese verbatim text")
    context: Optional[str] = Field(None, description="Additional context information")


class BulkClassificationRequest(BaseModel):
    data: List[ClassificationRequest] = Field(..., description="List of texts to classify")