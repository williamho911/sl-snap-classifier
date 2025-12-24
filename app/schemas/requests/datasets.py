from typing import Optional, List, Union
from datetime import datetime
from pydantic import BaseModel, Field, field_validator


class FilterContext(BaseModel):
    """Filter context for dataset queries."""
    dataset: str = ""
    timeRange: str = "all-time"
    startDate: Optional[Union[datetime, str]] = None
    endDate: Optional[Union[datetime, str]] = None
    sentiments: Optional[List[str]] = None
    categories: Optional[List[str]] = None
    products: Optional[List[str]] = None
    brands: Optional[List[str]] = None
    datasets: Optional[List[str]] = None
    responseFormat: str = "markdown"
    maxSpamScore: Optional[float] = None

    @field_validator('startDate', 'endDate', mode='before')
    @classmethod
    def parse_date(cls, v):
        """Parse date from various formats."""
        if v is None:
            return None
        if isinstance(v, datetime):
            return v
        if isinstance(v, str):
            try:
                # Try ISO format with time
                if 'T' in v:
                    return datetime.fromisoformat(v.replace('Z', '+00:00'))
                # Try date only format
                return datetime.strptime(v, '%Y-%m-%d')
            except (ValueError, TypeError):
                return None
        return None


class DatasetChartsRequest(BaseModel):
    """Request for generating dataset charts."""
    dataset: str = ""
    filters: Optional[FilterContext] = None
