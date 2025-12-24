from typing import List, Optional
from pydantic import BaseModel, Field


class FilterOptions(BaseModel):
    """Available filter options for a dataset."""
    sentiments: List[str] = Field(default_factory=list, description="Available sentiment classifications")
    categories: List[str] = Field(default_factory=list, description="Available category classifications")
    products: List[str] = Field(default_factory=list, description="Available product classifications")
    brands: List[str] = Field(default_factory=list, description="Available brand names")
    datasets: List[str] = Field(default_factory=list, description="Available dataset identifiers")


class ChartData(BaseModel):
    """Chart data with labels, values, colors, and total."""
    labels: List[str] = Field(default_factory=list, description="Chart labels with percentages")
    data: List[int] = Field(default_factory=list, description="Chart data values")
    colors: List[str] = Field(default_factory=list, description="Chart colors")
    total: int = Field(default=0, description="Total count")


class DatasetChartsResponse(BaseModel):
    """Response for dataset charts."""
    success: bool = Field(default=True, description="Success status")
    sentiment_distribution: ChartData = Field(description="Sentiment distribution chart data")
    top_categories: ChartData = Field(description="Top categories chart data")
    top_products: ChartData = Field(description="Top products chart data")
    total_rows: int = Field(default=0, description="Total number of rows processed")
    error: Optional[str] = Field(default=None, description="Error message if any")
