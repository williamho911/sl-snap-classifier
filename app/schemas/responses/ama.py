from typing import Any, Dict, Optional
from pydantic import BaseModel


class AmaResponse(BaseModel):
    """
    AMA response schema - mirrors the response from cmrs-poc
    """
    query_id: str
    task_id: str
    status: str
    message: str
    stream_url: str
    model: str
    answer_style: str
    filters: Dict[str, Any]