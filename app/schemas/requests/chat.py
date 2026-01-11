"""
Request schemas for Chat API endpoints.
"""

from typing import Any, Dict, Optional
from pydantic import BaseModel, Field


class UpdateChatTitleRequest(BaseModel):
    """Request to update a chat's title."""
    title: str = Field(..., min_length=1, max_length=500, description="New title for the chat")
