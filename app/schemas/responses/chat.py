"""
Response schemas for Chat API endpoints.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class ChatMessageResponse(BaseModel):
    """Response schema for a single chat message."""
    id: str
    role: str
    content: str
    thinking: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    sequence: int
    created_at: Optional[str] = None


class ChatResponse(BaseModel):
    """Response schema for a single chat (without messages)."""
    id: str
    title: str
    model: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    is_archived: bool = False


class ChatWithMessagesResponse(BaseModel):
    """Response schema for a chat with its messages."""
    id: str
    title: str
    model: Optional[str] = None
    filters: Optional[Dict[str, Any]] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    is_archived: bool = False
    active_query_id: Optional[str] = None
    messages: List[ChatMessageResponse]
    total_messages: int
    message_limit: int
    message_offset: int


class ChatsListResponse(BaseModel):
    """Response schema for listing chats."""
    chats: List[ChatResponse]
    total: int
    limit: int
    offset: int


class ChatCreatedResponse(BaseModel):
    """Response when a chat is created."""
    chat_id: str
    message: str = "Chat created successfully"


class ChatActionResponse(BaseModel):
    """Response for chat actions (archive, update, etc.)."""
    success: bool
    message: str
