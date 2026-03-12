"""
Chat and ChatMessage models for storing AMA conversation history.

Chats are stored per-user, per-tenant with soft delete support.
Messages are ordered by sequence number within a chat.
"""

from uuid import uuid4
from datetime import datetime

from sqlalchemy import Column, String, Text, Boolean, Integer, DateTime, ForeignKey, JSON
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship

from core.database import Base
from core.database.mixins import TimestampMixin


class Chat(Base, TimestampMixin):
    """
    Represents a chat conversation session.

    Each chat belongs to a user within a tenant and contains multiple messages.
    The title is derived from the first user question.
    """
    __tablename__ = "chats"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)

    # User who owns this chat (from auth system)
    user_id = Column(UUID(as_uuid=True), nullable=False, index=True)

    # Chat title (first question, truncated to 500 chars)
    title = Column(String(500), nullable=False)

    # Model used for the first message (e.g., "gemini-2.5-pro", "Auto Routing")
    model = Column(String(100), nullable=True)

    # Filters that were active when the chat was created
    # Stored as JSON: { datasets: [], brands: [], sentiments: [], categories: [], products: [] }
    filters = Column(JSON, nullable=True)

    # Soft delete flag
    is_archived = Column(Boolean, default=False, nullable=False, index=True)

    # Active query ID (non-null means chat is currently processing)
    active_query_id = Column(String(36), nullable=True)

    # Relationship to messages
    messages = relationship(
        "ChatMessage",
        back_populates="chat",
        cascade="all, delete-orphan",
        order_by="ChatMessage.sequence"
    )

    __mapper_args__ = {"eager_defaults": True}

    def __repr__(self):
        return f"<Chat(id={self.id}, user_id={self.user_id}, title='{self.title[:50]}...', is_archived={self.is_archived})>"


class ChatMessage(Base):
    """
    Represents a single message within a chat conversation.

    Messages alternate between 'user' (questions) and 'assistant' (AI responses).
    The sequence field maintains conversation order.
    """
    __tablename__ = "chat_messages"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)

    # Parent chat
    chat_id = Column(
        UUID(as_uuid=True),
        ForeignKey('chats.id', ondelete='CASCADE'),
        nullable=False,
        index=True
    )

    # Message role: 'user' or 'assistant'
    role = Column(String(20), nullable=False)

    # Message content (question or final answer)
    content = Column(Text, nullable=False)

    # AI thinking content (only for assistant messages, nullable)
    thinking = Column(Text, nullable=True)

    # Additional metadata (processing_time, model_used, chunks_processed, etc.)
    # Stored as JSON: { processing_time: float, model: str, chunks_processed: int, ... }
    message_metadata = Column(JSON, nullable=True)

    # Order of message in the conversation (1-based)
    sequence = Column(Integer, nullable=False)

    # Timestamp
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationship to parent chat
    chat = relationship("Chat", back_populates="messages")

    __mapper_args__ = {"eager_defaults": True}

    def __repr__(self):
        content_preview = self.content[:50] if self.content else ''
        return f"<ChatMessage(id={self.id}, chat_id={self.chat_id}, role='{self.role}', sequence={self.sequence}, content='{content_preview}...')>"
