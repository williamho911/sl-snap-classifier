"""
Chat Service for managing AMA conversation history.

Provides CRUD operations for chats and messages.
Designed to work in both FastAPI request context and Celery worker context.
"""

import asyncio
from typing import List, Dict, Any, Optional
from uuid import UUID
from datetime import datetime

from sqlalchemy import select, update, func, desc
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker, selectinload

from core.config import config
from app.models.chat import Chat, ChatMessage


class ChatService:
    """Service for managing chat conversations and messages."""

    def __init__(self):
        """Initialize with a standalone database engine for Celery context."""
        self._engine = None
        self._session_factory = None

    def _get_engine(self):
        """Lazy initialization of database engine."""
        if self._engine is None:
            self._engine = create_async_engine(config.database_url, pool_recycle=3600)
            self._session_factory = sessionmaker(
                self._engine,
                class_=AsyncSession,
                expire_on_commit=False,
            )
        return self._engine

    def _get_session(self) -> AsyncSession:
        """Get a new database session."""
        self._get_engine()
        return self._session_factory()

    async def create_chat(
        self,
        user_id: str,
        title: str,
        model: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Create a new chat conversation.

        Args:
            user_id: UUID of the user creating the chat
            title: Chat title (usually first question, truncated)
            model: Model used for the chat
            filters: Filters active when chat was created

        Returns:
            Chat ID as string
        """
        async with self._get_session() as session:
            try:
                chat = Chat(
                    user_id=UUID(user_id),
                    title=title[:500],  # Truncate to 500 chars
                    model=model,
                    filters=filters,
                    is_archived=False
                )
                session.add(chat)
                await session.commit()
                await session.refresh(chat)

                print(f"[ChatService] Created chat {chat.id} for user {user_id}")
                return str(chat.id)

            except Exception as e:
                await session.rollback()
                print(f"[ChatService] Error creating chat: {e}")
                raise
            finally:
                await session.close()

    async def add_message(
        self,
        chat_id: str,
        role: str,
        content: str,
        sequence: int,
        thinking: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Add a message to an existing chat.

        Args:
            chat_id: UUID of the parent chat
            role: 'user' or 'assistant'
            content: Message content
            sequence: Order in conversation (1-based)
            thinking: AI thinking content (for assistant messages)
            metadata: Additional metadata (processing_time, model, etc.)

        Returns:
            Message ID as string
        """
        async with self._get_session() as session:
            try:
                message = ChatMessage(
                    chat_id=UUID(chat_id),
                    role=role,
                    content=content,
                    thinking=thinking,
                    message_metadata=metadata,
                    sequence=sequence
                )
                session.add(message)

                # Update chat's updated_at timestamp
                await session.execute(
                    update(Chat)
                    .where(Chat.id == UUID(chat_id))
                    .values(updated_at=datetime.utcnow())
                )

                await session.commit()
                await session.refresh(message)

                print(f"[ChatService] Added {role} message {message.id} to chat {chat_id} (seq={sequence})")
                return str(message.id)

            except Exception as e:
                await session.rollback()
                print(f"[ChatService] Error adding message: {e}")
                raise
            finally:
                await session.close()

    async def get_next_sequence(self, chat_id: str) -> int:
        """
        Get the next sequence number for a chat.

        Args:
            chat_id: UUID of the chat

        Returns:
            Next sequence number (current max + 1, or 1 if no messages)
        """
        async with self._get_session() as session:
            try:
                result = await session.execute(
                    select(func.max(ChatMessage.sequence))
                    .where(ChatMessage.chat_id == UUID(chat_id))
                )
                max_seq = result.scalar()
                return (max_seq or 0) + 1

            finally:
                await session.close()

    async def get_chat_history(self, chat_id: str) -> List[Dict[str, str]]:
        """
        Get chat history in the format expected by the AI model.

        Args:
            chat_id: UUID of the chat

        Returns:
            List of messages in format: [{'role': 'user', 'content': '...'}, ...]
        """
        async with self._get_session() as session:
            try:
                result = await session.execute(
                    select(ChatMessage)
                    .where(ChatMessage.chat_id == UUID(chat_id))
                    .order_by(ChatMessage.sequence)
                )
                messages = result.scalars().all()

                return [
                    {'role': msg.role, 'content': msg.content}
                    for msg in messages
                ]

            finally:
                await session.close()

    async def list_user_chats(
        self,
        user_id: str,
        limit: int = 20,
        offset: int = 0,
        include_archived: bool = False
    ) -> Dict[str, Any]:
        """
        List chats for a user with pagination.

        Args:
            user_id: UUID of the user
            limit: Number of chats to return (default 20)
            offset: Number of chats to skip (for pagination)
            include_archived: Whether to include archived chats

        Returns:
            Dict with 'chats' list and 'total' count
        """
        async with self._get_session() as session:
            try:
                # Base query
                query = select(Chat).where(Chat.user_id == UUID(user_id))

                if not include_archived:
                    query = query.where(Chat.is_archived == False)

                # Get total count
                count_query = select(func.count(Chat.id)).where(Chat.user_id == UUID(user_id))
                if not include_archived:
                    count_query = count_query.where(Chat.is_archived == False)

                count_result = await session.execute(count_query)
                total = count_result.scalar() or 0

                # Get paginated results
                query = query.order_by(desc(Chat.updated_at)).offset(offset).limit(limit)
                result = await session.execute(query)
                chats = result.scalars().all()

                return {
                    'chats': [
                        {
                            'id': str(chat.id),
                            'title': chat.title,
                            'model': chat.model,
                            'created_at': chat.created_at.isoformat() if chat.created_at else None,
                            'updated_at': chat.updated_at.isoformat() if chat.updated_at else None,
                            'is_archived': chat.is_archived
                        }
                        for chat in chats
                    ],
                    'total': total,
                    'limit': limit,
                    'offset': offset
                }

            finally:
                await session.close()

    async def get_chat_with_messages(
        self,
        chat_id: str,
        user_id: str,
        message_limit: int = 50,
        message_offset: int = 0
    ) -> Optional[Dict[str, Any]]:
        """
        Get a chat with its messages (paginated).

        Args:
            chat_id: UUID of the chat
            user_id: UUID of the user (for authorization)
            message_limit: Number of messages to return (default 50)
            message_offset: Number of messages to skip

        Returns:
            Chat dict with messages, or None if not found/unauthorized
        """
        async with self._get_session() as session:
            try:
                # Get chat (verify ownership)
                chat_result = await session.execute(
                    select(Chat)
                    .where(Chat.id == UUID(chat_id))
                    .where(Chat.user_id == UUID(user_id))
                )
                chat = chat_result.scalar_one_or_none()

                if not chat:
                    return None

                # Get total message count
                count_result = await session.execute(
                    select(func.count(ChatMessage.id))
                    .where(ChatMessage.chat_id == UUID(chat_id))
                )
                total_messages = count_result.scalar() or 0

                # Get paginated messages (newest first for "load more" pattern)
                # But we'll reverse the order in the response for display
                messages_result = await session.execute(
                    select(ChatMessage)
                    .where(ChatMessage.chat_id == UUID(chat_id))
                    .order_by(desc(ChatMessage.sequence))
                    .offset(message_offset)
                    .limit(message_limit)
                )
                messages = messages_result.scalars().all()

                # Reverse to get chronological order
                messages = list(reversed(messages))

                return {
                    'id': str(chat.id),
                    'title': chat.title,
                    'model': chat.model,
                    'filters': chat.filters,
                    'created_at': chat.created_at.isoformat() if chat.created_at else None,
                    'updated_at': chat.updated_at.isoformat() if chat.updated_at else None,
                    'is_archived': chat.is_archived,
                    'active_query_id': str(chat.active_query_id) if chat.active_query_id else None,
                    'messages': [
                        {
                            'id': str(msg.id),
                            'role': msg.role,
                            'content': msg.content,
                            'thinking': msg.thinking,
                            'metadata': msg.message_metadata,
                            'sequence': msg.sequence,
                            'created_at': msg.created_at.isoformat() if msg.created_at else None
                        }
                        for msg in messages
                    ],
                    'total_messages': total_messages,
                    'message_limit': message_limit,
                    'message_offset': message_offset
                }

            finally:
                await session.close()

    async def archive_chat(self, chat_id: str, user_id: str) -> bool:
        """
        Archive (soft delete) a chat.

        Args:
            chat_id: UUID of the chat
            user_id: UUID of the user (for authorization)

        Returns:
            True if archived, False if not found/unauthorized
        """
        async with self._get_session() as session:
            try:
                result = await session.execute(
                    update(Chat)
                    .where(Chat.id == UUID(chat_id))
                    .where(Chat.user_id == UUID(user_id))
                    .values(is_archived=True, updated_at=datetime.utcnow())
                    .returning(Chat.id)
                )
                updated = result.scalar_one_or_none()
                await session.commit()

                if updated:
                    print(f"[ChatService] Archived chat {chat_id}")
                    return True
                return False

            except Exception as e:
                await session.rollback()
                print(f"[ChatService] Error archiving chat: {e}")
                raise
            finally:
                await session.close()

    async def archive_all_user_chats(self, user_id: str) -> int:
        """
        Archive (soft delete) all chats for a user.

        Args:
            user_id: UUID of the user

        Returns:
            Number of chats archived
        """
        async with self._get_session() as session:
            try:
                result = await session.execute(
                    update(Chat)
                    .where(Chat.user_id == UUID(user_id))
                    .where(Chat.is_archived == False)
                    .values(is_archived=True, updated_at=datetime.utcnow())
                    .returning(Chat.id)
                )
                archived_ids = result.scalars().all()
                await session.commit()

                count = len(archived_ids)
                print(f"[ChatService] Archived {count} chats for user {user_id}")
                return count

            except Exception as e:
                await session.rollback()
                print(f"[ChatService] Error archiving all chats: {e}")
                raise
            finally:
                await session.close()

    async def update_chat_title(self, chat_id: str, user_id: str, title: str) -> bool:
        """
        Update chat title.

        Args:
            chat_id: UUID of the chat
            user_id: UUID of the user (for authorization)
            title: New title

        Returns:
            True if updated, False if not found/unauthorized
        """
        async with self._get_session() as session:
            try:
                result = await session.execute(
                    update(Chat)
                    .where(Chat.id == UUID(chat_id))
                    .where(Chat.user_id == UUID(user_id))
                    .values(title=title[:500], updated_at=datetime.utcnow())
                    .returning(Chat.id)
                )
                updated = result.scalar_one_or_none()
                await session.commit()

                if updated:
                    print(f"[ChatService] Updated title for chat {chat_id}")
                    return True
                return False

            except Exception as e:
                await session.rollback()
                print(f"[ChatService] Error updating chat title: {e}")
                raise
            finally:
                await session.close()

    async def set_active_query_id(self, chat_id: str, query_id: str) -> None:
        """Set the active query ID for a chat (marks it as currently processing)."""
        async with self._get_session() as session:
            try:
                await session.execute(
                    update(Chat)
                    .where(Chat.id == UUID(chat_id))
                    .values(active_query_id=query_id, updated_at=datetime.utcnow())
                )
                await session.commit()
                print(f"[ChatService] Set active_query_id={query_id} on chat {chat_id}")
            except Exception as e:
                await session.rollback()
                print(f"[ChatService] Error setting active_query_id: {e}")
                raise
            finally:
                await session.close()

    async def clear_active_query_id(self, chat_id: str) -> None:
        """Clear the active query ID for a chat (marks processing as complete)."""
        async with self._get_session() as session:
            try:
                await session.execute(
                    update(Chat)
                    .where(Chat.id == UUID(chat_id))
                    .values(active_query_id=None, updated_at=datetime.utcnow())
                )
                await session.commit()
                print(f"[ChatService] Cleared active_query_id on chat {chat_id}")
            except Exception as e:
                await session.rollback()
                print(f"[ChatService] Error clearing active_query_id: {e}")
                raise
            finally:
                await session.close()

    async def cleanup(self):
        """Clean up database connections."""
        if self._engine:
            await self._engine.dispose()
            self._engine = None
            self._session_factory = None


# Singleton instance for reuse
_chat_service: Optional[ChatService] = None


def get_chat_service() -> ChatService:
    """Get or create ChatService singleton."""
    global _chat_service
    if _chat_service is None:
        _chat_service = ChatService()
    return _chat_service


# Synchronous wrapper for Celery tasks
def run_async(coro):
    """Run async coroutine in sync context (for Celery workers)."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()
