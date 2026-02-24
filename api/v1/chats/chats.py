"""
Chat API Router for managing AMA conversation history.

Provides endpoints for listing, viewing, updating, and archiving chats.
"""

from fastapi import APIRouter, HTTPException, Query, Header
from typing import Optional

from app.schemas.requests.chat import UpdateChatTitleRequest
from app.schemas.responses.chat import (
    ChatsListResponse,
    ChatWithMessagesResponse,
    ChatActionResponse,
)
from core.services.chat_service import get_chat_service

chat_router = APIRouter()


def get_user_id_from_header(x_user_id: Optional[str] = Header(None, alias="X-User-ID")) -> str:
    """
    Extract user ID from request header.

    The frontend should pass the user ID in the X-User-ID header.
    This is set after the user authenticates via cmrs-backend.
    """
    if not x_user_id:
        raise HTTPException(
            status_code=401,
            detail="X-User-ID header is required. Please authenticate first."
        )
    return x_user_id


@chat_router.get("", response_model=ChatsListResponse)
async def list_chats(
    limit: int = Query(default=20, ge=1, le=100, description="Number of chats to return"),
    offset: int = Query(default=0, ge=0, description="Number of chats to skip"),
    include_archived: bool = Query(default=False, description="Include archived chats"),
    x_user_id: str = Header(..., alias="X-User-ID")
):
    """
    List all chats for the authenticated user.

    Returns paginated list of chats sorted by most recently updated.
    """
    try:
        chat_service = get_chat_service()
        result = await chat_service.list_user_chats(
            user_id=x_user_id,
            limit=limit,
            offset=offset,
            include_archived=include_archived
        )
        return ChatsListResponse(**result)

    except Exception as e:
        print(f"[ChatRouter] Error listing chats: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list chats: {str(e)}")


@chat_router.get("/{chat_id}", response_model=ChatWithMessagesResponse)
async def get_chat(
    chat_id: str,
    message_limit: int = Query(default=50, ge=1, le=200, description="Number of messages to return"),
    message_offset: int = Query(default=0, ge=0, description="Number of messages to skip"),
    x_user_id: str = Header(..., alias="X-User-ID")
):
    """
    Get a specific chat with its messages.

    Returns the chat details and paginated messages.
    Messages are returned in chronological order (oldest first).
    """
    try:
        chat_service = get_chat_service()
        result = await chat_service.get_chat_with_messages(
            chat_id=chat_id,
            user_id=x_user_id,
            message_limit=message_limit,
            message_offset=message_offset
        )

        if result is None:
            raise HTTPException(
                status_code=404,
                detail="Chat not found or you don't have access to it"
            )

        return ChatWithMessagesResponse(**result)

    except HTTPException:
        raise
    except Exception as e:
        print(f"[ChatRouter] Error getting chat: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get chat: {str(e)}")


@chat_router.patch("/{chat_id}", response_model=ChatActionResponse)
async def update_chat(
    chat_id: str,
    request: UpdateChatTitleRequest,
    x_user_id: str = Header(..., alias="X-User-ID")
):
    """
    Update a chat's title.
    """
    try:
        chat_service = get_chat_service()
        success = await chat_service.update_chat_title(
            chat_id=chat_id,
            user_id=x_user_id,
            title=request.title
        )

        if not success:
            raise HTTPException(
                status_code=404,
                detail="Chat not found or you don't have access to it"
            )

        return ChatActionResponse(success=True, message="Chat title updated successfully")

    except HTTPException:
        raise
    except Exception as e:
        print(f"[ChatRouter] Error updating chat: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to update chat: {str(e)}")


@chat_router.delete("", response_model=ChatActionResponse)
async def archive_all_chats(
    x_user_id: str = Header(..., alias="X-User-ID")
):
    """
    Archive (soft delete) all chats for the authenticated user.

    All non-archived chats will be hidden from the default list but can still
    be accessed if include_archived=true is passed to the list endpoint.
    """
    try:
        chat_service = get_chat_service()
        count = await chat_service.archive_all_user_chats(user_id=x_user_id)
        return ChatActionResponse(success=True, message=f"Archived {count} chats successfully")

    except Exception as e:
        print(f"[ChatRouter] Error archiving all chats: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to archive all chats: {str(e)}")


@chat_router.delete("/{chat_id}", response_model=ChatActionResponse)
async def archive_chat(
    chat_id: str,
    x_user_id: str = Header(..., alias="X-User-ID")
):
    """
    Archive (soft delete) a chat.

    The chat will be hidden from the default list but can still be accessed
    if include_archived=true is passed to the list endpoint.
    """
    try:
        chat_service = get_chat_service()
        success = await chat_service.archive_chat(
            chat_id=chat_id,
            user_id=x_user_id
        )

        if not success:
            raise HTTPException(
                status_code=404,
                detail="Chat not found or you don't have access to it"
            )

        return ChatActionResponse(success=True, message="Chat archived successfully")

    except HTTPException:
        raise
    except Exception as e:
        print(f"[ChatRouter] Error archiving chat: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to archive chat: {str(e)}")
