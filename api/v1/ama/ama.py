import asyncio
import json
import logging
import time
import traceback
import uuid
from typing import List, Optional
from fastapi import APIRouter, HTTPException, Header
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.schemas.requests.ama import AmaRequest
from app.schemas.responses.ama import AmaResponse
from core.services.redis_stream_manager import RedisStreamManager

import re

logger = logging.getLogger(__name__)

ama_router = APIRouter()

# ---------------------------------------------------------------------------
# Analytics intent detection (keyword-based fast path)
# ---------------------------------------------------------------------------
_ANALYTICS_KEYWORDS = re.compile(
    r"\b("
    r"how many|count|percentage|percent|distribution|breakdown"
    r"|chart|graph|trend|compare|comparison|top \d+"
    r"|by brand|by category|by product|by sentiment|by country"
    r"|ratio|average|median|total number|statistics|stats"
    r"|most common|least common|highest|lowest"
    r")\b",
    re.IGNORECASE,
)


def _detect_analytics_intent(question: str, history: list) -> bool:
    """Return True if the question looks like it needs exact analytics."""
    return bool(_ANALYTICS_KEYWORDS.search(question))


# Global variables - mirrors cmrs-poc structure
REDIS_AVAILABLE = False
stream_manager = None

# Default tenant slug for backward compatibility
DEFAULT_TENANT_SLUG = "default"

def _lazy_load_redis_components():
    """Lazy load Redis components when first needed - mirrors cmrs-poc functionality"""
    global REDIS_AVAILABLE, stream_manager
    
    if stream_manager is None:  # Only try once
        try:
            stream_manager = RedisStreamManager()
            REDIS_AVAILABLE = True
            print("✅ Redis components loaded successfully")
        except Exception as e:
            print(f"⚠️ Redis not available: {e}. Using fallback mode.")
            REDIS_AVAILABLE = False

@ama_router.post("/ask")
async def ask_question(
    request: AmaRequest,
    x_tenant_slug: Optional[str] = Header(None, alias="X-Tenant-Slug")
):
    """
    AMA Celery-based processing endpoint
    Line-by-line implementation of cmrs-poc /api/ask-using-celery endpoint

    Now supports:
    - Multi-tenant via X-Tenant-Slug header
    - OpenSearch integration for data fetching
    - Chat history persistence:
      - If userId is provided, chat history will be saved
      - If chatId is provided, appends to existing chat
      - If chatId is not provided, creates a new chat

    Args:
        request: AMA request with question and filters
        x_tenant_slug: Tenant identifier from header (defaults to 'default')
    """
    # Get tenant slug from header or use default
    tenant_slug = x_tenant_slug or DEFAULT_TENANT_SLUG

    try:
        # Load Redis components lazily when first needed
        _lazy_load_redis_components()

        if not REDIS_AVAILABLE:
            raise HTTPException(status_code=503, detail="Redis/Celery not available")

        # Generate unique query ID
        query_id = str(uuid.uuid4())

        # Extract filters from request (production format)
        filters = request.context.get('filters', {}) if request.context else {}
        history = request.history if hasattr(request, 'history') and request.history else []

        print(f"[AMA] 🏢 Tenant: {tenant_slug}, Query: {query_id}")

        # Clean filters - remove unwanted categories and products
        if 'categories' in filters and isinstance(filters['categories'], list):
            unwanted_categories = {"None", "Unsure", "Irrelevant"}
            filters['categories'] = [cat for cat in filters['categories'] if cat not in unwanted_categories]

        if 'products' in filters and isinstance(filters['products'], list):
            unwanted_products = {"HASE Bank", "None"}
            filters['products'] = [prod for prod in filters['products'] if prod not in unwanted_products]

        # Chat history support
        chat_id = request.chatId
        user_id = request.userId
        message_sequence = 1
        user_message_id = None

        # Debug logging for chat history params
        print(f"[AMA] 🔍 Request chat history params: chatId={chat_id}, userId={user_id}")

        if user_id:
            from core.services.chat_service import get_chat_service
            chat_service = get_chat_service()

            if chat_id:
                # Continuing existing chat - load history from database
                print(f"[AMA] Continuing chat {chat_id} for user {user_id}")

                # Get next sequence number
                message_sequence = await chat_service.get_next_sequence(chat_id)
                print(f"[AMA] 📊 Got next sequence: {message_sequence}")

                # Load chat history from database (overrides request history)
                db_history = await chat_service.get_chat_history(chat_id)
                if db_history:
                    history = db_history
                    print(f"[AMA] Loaded {len(history)} messages from chat history")
            else:
                # New chat - create it with first question as title
                print(f"[AMA] Creating new chat for user {user_id}")
                chat_id = await chat_service.create_chat(
                    user_id=user_id,
                    title=request.question,
                    model=request.model,
                    filters=filters
                )
                print(f"[AMA] Created chat {chat_id}")

            # Save user message immediately
            user_message_id = await chat_service.add_message(
                chat_id=chat_id,
                role='user',
                content=request.question,
                sequence=message_sequence
            )
            print(f"[AMA] Saved user message {user_message_id} (seq={message_sequence})")

            # Increment sequence for assistant message
            message_sequence += 1
            print(f"[AMA] 📤 Will pass to Celery: chat_id={chat_id}, message_sequence={message_sequence}, user_id={user_id}")
        else:
            print(f"[AMA] ⚠️ No userId provided - chat history will NOT be saved! chatId={chat_id}")

        # Determine tool mode: analytics vs RAG
        tool_mode = filters.pop('toolMode', 'auto') if filters else 'auto'
        use_analytics = (
            tool_mode == 'analytics'
            or (tool_mode == 'auto' and _detect_analytics_intent(request.question, history))
        )

        if use_analytics:
            # Route to analytics agent
            from worker.tasks.analytics import process_analytics_with_celery
            task = process_analytics_with_celery.delay(
                query_id=query_id,
                question=request.question,
                filters=filters,
                model=request.model,
                history=history,
                chat_id=chat_id,
                message_sequence=message_sequence,
                user_id=user_id,
            )
            print(f"[AMA] 📊 Routed to analytics agent (toolMode={tool_mode})")
        else:
            # Queue the processing task in Celery with production parameters
            from worker.tasks.ama import process_rag_with_celery
            task = process_rag_with_celery.delay(
                query_id=query_id,
                question=request.question,
                filters=filters,
                model=request.model,
                answer_style=request.answerStyle,
                answer_styles=request.answerStyles,  # Multi-select support
                include_thinking=request.includeThinking,
                history=history,
                max_workers_key=request.maxWorkersKey,
                enable_dynamic_thinking=request.enableDynamicThinking,  # Dynamic thinking budget
                # Chat history params (for saving assistant response)
                chat_id=chat_id,
                message_sequence=message_sequence,
                user_id=user_id,
                # Tenant identifier for OpenSearch
                tenant_slug=tenant_slug
            )

        # Store query status in Redis
        await stream_manager.set_query_status(
            query_id,
            'queued',
            task_id=task.id,
            question=request.question,
            model=request.model,
            answer_style=request.answerStyle,
            created_at=time.time()
        )

        response = {
            "query_id": query_id,
            "task_id": task.id,
            "status": "queued",
            "message": "Production RAG processing queued successfully. Use query_id to stream results.",
            "stream_url": f"/classifier/v1/ama/stream/{query_id}",
            "model": request.model,
            "answer_style": request.answerStyle,
            "filters": filters
        }

        # Include chat info in response if chat history is enabled
        if chat_id:
            response["chat_id"] = chat_id
        if user_message_id:
            response["message_id"] = user_message_id

        return response

    except Exception as e:
        print(f"❌ Error in AMA ask endpoint: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Failed to queue processing: {str(e)}")


@ama_router.get("/stream/{query_id}")
async def stream_celery_results(query_id: str):
    """
    Ultra-lightweight SSE endpoint - minimal Redis operations to avoid blocking
    Line-by-line implementation of cmrs-poc streaming endpoint
    """
    async def generate_stream():
        try:
            # Load Redis components lazily when first needed
            _lazy_load_redis_components()
            
            # Send immediate connection confirmation
            yield f"data: {json.dumps({'type': 'status', 'content': 'Starting analysis...', 'timestamp': time.time()})}\n\n"
            
            # Simple streaming loop with minimal Redis operations
            last_id = "0"
            idle_count = 0
            max_idle_time = 1500  # 5 minutes total (300s / 0.2s = 1500 iterations)
            
            while idle_count < max_idle_time:
                try:
                    # Single, simple Redis operation - no complex consumer groups
                    messages = []
                    if REDIS_AVAILABLE:
                        try:
                            # Use the stream_manager which has lazy Redis initialization
                            messages = stream_manager.get_stream_messages(query_id, last_id)
                        except Exception as redis_error:
                            print(f"Redis read error: {redis_error}")
                            # Continue without crashing
                    
                    if messages:
                        idle_count = 0  # Reset idle counter
                        
                        for msg_id, msg_data in messages:
                            last_id = msg_id
                            
                            # Send the message immediately
                            yield f"data: {json.dumps(msg_data)}\n\n"
                            
                            # Exit on completion or error (both should terminate the stream)
                            if msg_data.get('type') in ['complete', 'error']:
                                yield f"data: {json.dumps({'type': 'stream_end', 'content': 'Stream completed'})}\n\n"
                                return
                    else:
                        idle_count += 1
                        
                        # Send heartbeat every 30 seconds (30s / 0.2s = 150 iterations)
                        if idle_count % 150 == 0:
                            yield f"data: {json.dumps({'type': 'heartbeat', 'content': f'Waiting... ({idle_count * 0.2:.1f}s)'})}\n\n"
                    
                    # Always yield control back to event loop - reduced from 1.0s to 0.2s for better responsiveness
                    await asyncio.sleep(0.2)
                    
                except Exception as loop_error:
                    print(f"Stream loop error: {loop_error}")
                    yield f"data: {json.dumps({'type': 'error', 'content': f'Loop error: {str(loop_error)}'})}\n\n"
                    break
            
            # Timeout
            yield f"data: {json.dumps({'type': 'timeout', 'content': 'Stream timeout'})}\n\n"
            
        except Exception as e:
            print(f"❌ Stream error: {e}")
            yield f"data: {json.dumps({'type': 'error', 'content': f'Stream error: {str(e)}'})}\n\n"
    
    return StreamingResponse(
        generate_stream(),
        media_type="text/plain",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Content-Type": "text/event-stream"
        }
    )


@ama_router.post("/cancel/{query_id}")
async def cancel_query(query_id: str):
    """
    Cancel an ongoing query processing.

    This immediately:
    1. Sets a cancellation flag in Redis
    2. Publishes a 'cancelled' event to the stream (for instant frontend response)

    Background tasks will check the flag and exit early, saving Gemini API calls.
    """
    try:
        print(f"🛑 Cancel request received for query {query_id}")

        # Load Redis components
        _lazy_load_redis_components()

        if not REDIS_AVAILABLE or not stream_manager:
            raise HTTPException(status_code=503, detail="Redis not available")

        # Set cancellation flag and publish event
        success = stream_manager.set_cancelled(query_id)

        if success:
            return {
                "success": True,
                "query_id": query_id,
                "message": "Query cancelled successfully",
                "status": "cancelled"
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to set cancellation flag")

    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error cancelling query {query_id}: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Failed to cancel query: {str(e)}")


# Request model for UID lookup
class UIDLookupRequest(BaseModel):
    uids: List[str]
    dataset: str


@ama_router.post("/lookup-uids")
async def lookup_uids(
    request: UIDLookupRequest,
    x_tenant_slug: Optional[str] = Header(None, alias="X-Tenant-Slug")
):
    """
    Lookup actual row data for given UIDs from database.
    Supports both OpenSearch and PostgreSQL backends.

    Args:
        request: UID lookup request with UIDs and dataset name
        x_tenant_slug: Tenant identifier from header (defaults to 'default')
    """
    tenant_slug = x_tenant_slug or DEFAULT_TENANT_SLUG

    try:
        print(f"🔍 Looking up UIDs: {request.uids} in dataset: {request.dataset} (tenant: {tenant_slug})")

        from core.services.database_service import lookup_comments_by_uids

        # Lookup UIDs from PostgreSQL (OpenSearch support can be added later)
        rows_data = await lookup_comments_by_uids(
            uids=request.uids,
            dataset_name=request.dataset
        )

        if not rows_data:
            print(f"⚠️ No rows found for UIDs: {request.uids}")
            return {
                "success": True,
                "data": [],
                "message": "No data found for provided UIDs"
            }

        print(f"✅ Found {len(rows_data)} rows for UIDs")

        return {
            "success": True,
            "data": rows_data,
            "total_found": len(rows_data),
            "requested_uids": len(request.uids)
        }

    except Exception as e:
        print(f"❌ Error looking up UIDs: {e}")
        traceback.print_exc()
        return {
            "success": False,
            "error": str(e),
            "data": []
        }