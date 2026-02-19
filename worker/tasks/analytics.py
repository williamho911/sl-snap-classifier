"""
Celery task for analytics agent processing.

Follows the same pattern as process_rag_with_celery but delegates to
AnalyticsAgentService instead of the chunked RAG pipeline.
"""

import asyncio
import json
import logging
import time
import traceback
from typing import Any, Dict, List, Optional

from worker import celery_app

logger = logging.getLogger(__name__)


@celery_app.task(bind=True, name="process_analytics_with_celery")
def process_analytics_with_celery(
    self,
    query_id: str,
    question: str,
    filters: Dict[str, Any],
    model: str = "Fast",
    history: List[Dict] = None,
    # Chat history params
    chat_id: Optional[str] = None,
    message_sequence: Optional[int] = None,
    user_id: Optional[str] = None,
):
    """
    Celery task that runs the analytics agent to answer data questions
    with exact statistics and optional chart data.
    """
    request_id = str(self.request.id)[:8]
    start_time = time.time()

    print(f"📊 [ANALYTICS-{request_id}] Starting analytics for query {query_id}")
    print(f"📊 [ANALYTICS-{request_id}] Question: {question}")
    print(f"📊 [ANALYTICS-{request_id}] Model: {model}, Filters: {list(filters.keys())}")

    try:
        from core.services.redis_stream_manager import RedisStreamManager
        stream_manager = RedisStreamManager()

        # Set status to processing
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            existing_status = loop.run_until_complete(stream_manager.get_query_status(query_id))
            if existing_status and existing_status.get("status") in ["processing", "completed"]:
                print(f"⚠️ [ANALYTICS-{request_id}] Task {query_id} already {existing_status.get('status')}, skipping")
                return {"status": "skipped"}

            loop.run_until_complete(
                stream_manager.set_query_status(
                    query_id, "processing",
                    task_id=self.request.id,
                    created_at=start_time,
                )
            )
        finally:
            loop.close()

        # Publish status update
        stream_manager.publish_message(query_id, "segment_progress", "Analytics agent analyzing...")

        # Resolve model alias for auto-routing
        model_alias = model
        if model == "Auto Routing":
            model_alias = "Fast"

        # Run analytics agent
        from core.services.analytics.agent_service import AnalyticsAgentService

        service = AnalyticsAgentService()

        def on_step(status_text: str):
            stream_manager.publish_message(query_id, "segment_progress", status_text)

        result = service.run_analytics(
            question=question,
            filters=filters,
            model_alias=model_alias,
            history=history,
            on_step=on_step,
        )

        narrative = result.get("narrative", "")
        charts = result.get("charts", [])

        # Stream the narrative as answer chunks
        stream_manager.publish_message(query_id, "answer_start", "Analytics results ready")
        stream_manager.publish_message(query_id, "answer_chunk", narrative)

        # Stream chart data if any
        if charts:
            stream_manager.publish_message(query_id, "chart_data", json.dumps(charts))

        # Mark completed
        total_time = time.time() - start_time
        print(f"✅ [ANALYTICS-{request_id}] Completed in {total_time:.2f}s")

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(
                stream_manager.set_query_status(
                    query_id, "completed",
                    total_time=total_time,
                    created_at=time.time(),
                )
            )
        finally:
            loop.close()

        # Buffer delay for stream delivery
        time.sleep(3.0)
        stream_manager.publish_message(query_id, "complete", "Analytics processing completed")

        # Save to chat history
        if chat_id and message_sequence and narrative:
            try:
                from core.services.chat_service import ChatService
                chat_service = ChatService()

                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    message_id = loop.run_until_complete(
                        chat_service.add_message(
                            chat_id=chat_id,
                            role="assistant",
                            content=narrative,
                            sequence=message_sequence,
                            metadata={
                                "model": model,
                                "processing_time": total_time,
                                "message_type": "analytics",
                                "charts": charts,
                            },
                        )
                    )
                    print(f"💾 [ANALYTICS-{request_id}] Saved message {message_id} to chat {chat_id}")
                finally:
                    loop.close()
            except Exception as chat_error:
                print(f"⚠️ [ANALYTICS-{request_id}] Failed to save chat message: {chat_error}")
                traceback.print_exc()

        return {
            "status": "completed",
            "total_time": total_time,
            "narrative_length": len(narrative),
            "chart_count": len(charts),
        }

    except Exception as e:
        print(f"❌ [ANALYTICS-{request_id}] Error: {e}")
        traceback.print_exc()

        try:
            from core.services.redis_stream_manager import RedisStreamManager
            stream_manager = RedisStreamManager()

            error_msg = f"Analytics processing failed: {str(e)}"
            stream_manager.publish_message(query_id, "answer_start", "Error")
            stream_manager.publish_message(query_id, "answer_chunk", error_msg)

            time.sleep(1.0)
            stream_manager.publish_message(query_id, "complete", error_msg)

            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(
                    stream_manager.set_query_status(query_id, "error", error=str(e))
                )
            finally:
                loop.close()
        except Exception:
            pass

        return {"status": "error", "error": str(e)}
