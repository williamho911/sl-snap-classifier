"""
Celery task for analytics agent processing.

Follows the same event pattern as the RAG chord callback:
  segment_progress → analysis_complete → raw_data_complete → answer_start →
  answer_chunk (streamed synthesis) → chart_data → complete

This ensures the frontend finalization logic works identically for both flows.
"""

import asyncio
import json
import logging
import time
import traceback
from typing import Any, Dict, List, Optional

from celery.exceptions import SoftTimeLimitExceeded
from worker import celery_app

logger = logging.getLogger(__name__)


@celery_app.task(bind=True, name="process_analytics_with_celery",
                 soft_time_limit=300, time_limit=330)  # 5-min soft + 30s grace
def process_analytics_with_celery(
    self,
    query_id: str,
    question: str,
    filters: Dict[str, Any],
    model: str = "Fast",
    history: List[Dict] = None,
    answer_styles: List[str] = None,
    enable_dynamic_thinking: bool = True,
    # Chat history params
    chat_id: Optional[str] = None,
    message_sequence: Optional[int] = None,
    user_id: Optional[str] = None,
):
    """
    Celery task that runs the analytics agent to answer data questions
    with exact statistics and optional chart data.

    Flow:
      1. Agent runs SQL queries → structured stats + chart specs + UIDs
      2. raw_data_complete sent with UIDs (unblocks frontend finalization)
      3. Synthesis LLM streams the final polished narrative
      4. chart_data sent
      5. complete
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

        # Publish initial status
        stream_manager.publish_message(query_id, "segment_progress", "Starting analysis...")

        # Resolve model alias
        model_alias = model
        if model == "Auto Routing":
            model_alias = "Fast"

        # ── Phase 1: Agent runs SQL queries ────────────────────────────────
        from core.services.analytics.agent_service import AnalyticsAgentService

        service = AnalyticsAgentService()
        usage_collector = []

        def on_step(status_text: str):
            stream_manager.publish_message(query_id, "segment_progress", status_text)

        result = service.run_analytics(
            question=question,
            filters=filters,
            model_alias=model_alias,
            history=history,
            answer_styles=answer_styles,
            on_step=on_step,
        )

        agent_token_usage = result.get("agent_token_usage")
        if agent_token_usage:
            usage_collector.append(agent_token_usage)

        agent_narrative = result.get("narrative", "")
        charts = result.get("charts", [])
        uids = result.get("uids", [])

        print(f"📊 [ANALYTICS-{request_id}] Agent done: narrative={len(agent_narrative)} chars, "
              f"charts={len(charts)}, uids={len(uids)}")

        stream_manager.publish_message(
            query_id, "analysis_complete",
            "Analytics processing completed"
        )

        # ── Phase 2: Send raw_data_complete (unblocks frontend) ────────────
        raw_data_items = []
        if uids:
            # Send a brief summary for the Related Data section, not the
            # full narrative (which is already shown as the main answer).
            brief = ""
            if agent_narrative:
                excerpt = agent_narrative[:500]
                for end in ('.', '。', '\n\n'):
                    last = excerpt.rfind(end)
                    if last > 100:
                        excerpt = excerpt[:last + 1]
                        break
                brief = excerpt.strip()
            raw_data_items.append({
                "answer": brief or "Analytics result — expand to see related data",
                "UIDs": uids,
            })
        stream_manager.publish_message(
            query_id, "raw_data_complete",
            json.dumps(raw_data_items)
        )
        print(f"📊 [ANALYTICS-{request_id}] Sent raw_data_complete with {len(uids)} UIDs")

        # ── Phase 3: Synthesis — stream polished answer ────────────────────
        stream_manager.publish_message(query_id, "answer_start", "Generating final synthesis...")

        # Build the analytics context for synthesis
        # The agent's narrative + chart summaries become the "analysis segments"
        synthesis_segments = [agent_narrative]
        if charts:
            chart_summary = "\n".join(
                f"Chart: {c.get('title', 'Untitled')} — "
                f"labels: {c.get('data', {}).get('labels', [])}, "
                f"values: {c.get('data', {}).get('data', [])}"
                for c in charts
            )
            synthesis_segments.append(f"Chart Data:\n{chart_summary}")

        try:
            from core.services.ai_processing_service import stream_synthesis_with_gemini

            if answer_styles is None:
                answer_styles = ["CMRS Guidelines"]

            print(f"🔄 [ANALYTICS-{request_id}] Starting synthesis streaming (model: {model_alias})...")
            final_answer = stream_synthesis_with_gemini(
                question, synthesis_segments, query_id, stream_manager,
                model_alias, answer_styles, enable_dynamic_thinking,
                usage_collector=usage_collector,
            )
            print(f"✅ [ANALYTICS-{request_id}] Synthesis done ({len(final_answer) if final_answer else 0} chars)")
        except Exception as synth_err:
            print(f"⚠️ [ANALYTICS-{request_id}] Synthesis error: {synth_err}")
            # Fallback: stream the agent's raw narrative
            final_answer = agent_narrative
            stream_manager.publish_message(query_id, "answer_chunk", final_answer)

        # ── Phase 4: Send chart data ───────────────────────────────────────
        if charts:
            stream_manager.publish_message(query_id, "chart_data", json.dumps(charts))

        # ── Phase 5: Complete ──────────────────────────────────────────────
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

        # Buffer delay to ensure all answer chunks are delivered
        time.sleep(3.0)
        complete_payload = {"message": "Analytics processing completed"}
        if usage_collector:
            from core.services.litellm_client import aggregate_usage
            total_usage = aggregate_usage(usage_collector)
            complete_payload["usage"] = {
                "input_tokens": total_usage["input_tokens"],
                "output_tokens": total_usage["output_tokens"],
                "total_tokens": total_usage["total_tokens"],
            }
        stream_manager.publish_message(query_id, "complete", json.dumps(complete_payload))

        # ── Save to chat history ───────────────────────────────────────────
        if chat_id and message_sequence and final_answer:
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
                            content=final_answer,
                            sequence=message_sequence,
                            metadata={
                                "model": model,
                                "processing_time": total_time,
                                "charts": charts,
                                "related_data": raw_data_items,
                                "message_type": "final_answer_with_related_data" if raw_data_items else "analytics",
                                **(aggregate_usage(usage_collector) if usage_collector else {}),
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
            "narrative_length": len(final_answer) if final_answer else 0,
            "chart_count": len(charts),
            "uid_count": len(uids),
        }

    except SoftTimeLimitExceeded:
        print(f"⏰ [ANALYTICS-{request_id}] Hit 5-minute timeout")
        try:
            from core.services.redis_stream_manager import RedisStreamManager
            stream_manager = RedisStreamManager()
            timeout_msg = "The analysis took too long (5-minute limit). Please try a simpler question or narrow your filters."
            stream_manager.publish_message(query_id, "raw_data_complete", json.dumps([]))
            stream_manager.publish_message(query_id, "answer_start", "Timeout")
            stream_manager.publish_message(query_id, "answer_chunk", timeout_msg)
            time.sleep(1.0)
            stream_manager.publish_message(query_id, "complete", timeout_msg)
        except Exception:
            pass
        return {"status": "timeout"}

    except Exception as e:
        print(f"❌ [ANALYTICS-{request_id}] Error: {e}")
        traceback.print_exc()

        try:
            from core.services.redis_stream_manager import RedisStreamManager
            stream_manager = RedisStreamManager()

            error_msg = f"Analytics processing failed: {str(e)}"
            # Send empty raw_data_complete to unblock frontend
            stream_manager.publish_message(query_id, "raw_data_complete", json.dumps([]))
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
