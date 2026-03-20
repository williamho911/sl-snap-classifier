"""
Celery task for the AMA agent.

Single agent with access to sql_query, search_comments, and analyze_comments
tools. Replaces the old two-pipeline routing (RAG vs Analytics).

SSE event flow:
  segment_progress → analysis_complete → raw_data_complete → answer_start →
  answer_chunk (streamed synthesis) → chart_data → complete
"""

import asyncio
import json
import logging
import time
import traceback
from typing import Any, Dict, List, Optional

from celery.exceptions import SoftTimeLimitExceeded
from core.constants import DEFAULT_TENANT_SLUG
from worker import celery_app

logger = logging.getLogger(__name__)


def _sync_run(coro):
    """Run an async coroutine synchronously in a fresh event loop.

    Celery workers are synchronous, so we need a helper to bridge into
    async code (e.g. Redis stream manager calls).  This replaces the
    repeated new_event_loop / set_event_loop / run_until_complete / close
    pattern used throughout the task.
    """
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _stream_text_with_atomic_fences(
    text: str,
    query_id: str,
    stream_manager,
    chunk_size: int = 80,
) -> None:
    """Stream text to SSE, keeping ```chart...``` blocks as atomic chunks.

    Regular text between fences is streamed in ~chunk_size char pieces for
    the typing effect.  Chart fences are emitted as single chunks so the
    frontend never sees a partial fence during streaming.
    """
    import re as _re

    fence_pattern = _re.compile(r"```chart\s*\n.*?\n\s*```", _re.DOTALL)
    chunk_index = 1
    pos = 0

    for match in fence_pattern.finditer(text):
        # Stream any regular text before this fence
        before = text[pos:match.start()]
        for i in range(0, len(before), chunk_size):
            stream_manager.publish_message(
                query_id, "answer_chunk", before[i:i + chunk_size],
                chunk_index=chunk_index,
            )
            chunk_index += 1

        # Emit the entire chart fence as one atomic chunk
        stream_manager.publish_message(
            query_id, "answer_chunk", match.group(0),
            chunk_index=chunk_index,
        )
        chunk_index += 1
        pos = match.end()

    # Stream remaining text after the last fence
    remaining = text[pos:]
    for i in range(0, len(remaining), chunk_size):
        stream_manager.publish_message(
            query_id, "answer_chunk", remaining[i:i + chunk_size],
            chunk_index=chunk_index,
        )
        chunk_index += 1


@celery_app.task(bind=True, name="process_ama_agent",
                 soft_time_limit=600, time_limit=630)  # 10-min soft + 30s grace
def process_ama_agent(
    self,
    query_id: str,
    question: str,
    filters: Dict[str, Any],
    model: str = "Fast",
    history: List[Dict] = None,
    answer_styles: List[str] = None,
    charts_enabled: bool = False,
    enable_dynamic_thinking: bool = True,
    # Chat history params
    chat_id: Optional[str] = None,
    message_sequence: Optional[int] = None,
    user_id: Optional[str] = None,
    tenant_slug: Optional[str] = DEFAULT_TENANT_SLUG,
):
    """
    Celery task that runs the AMA agent to answer questions using
    SQL analytics, comment search, and deep analysis tools.

    Flow:
      1. Agent runs sql_query / search_comments / analyze_comments → structured result
      2. raw_data_complete sent with UIDs (unblocks frontend finalization)
      3. Synthesis LLM streams the final polished narrative
      4. chart_data sent
      5. complete
    """
    request_id = str(self.request.id)[:8]
    start_time = time.time()

    # Guard against mutable default arguments
    filters = filters or {}
    history = history or []
    print(f"🤖 [AMA-AGENT-{request_id}] Starting for query {query_id}")
    print(f"🤖 [AMA-AGENT-{request_id}] Question: {question}")
    print(f"🤖 [AMA-AGENT-{request_id}] Tenant: {tenant_slug}, Model: {model}, Charts: {charts_enabled}, Filters: {list(filters.keys())}")

    try:
        from core.services.redis_stream_manager import RedisStreamManager
        stream_manager = RedisStreamManager()

        # Set status to processing
        existing_status = _sync_run(stream_manager.get_query_status(query_id))
        if existing_status and existing_status.get("status") in ["processing", "completed"]:
            print(f"⚠️ [AMA-AGENT-{request_id}] Task {query_id} already {existing_status.get('status')}, skipping")
            return {"status": "skipped"}

        _sync_run(
            stream_manager.set_query_status(
                query_id, "processing",
                task_id=self.request.id,
                created_at=start_time,
            )
        )

        # Publish initial status (frontend shows "Thinking..." before this arrives)
        stream_manager.publish_message(query_id, "segment_progress", "Thinking...")

        # Resolve model alias — Auto Routing uses a lightweight LLM call
        # to pick Basic/Fast/Thinking based on question complexity.
        model_alias = model
        requires_data = True

        if model == "Auto Routing":
            from core.services.ai_processing_service import determine_model_complexity_and_route
            _model_id, routed_alias, complexity_reason, data_reason, requires_data = (
                determine_model_complexity_and_route(question, history or [])
            )
            model_alias = routed_alias
            print(f"🛠 [AMA-AGENT-{request_id}] Auto Routing: {routed_alias} "
                  f"(Complexity: {complexity_reason}, Data: {data_reason}, "
                  f"requires_data: {requires_data})")

            # Publish routing info to frontend
            routing_info = json.dumps({
                "model_alias": routed_alias,
                "complexity_reason": complexity_reason,
                "data_reason": data_reason,
                "requires_data": requires_data,
            })
            stream_manager.publish_message(query_id, "routing_info", routing_info)

        print(f"🤖 [AMA-AGENT-{request_id}] Using model: {model_alias}")

        # Helper to check if the query was cancelled
        def _check_cancelled():
            if stream_manager.is_cancelled(query_id):
                print(f"🛑 [AMA-AGENT-{request_id}] Query {query_id} cancelled")
                stream_manager.publish_message(query_id, "complete", "Query cancelled")
                return True
            return False

        # Check if cancelled before starting main work
        if _check_cancelled():
            return {"status": "cancelled"}

        # ── Chat-only fast path (greetings / follow-ups that don't need data) ─
        if not requires_data:
            print(f"💬 [AMA-AGENT-{request_id}] Chat-only mode (requires_data=False)")
            from core.services.ai_processing_service import (
                CHAT_ONLY_SYSTEM_PROMPT_TEMPLATE,
            )
            from core.services.litellm_client import llm_completion_stream
            from core.services.analytics.agent_service import _describe_active_filters

            usage_collector = []

            stream_manager.publish_message(query_id, "analysis_complete", "Chat-only response")
            stream_manager.publish_message(query_id, "raw_data_complete", json.dumps([]))
            stream_manager.publish_message(query_id, "answer_start", "Generating response...")

            active_filters_ctx = _describe_active_filters(filters) if filters else ""
            chat_system_prompt = CHAT_ONLY_SYSTEM_PROMPT_TEMPLATE.replace(
                "{active_filters_context}", active_filters_ctx
            )

            # Build prompt with history
            prompt = question
            if history:
                history_text = "\n".join(
                    f"{msg.get('role', 'user')}: {msg.get('content', '')}"
                    for msg in (history or [])[-5:]
                )
                prompt = f"Recent conversation:\n{history_text}\n\nCurrent question: {question}"

            final_answer = ""
            try:
                chunk_index = 1
                for text_chunk in llm_completion_stream(
                    model=model_alias,
                    prompt=prompt,
                    system_prompt=chat_system_prompt,
                    temperature=0.7,
                    enable_thinking=enable_dynamic_thinking,
                    usage_collector=usage_collector,
                ):
                    final_answer += text_chunk
                    stream_manager.publish_message(
                        query_id, "answer_chunk", text_chunk, chunk_index=chunk_index
                    )
                    chunk_index += 1
            except Exception as chat_err:
                print(f"⚠️ [AMA-AGENT-{request_id}] Chat-only error: {chat_err}")
                final_answer = f"I encountered an error: {chat_err}"
                stream_manager.publish_message(query_id, "answer_chunk", final_answer)

            charts = []
            uids = []
            raw_data_items = []
        else:
            # ── Phase 1: Agent runs tools ────────────────────────────────────
            from core.services.litellm_client import aggregate_usage
            from core.services.analytics.agent_service import AnalyticsAgentService

            usage_collector = []

            service = AnalyticsAgentService()

            def on_step(status_text: str):
                # Check cancellation on each agent step.
                # We raise KeyboardInterrupt (a BaseException) rather than
                # InterruptedError (an Exception) because smolagents wraps
                # all Exception subclasses raised inside tool execution into
                # AgentToolExecutionError and continues iterating.
                # KeyboardInterrupt is not caught by ``except Exception``
                # anywhere in smolagents, so it propagates cleanly to the
                # outer try/except in this Celery task.
                if stream_manager.is_cancelled(query_id):
                    print(f"🛑 [AMA-AGENT-{request_id}] Cancelled during agent step")
                    raise KeyboardInterrupt("Query cancelled by user")
                try:
                    stream_manager.publish_message(query_id, "segment_progress", status_text)
                except Exception as e:
                    print(f"❌ [AMA-AGENT-{request_id}] on_step publish FAILED: {e}")

            # Check if cancelled before starting agent
            if _check_cancelled():
                return {"status": "cancelled"}

            result = service.run_agent(
                question=question,
                filters=filters,
                model_alias=model_alias,
                history=history,
                answer_styles=answer_styles,
                charts_enabled=charts_enabled,
                on_step=on_step,
            )

            agent_narrative = result.get("narrative", "")
            charts = result.get("charts", [])
            uids = result.get("uids", [])

            # Collect agent reasoning token usage
            agent_token_usage = result.get("agent_token_usage")
            if agent_token_usage:
                usage_collector.append(agent_token_usage)

            # Collect tool-internal LLM usage (analyze_comments chunks)
            tool_token_usage = result.get("tool_token_usage", [])
            usage_collector.extend(tool_token_usage)

            # Safety net: if _parse_result fell through to fallback and the
            # narrative is actually raw JSON with nested narrative/charts,
            # extract them here so we don't leak JSON to the user.
            if not charts and agent_narrative.lstrip().startswith(("{", "[")):
                try:
                    maybe_json = json.loads(agent_narrative)
                    if isinstance(maybe_json, dict) and "narrative" in maybe_json:
                        logger.warning("Agent narrative contained raw JSON — extracting nested fields")
                        agent_narrative = maybe_json.get("narrative", agent_narrative)
                        charts = maybe_json.get("charts", [])
                except (json.JSONDecodeError, TypeError):
                    pass

            # If agent returned charts as a separate list (legacy dict format)
            # but didn't embed them as ```chart fences in the narrative,
            # inject chart fences so the buffered synthesis path can integrate
            # them at contextually relevant positions.
            if charts and "```chart" not in agent_narrative:
                fence_lines = []
                for chart in charts:
                    try:
                        fence_lines.append(f"```chart\n{json.dumps(chart)}\n```")
                    except (TypeError, ValueError):
                        pass
                if fence_lines:
                    agent_narrative = agent_narrative.rstrip() + "\n\n" + "\n\n".join(fence_lines)
                    print(f"🤖 [AMA-AGENT-{request_id}] Injected {len(fence_lines)} chart fences into narrative")

            print(f"🤖 [AMA-AGENT-{request_id}] Agent done: narrative={len(agent_narrative)} chars, "
                  f"charts={len(charts)}, uids={len(uids)}")

            stream_manager.publish_message(
                query_id, "analysis_complete",
                "Analysis completed"
            )

            # ── Phase 2: Send raw_data_complete (unblocks frontend) ──────────
            raw_data_items = []
            if uids:
                # Send a brief summary for the Related Data section, not the
                # full narrative (which is already shown as the main answer).
                brief = ""
                if agent_narrative:
                    # Take first ~500 chars, cut at last clean sentence boundary
                    excerpt = agent_narrative[:600]
                    # Try to cut at sentence-ending punctuation followed by space/newline
                    best_cut = -1
                    for end in ('. ', '.\n', '。', '\n\n'):
                        pos = excerpt.rfind(end)
                        if pos > 100:
                            best_cut = max(best_cut, pos + len(end))
                    if best_cut > 100:
                        brief = excerpt[:best_cut].strip()
                    else:
                        # No clean sentence boundary found — use generic label
                        brief = ""
                item = {
                    "answer": brief or "Analysis result — expand to see related data",
                    "UIDs": uids,
                }
                # Include dataset names so frontend can look up UIDs correctly
                if filters.get("datasets"):
                    item["datasets"] = filters["datasets"]
                raw_data_items.append(item)
            stream_manager.publish_message(
                query_id, "raw_data_complete",
                json.dumps(raw_data_items)
            )
            print(f"🤖 [AMA-AGENT-{request_id}] Sent raw_data_complete with {len(uids)} UIDs")

            # ── Send chart_data early (before synthesis) so frontend has it ──
            if charts:
                stream_manager.publish_message(query_id, "chart_data", json.dumps(charts))

            # Check if cancelled before synthesis
            if _check_cancelled():
                return {"status": "cancelled"}

            # ── Phase 3: Synthesis — stream polished answer ──────────────────
            stream_manager.publish_message(query_id, "answer_start", "Generating final synthesis...")

            # Detect whether the agent embedded chart fences in its narrative
            has_chart_fences = "```chart" in agent_narrative

            if not has_chart_fences:
                # No charts — stream the agent narrative directly.
                # The analyze tool already synthesized chunk results, and the
                # agent produced a final_answer, so an extra synthesis LLM call
                # is redundant and slow.
                print(f"🔄 [AMA-AGENT-{request_id}] Streaming agent narrative directly "
                      f"({len(agent_narrative)} chars, no chart fences — skipping synthesis)")
                final_answer = agent_narrative
                stream_manager.publish_message(query_id, "answer_chunk", final_answer)
            else:
                # Charts present — need buffered synthesis to place chart
                # markers at contextually relevant positions.
                try:
                    from core.services.ai_processing_service import (
                        extract_and_replace_chart_fences,
                        restore_chart_fences,
                        SYNTHESIS_PROMPT_TEMPLATE,
                        CMRS_GUIDELINES,
                    )
                    from core.services.litellm_client import llm_completion_stream

                    narrative_with_placeholders, fence_strings = (
                        extract_and_replace_chart_fences(agent_narrative)
                    )
                    synthesis_segments = [narrative_with_placeholders]
                    if charts:
                        chart_summary = "\n".join(
                            f"Chart: {c.get('title', 'Untitled')} — "
                            f"labels: {c.get('data', {}).get('labels', [])}, "
                            f"values: {c.get('data', {}).get('data', [])}"
                            for c in charts
                        )
                        synthesis_segments.append(f"Chart Data:\n{chart_summary}")

                    if answer_styles is None:
                        answer_styles = ["CMRS Guidelines"]

                    combined_analysis = "\n\n".join(
                        f"Segment {i+1}: {seg}"
                        for i, seg in enumerate(synthesis_segments)
                    )
                    synthesis_prompt = (
                        SYNTHESIS_PROMPT_TEMPLATE
                        .replace("{question}", question)
                        .replace("{combined_analysis}", combined_analysis)
                    )
                    # Build a description of what each chart marker represents
                    chart_mapping_lines = []
                    for i, fence in enumerate(fence_strings):
                        title = "Unknown chart"
                        chart_type = ""
                        labels_str = ""
                        try:
                            import re as _re
                            inner = _re.search(r"```chart\s*\n(.*?)\n\s*```", fence, _re.DOTALL)
                            if inner:
                                obj = json.loads(inner.group(1).strip())
                                title = obj.get("title", title)
                                chart_type = f" ({obj.get('type', '')} chart)" if obj.get("type") else ""
                                data = obj.get("data", {})
                                labels = data.get("labels", [])
                                values = data.get("data", [])
                                if labels and values:
                                    pairs = [f"{l}: {v}" for l, v in zip(labels[:6], values[:6])]
                                    labels_str = f" — data: {', '.join(pairs)}"
                                    if len(labels) > 6:
                                        labels_str += f" (+{len(labels) - 6} more)"
                        except (json.JSONDecodeError, TypeError, AttributeError):
                            pass
                        chart_mapping_lines.append(
                            f"- {{{{CHART_{i}}}}}: \"{title}\"{chart_type}{labels_str}"
                        )
                    chart_mapping = "\n".join(chart_mapping_lines)

                    synthesis_prompt += (
                        "\n\nIMPORTANT: The text contains chart markers that "
                        "represent inline visualisations. Here is what each "
                        "marker shows:\n"
                        f"{chart_mapping}\n\n"
                        "Rules for chart markers:\n"
                        "1. Preserve every marker exactly as-is (do not remove, "
                        "rename, or reformat them).\n"
                        "2. Place each marker on its own line, immediately after "
                        "the paragraph that discusses the data it visualises. "
                        "If a marker is at the end of the text but relates to "
                        "an earlier section, move it there.\n"
                        "3. Never merge or reorder markers relative to each "
                        "other unless their surrounding context clearly calls "
                        "for it."
                    )
                    if "CMRS Guidelines" in answer_styles:
                        synthesis_prompt = (
                            f"**YOUR PRIMARY OBJECTIVE IS TO FOLLOW THESE GUIDELINES "
                            f"TO STRUCTURE YOUR ANSWER:**\n{CMRS_GUIDELINES}\n\n---\n\n"
                            + synthesis_prompt
                        )

                    enable_thinking = enable_dynamic_thinking and "-no-thinking" not in model_alias

                    print(f"🔄 [AMA-AGENT-{request_id}] Buffered synthesis (model: {model_alias}, "
                          f"{len(fence_strings)} chart fences)...")

                    buffered = ""
                    for text_chunk in llm_completion_stream(
                        model=model_alias,
                        prompt=synthesis_prompt,
                        temperature=0.5,
                        enable_thinking=enable_thinking,
                        usage_collector=usage_collector,
                    ):
                        buffered += text_chunk

                    final_answer = restore_chart_fences(buffered, fence_strings)
                    _stream_text_with_atomic_fences(
                        final_answer, query_id, stream_manager,
                    )
                    print(f"✅ [AMA-AGENT-{request_id}] Buffered synthesis done "
                          f"({len(final_answer)} chars)")

                except Exception as synth_err:
                    print(f"⚠️ [AMA-AGENT-{request_id}] Synthesis error: {synth_err}")
                    # Fallback: stream the agent's raw narrative
                    final_answer = agent_narrative
                    _stream_text_with_atomic_fences(
                        final_answer, query_id, stream_manager,
                    )

        # ── Phase 5: Complete ────────────────────────────────────────────
        total_time = time.time() - start_time
        print(f"✅ [AMA-AGENT-{request_id}] Completed in {total_time:.2f}s")

        _sync_run(
            stream_manager.set_query_status(
                query_id, "completed",
                total_time=total_time,
                created_at=time.time(),
            )
        )

        # Buffer delay to ensure all SSE answer chunks are delivered before
        # the stream closes — matches the pattern in analytics.py.
        time.sleep(3.0)

        # Build complete payload with token usage
        complete_payload = {"message": "Processing completed", "tenant_slug": tenant_slug}
        if usage_collector:
            from core.services.litellm_client import aggregate_usage
            total_usage = aggregate_usage(usage_collector)
            complete_payload["usage"] = {
                "input_tokens": total_usage["input_tokens"],
                "output_tokens": total_usage["output_tokens"],
                "total_tokens": total_usage["total_tokens"],
            }
        stream_manager.publish_message(query_id, "complete", json.dumps(complete_payload))

        # ── Save to chat history ─────────────────────────────────────────
        # Extract charts from final_answer if the charts list is empty
        # (happens when charts are embedded as fences in the narrative)
        if not charts and final_answer and "```chart" in final_answer:
            import re as _re
            for m in _re.finditer(r"```chart\s*\n(.*?)\n\s*```", final_answer, _re.DOTALL):
                try:
                    charts.append(json.loads(m.group(1).strip()))
                except (json.JSONDecodeError, TypeError):
                    pass

        if chat_id and message_sequence and final_answer:
            try:
                from core.services.chat_service import ChatService
                chat_service = ChatService()

                agent_metadata = {
                    "model": model,
                    "tenant_slug": tenant_slug,
                    "processing_time": total_time,
                    "charts": charts,
                    "related_data": raw_data_items,
                    "message_type": "final_answer_with_related_data" if raw_data_items else "ama_agent",
                }
                if usage_collector:
                    try:
                        from core.services.litellm_client import aggregate_usage
                        agent_metadata.update(aggregate_usage(usage_collector))
                    except ImportError:
                        pass
                message_id = _sync_run(
                    chat_service.add_message(
                        chat_id=chat_id,
                        role="assistant",
                        content=final_answer,
                        sequence=message_sequence,
                        metadata=agent_metadata,
                    )
                )
                print(f"💾 [AMA-AGENT-{request_id}] Saved message {message_id} to chat {chat_id}")
            except Exception as chat_error:
                print(f"⚠️ [AMA-AGENT-{request_id}] Failed to save chat message: {chat_error}")
                traceback.print_exc()

        # Clear active query on successful completion
        if chat_id:
            try:
                from core.services.chat_service import ChatService, run_async
                cs = ChatService()
                run_async(cs.clear_active_query_id(chat_id))
            except Exception:
                pass

        return {
            "status": "completed",
            "total_time": total_time,
            "narrative_length": len(final_answer) if final_answer else 0,
            "chart_count": len(charts),
            "uid_count": len(uids),
        }

    except KeyboardInterrupt:
        # Raised by the on_step callback when the user cancels the query.
        # KeyboardInterrupt is used instead of a regular Exception subclass
        # because smolagents catches all Exceptions during tool execution
        # and converts them to AgentToolExecutionError (continuing iteration).
        print(f"🛑 [AMA-AGENT-{request_id}] Query cancelled by user")
        try:
            from core.services.redis_stream_manager import RedisStreamManager
            stream_manager = RedisStreamManager()
            stream_manager.publish_message(query_id, "complete", "Query cancelled")
        except Exception:
            pass
        if chat_id:
            try:
                from core.services.chat_service import ChatService, run_async
                cs = ChatService()
                run_async(cs.clear_active_query_id(chat_id))
            except Exception:
                pass
        return {"status": "cancelled"}

    except SoftTimeLimitExceeded:
        print(f"⏰ [AMA-AGENT-{request_id}] Hit 10-minute timeout")
        try:
            from core.services.redis_stream_manager import RedisStreamManager
            stream_manager = RedisStreamManager()
            timeout_msg = "The analysis took too long (10-minute limit). Please try a simpler question or narrow your filters."
            stream_manager.publish_message(query_id, "raw_data_complete", json.dumps([]))
            stream_manager.publish_message(query_id, "answer_start", "Timeout")
            stream_manager.publish_message(query_id, "answer_chunk", timeout_msg)
            stream_manager.publish_message(query_id, "complete", timeout_msg)
        except Exception:
            pass
        if chat_id:
            try:
                from core.services.chat_service import ChatService, run_async
                cs = ChatService()
                run_async(cs.clear_active_query_id(chat_id))
            except Exception:
                pass
        return {"status": "timeout"}

    except Exception as e:
        print(f"❌ [AMA-AGENT-{request_id}] Error: {e}")
        traceback.print_exc()

        try:
            from core.services.redis_stream_manager import RedisStreamManager
            stream_manager = RedisStreamManager()

            error_msg = (
                "The analysis took longer than expected and the connection was temporarily interrupted. "
                "This can happen during peak usage or with large datasets. "
                "Please try asking your question again."
            )
            stream_manager.publish_message(query_id, "raw_data_complete", json.dumps([]))
            stream_manager.publish_message(query_id, "answer_start", "Error")
            stream_manager.publish_message(query_id, "answer_chunk", error_msg)
            stream_manager.publish_message(query_id, "complete", error_msg)

            _sync_run(
                stream_manager.set_query_status(query_id, "error", error=str(e))
            )
        except Exception:
            pass

        if chat_id:
            try:
                from core.services.chat_service import ChatService, run_async
                cs = ChatService()
                run_async(cs.clear_active_query_id(chat_id))
            except Exception:
                pass

        return {"status": "error", "error": str(e)}
