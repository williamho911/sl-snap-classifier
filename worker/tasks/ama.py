import asyncio
import json
import logging
import os
import sys
import time
import traceback
from typing import Any, Dict, List, Optional

import pandas as pd
from celery import chord
from worker import celery_app

logger = logging.getLogger(__name__)


# Server-side quota error detection function (from cmrs-poc)
def is_quota_error(chunk_result: str) -> bool:
    """
    Detect Gemini API errors (429, 500) to filter them out server-side.
    Returns True if the chunk result contains error messages that should not be shown to users.
    """
    if not chunk_result or not isinstance(chunk_result, str):
        return False

    error_text = chunk_result.lower()

    # Check for API error patterns (quota, internal errors, etc.)
    error_indicators = [
        # 429 Quota errors
        ('429' in error_text and 'quota exceeded' in error_text),
        ('you exceeded your current quota' in error_text),
        ('generativelanguage.googleapis.com' in error_text and 'quota' in error_text),
        ('error processing chunk' in error_text and '429' in error_text),
        ('please check your plan and billing details' in error_text),
        ('retry_delay' in error_text and 'quota_metric' in error_text),

        # 500 Internal server errors
        ('500' in error_text and 'internal error' in error_text),
        ('error processing chunk' in error_text and '500' in error_text),
        ('an internal error has occurred' in error_text)
    ]

    # Return True if any error pattern is found
    if any(error_indicators):
        return True

    return False


def extract_mentioned_uids(answer_text: str, available_uids: list) -> list:
    """
    Extract UIDs that are mentioned in the answer text using various UID patterns.

    Handles multiple formats:
    - UID00001, UID00003 (alphanumeric with UID prefix - most common)
    - '2', '7', '10' (numbers in quotes - Excel row numbers)
    - **123** (bold numbers)
    - UIDs 1690, 1691 (explicit UID lists with space)
    - (Row 3), (Row 5) (row number references)
    """
    if not answer_text:
        return []

    mentioned_uids = []

    import re

    # Pattern 1: Full UID with prefix (e.g., UID00001, UID123) - MOST COMMON FORMAT
    # This captures the full UID including the "UID" prefix for database matching
    uid_full_pattern = r'(UID\d+)'
    uid_full_matches = re.findall(uid_full_pattern, answer_text, re.IGNORECASE)

    # Pattern 2: UID followed by space and digits (e.g., UID 3, UID 14) - row numbers
    uid_spaced_pattern = r'UID\s+(\d+)'
    uid_spaced_matches = re.findall(uid_spaced_pattern, answer_text, re.IGNORECASE)

    # Pattern 3: Numbers in single quotes (e.g., '2', '7', '10')
    quoted_pattern = r"'(\d+)'"
    quoted_matches = re.findall(quoted_pattern, answer_text)

    # Pattern 4: **number** (bold numbers)
    bold_pattern = r'\*\*(\d+)\*\*'
    bold_matches = re.findall(bold_pattern, answer_text)

    # Pattern 5: (Row X) format - extract the row number
    row_pattern = r'\(Row\s+(\d+)\)'
    row_matches = re.findall(row_pattern, answer_text, re.IGNORECASE)

    # Pattern 6: UIDs followed by numbers with space (e.g., "UIDs 1690, 1691:")
    uids_pattern = r'UIDs?\s+([0-9,\s&]+?)(?::|$|\)|\n)'
    uids_matches = re.findall(uids_pattern, answer_text, re.IGNORECASE)

    # Pattern 7: Parenthetical UIDs with separator (e.g., "(UIDs: 500, 601)" or "(UID 123)")
    paren_pattern = r'\(UIDs?[:\s]+([^)]+)\)'
    paren_matches = re.findall(paren_pattern, answer_text, re.IGNORECASE)

    # Add full UID matches (keep the full format like "UID00001" for database matching)
    for uid_full in uid_full_matches:
        uid_str = uid_full.upper()  # Normalize to uppercase
        if uid_str not in mentioned_uids:
            mentioned_uids.append(uid_str)

    # Add spaced UID matches (UID 3 -> "3")
    for uid_num in uid_spaced_matches:
        if uid_num not in mentioned_uids:
            mentioned_uids.append(uid_num)

    # Add quoted number matches
    for uid_num in quoted_matches:
        if uid_num not in mentioned_uids:
            mentioned_uids.append(uid_num)

    # Add bold pattern matches
    for uid_num in bold_matches:
        if uid_num not in mentioned_uids:
            mentioned_uids.append(uid_num)

    # Add row number matches
    for uid_num in row_matches:
        if uid_num not in mentioned_uids:
            mentioned_uids.append(uid_num)

    # Process UIDs pattern matches (handle comma/ampersand separated lists)
    # But skip numbers that are part of UID prefixes
    for match in uids_matches:
        clean_match = re.sub(r'UID\d+', '', match, flags=re.IGNORECASE)
        numbers = re.findall(r'\d+', clean_match)
        for uid_num in numbers:
            if uid_num not in mentioned_uids:
                mentioned_uids.append(uid_num)

    # Process parenthetical matches
    for match in paren_matches:
        # First extract full UIDs
        full_uids = re.findall(r'(UID\d+)', match, flags=re.IGNORECASE)
        for uid in full_uids:
            uid_upper = uid.upper()
            if uid_upper not in mentioned_uids:
                mentioned_uids.append(uid_upper)
        # Then extract remaining numbers (after removing UID patterns)
        clean_match = re.sub(r'UID\d+', '', match, flags=re.IGNORECASE)
        numbers = re.findall(r'\d+', clean_match)
        for uid_num in numbers:
            if uid_num not in mentioned_uids:
                mentioned_uids.append(uid_num)

    print(f"🔍 DEBUG - Found UIDs in answer: {mentioned_uids}")

    return mentioned_uids


def is_query_cancelled(query_id: str) -> bool:
    """
    Check if a query has been cancelled by the user.
    Uses Redis to check the cancellation flag.

    Args:
        query_id: The query ID to check

    Returns:
        True if cancelled, False otherwise
    """
    try:
        from core.services.redis_stream_manager import RedisStreamManager
        stream_manager = RedisStreamManager()
        return stream_manager.is_cancelled(query_id)
    except Exception as e:
        print(f"⚠️ Failed to check cancellation status: {e}")
        return False


def build_active_filters_context(filters: Dict[str, Any]) -> str:
    """
    Convert the filters dict into a human-readable string for the chat-only system prompt.
    Matches the PoC's filter context pattern.
    """
    if not filters:
        return ""

    parts = []
    for key, value in filters.items():
        if value and key != "dataset":  # Skip dataset, it's implicit
            if isinstance(value, list):
                parts.append(f"- {key}: {', '.join(str(v) for v in value)}")
            else:
                parts.append(f"- {key}: {value}")

    if not parts:
        return ""

    return "The user currently has these filters active:\n" + "\n".join(parts)


@celery_app.task(bind=True, name="process_rag_with_celery")
def process_rag_with_celery(
    self,
    query_id: str,
    question: str,
    filters: Dict[str, Any],
    model: str = "Auto Routing",
    answer_style: str = "CMRS Guidelines",
    answer_styles: List[str] = None,  # Multi-select support
    include_thinking: bool = False,
    history: List[Dict] = None,
    max_workers_key: str = "Default 10x",
    enable_dynamic_thinking: bool = True,  # Dynamic thinking budget control
    # Chat history params (for saving assistant response)
    chat_id: Optional[str] = None,
    message_sequence: Optional[int] = None,
    user_id: Optional[str] = None,
    # Tenant identifier for OpenSearch
    tenant_slug: Optional[str] = None
):
    """
    Production-ready Celery task for RAG processing
    Based on the proven cmrs-poc implementation
    Line-by-line mirror of cmrs-poc/celery_tasks.py process_rag_with_celery
    """
    request_id = str(self.request.id)[:8]
    start_time = time.time()

    # Default tenant slug for backward compatibility
    if tenant_slug is None:
        tenant_slug = "default"

    # Log received parameters for debugging
    print(f"🔧 [CELERY-{request_id}] Received: model={model}, enable_dynamic_thinking={enable_dynamic_thinking}, max_workers_key={max_workers_key}")
    print(f"🔧 [CELERY-{request_id}] Chat history params: chat_id={chat_id}, message_sequence={message_sequence}, user_id={user_id}")
    print(f"🔧 [CELERY-{request_id}] Tenant: {tenant_slug}")

    try:
        # Import stream manager from Redis service
        from core.services.redis_stream_manager import RedisStreamManager
        stream_manager = RedisStreamManager()

        # Run async operations in sync context (like cmrs-poc does)
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        try:
            # Check if task is already processing to prevent duplicates
            existing_status = loop.run_until_complete(stream_manager.get_query_status(query_id))
            if existing_status and existing_status.get('status') in ['processing', 'completed']:
                print(f"⚠️ [CELERY-{request_id}] Task {query_id} already {existing_status.get('status')}, skipping")
                return {'status': 'skipped', 'reason': f"Task already {existing_status.get('status')}"}

            # Update status to processing
            loop.run_until_complete(stream_manager.set_query_status(query_id, 'processing',
                                           task_id=self.request.id,
                                           created_at=start_time))
        finally:
            loop.close()

        print(f"✅ [CELERY-{request_id}] Production RAG processing started for query {query_id}")

        # Set default answer_styles if not provided
        if answer_styles is None:
            answer_styles = [answer_style] if answer_style else ["CMRS Guidelines"]

        # Handle Auto Routing - determine model based on query complexity
        active_model = model
        routed_alias = None
        complexity_reason = None
        data_reason = None

        if model == "Auto Routing":
            from core.services.ai_processing_service import determine_model_complexity_and_route
            active_model, routed_alias, complexity_reason, data_reason, requires_data = determine_model_complexity_and_route(
                question, history or []
            )
            print(f"🛠 [CELERY-{request_id}] Auto Routing: {routed_alias} (Complexity: {complexity_reason}, Data: {data_reason})")

            # Publish routing info to stream (include details in content as JSON)
            routing_info = json.dumps({
                'model_alias': routed_alias,
                'complexity_reason': complexity_reason,
                'data_reason': data_reason,
                'requires_data': requires_data
            })
            stream_manager.publish_message(query_id, 'routing_info', routing_info)

            # Chat-only branch: skip RAG pipeline for queries that don't need data
            if not requires_data:
                print(f"💬 [CELERY-{request_id}] Chat-only mode: requires_data=False, skipping RAG pipeline")

                from core.services.ai_processing_service import CHAT_ONLY_SYSTEM_PROMPT_TEMPLATE
                from core.services.litellm_client import llm_completion_stream

                # Build system prompt with active filters context
                active_filters_context = build_active_filters_context(filters)
                system_prompt = CHAT_ONLY_SYSTEM_PROMPT_TEMPLATE.format(
                    active_filters_context=active_filters_context
                )

                # Check for cancellation before calling LLM
                if is_query_cancelled(query_id):
                    print(f"🛑 [CELERY-{request_id}] Query {query_id} cancelled before chat-only LLM call")
                    return {'status': 'cancelled', 'message': 'Query cancelled by user'}

                # Stream the chat-only response
                stream_manager.publish_message(query_id, 'answer_start', 'Generating response...')

                from core.services.litellm_client import aggregate_usage
                usage_collector = []

                final_answer = ""
                try:
                    for chunk in llm_completion_stream(
                        model=active_model,
                        prompt=question,
                        system_prompt=system_prompt,
                        chat_history=history,
                        enable_thinking=False,
                        usage_collector=usage_collector,
                    ):
                        if is_query_cancelled(query_id):
                            print(f"🛑 [CELERY-{request_id}] Query {query_id} cancelled during chat-only streaming")
                            stream_manager.publish_message(query_id, 'complete', 'Query was cancelled')
                            return {'status': 'cancelled', 'message': 'Query cancelled during streaming'}

                        final_answer += chunk
                        stream_manager.publish_message(query_id, 'answer_chunk', chunk)

                except Exception as e:
                    print(f"⚠️ [CELERY-{request_id}] Chat-only LLM error: {e}")
                    final_answer = "I'm sorry, I encountered an error generating a response. Please try again."
                    stream_manager.publish_message(query_id, 'answer_chunk', final_answer)

                # Send empty raw data (no related data for chat-only)
                stream_manager.publish_message(query_id, 'raw_data_complete', json.dumps([]))

                # Update query status to completed
                total_time = time.time() - start_time
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    loop.run_until_complete(
                        stream_manager.set_query_status(query_id, 'completed',
                                                       total_time=total_time,
                                                       created_at=time.time())
                    )
                finally:
                    loop.close()

                stream_manager.publish_message(query_id, 'complete', 'Chat-only response completed')

                # Save to chat history if chat_id is provided
                if chat_id and message_sequence and final_answer:
                    try:
                        from core.services.chat_service import ChatService
                        chat_service = ChatService()

                        loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(loop)
                        try:
                            chat_only_metadata = {
                                        'model': model,
                                        'routed_model': active_model,
                                        'processing_time': total_time,
                                        'chat_only': True,
                                        'message_type': 'text',
                                    }
                            if usage_collector:
                                chat_only_metadata.update(aggregate_usage(usage_collector))
                            message_id = loop.run_until_complete(
                                chat_service.add_message(
                                    chat_id=chat_id,
                                    role='assistant',
                                    content=final_answer,
                                    sequence=message_sequence,
                                    metadata=chat_only_metadata,
                                )
                            )
                            print(f"💾 [CELERY-{request_id}] Saved chat-only assistant message {message_id} to chat {chat_id}")
                        finally:
                            loop.close()
                    except Exception as chat_error:
                        print(f"⚠️ [CELERY-{request_id}] Failed to save chat-only message: {chat_error}")

                print(f"✅ [CELERY-{request_id}] Chat-only response completed in {total_time:.2f}s")
                return {
                    'status': 'completed',
                    'mode': 'chat_only',
                    'total_time': total_time,
                    'chat_id': chat_id
                }

        # Define production constants inline (exact copy from cmrs-poc)
        MAX_WORKER_OPTIONS = {
            "Dynamic": "Dynamic",
            "Standard": 1,
            "Default 10x": 10,
            "MAX 20x": 20,
            "MAX 40x": 40,
            "MAX 80x": 80,
            "MAX 100x": 100,
            "MAX 200x": 200,
            "MAX 400x": 400,
        }
        DEFAULT_MAX_WORKERS_KEY = "Default 10x"
        MAX_ROWS_FOR_LLM_PROCESSING = 800
        UID_COLUMN = "uid"

        # Load data - use OpenSearch if enabled, fallback to PostgreSQL
        print(f"⚡ [CELERY-{request_id}] Loading data with filters: {filters}")

        # Import database functions
        from core.services.database_service import fetch_comments_from_postgres, fetch_comments_from_opensearch
        from core.config import config

        # Run async data loading in sync context
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            # Use OpenSearch if enabled, fallback to PostgreSQL
            if config.OPENSEARCH_ENABLED:
                print(f"⚡ [CELERY-{request_id}] Using OpenSearch for tenant '{tenant_slug}'")
                data_list = loop.run_until_complete(
                    fetch_comments_from_opensearch(tenant_slug=tenant_slug, filters=filters)
                )
            else:
                print(f"⚡ [CELERY-{request_id}] Using PostgreSQL (OpenSearch disabled)")
                data_list = loop.run_until_complete(
                    fetch_comments_from_postgres(filters=filters)
                )
        finally:
            loop.close()

        if not data_list:
            print(f"❌ [CELERY-{request_id}] No data found with current filters")
            # Run async operation in sync context
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(stream_manager.set_query_status(query_id, 'completed', error='No data found'))
            finally:
                loop.close()
            return {'status': 'error', 'message': 'No data found'}

        # Safety limit to prevent OOM - max 50,000 rows (62 chunks of 800)
        MAX_ROWS_LIMIT = 50000
        original_row_count = len(data_list)
        if original_row_count > MAX_ROWS_LIMIT:
            print(f"⚠️ [CELERY-{request_id}] Row limit: {original_row_count:,} rows → {MAX_ROWS_LIMIT:,} rows (truncated to prevent OOM)")
            data_list = data_list[:MAX_ROWS_LIMIT]

            # Notify user about truncation
            stream_manager.publish_message(query_id, 'warning',
                f'Large dataset detected ({original_row_count:,} rows). Processing first {MAX_ROWS_LIMIT:,} rows. Consider using more specific filters.')

        # Convert to DataFrame for processing (exact copy from cmrs-poc)
        filtered_data = pd.DataFrame(data_list)

        # Production worker calculation logic (exact copy from cmrs-poc)
        num_rows = len(filtered_data)
        max_workers_setting = MAX_WORKER_OPTIONS.get(max_workers_key, MAX_WORKER_OPTIONS[DEFAULT_MAX_WORKERS_KEY])

        if max_workers_setting == "Dynamic":
            cpu_cores = os.cpu_count() or 4
            max_static_limit = max(v for v in MAX_WORKER_OPTIONS.values() if isinstance(v, int))
            max_workers_limit = min(cpu_cores * 20, max_static_limit)
            ideal_chunk_size = (num_rows + max_workers_limit - 1) // max_workers_limit
            chunk_size = min(ideal_chunk_size, MAX_ROWS_FOR_LLM_PROCESSING)
            total_chunks = (num_rows + chunk_size - 1) // chunk_size
            workers_count = min(max_workers_limit, total_chunks)
        else:
            max_workers_limit = max_workers_setting
            chunk_size = MAX_ROWS_FOR_LLM_PROCESSING
            total_chunks = (num_rows + chunk_size - 1) // chunk_size
            workers_count = min(max_workers_limit, total_chunks)

        # 🛡️ TEMPORARY MITIGATION: Hard limit to prevent resource starvation (exact copy from cmrs-poc)
        MAX_CHUNKS_LIMIT = 119  # TODO: Remove this when proper queueing/batching is implemented
        original_total_chunks = total_chunks

        if total_chunks > MAX_CHUNKS_LIMIT:
            total_chunks = MAX_CHUNKS_LIMIT
            workers_count = min(workers_count, total_chunks)
            discarded_chunks = original_total_chunks - total_chunks
            discarded_rows = discarded_chunks * chunk_size

            print(f"🛡️ [CELERY-{request_id}] CHUNK LIMIT: {original_total_chunks} chunks → {total_chunks} chunks (discarded {discarded_chunks} chunks, ~{discarded_rows} rows)")
            print(f"⚠️ [CELERY-{request_id}] NOTE: This is temporary mitigation - proper batching will be implemented later")

        print(f"⚡ [CELERY-{request_id}] PRODUCTION LOGIC: {num_rows} rows → {total_chunks} chunks → {workers_count} workers (chunk_size: {chunk_size})")

        print(f"🚀 [CELERY-{request_id}] Starting PARALLEL chunk processing with Celery groups")

        # Check for cancellation before launching chord
        if is_query_cancelled(query_id):
            print(f"🛑 [CELERY-{request_id}] Query {query_id} was cancelled before chord launch")
            return {'status': 'cancelled', 'message': 'Query cancelled by user before processing'}

        # Convert DataFrame to list of dicts for chunk processing
        data_dicts = filtered_data.to_dict('records')

        # Use Celery CHORD pattern for proper parallel processing (exact copy from cmrs-poc)
        # Create parallel chunk tasks
        chunk_signatures = []
        for chunk_index in range(total_chunks):
            # Get chunk data
            start_idx = chunk_index * chunk_size
            end_idx = min(start_idx + chunk_size, len(data_dicts))
            chunk_data = data_dicts[start_idx:end_idx]

            # Create task signature for this chunk (with progress tracking)
            # Pass active_model (from Auto Routing) and enable_dynamic_thinking
            chunk_sig = process_single_chunk_parallel.s(
                chunk_data, chunk_index, question, active_model, query_id, total_chunks, enable_dynamic_thinking
            )
            chunk_signatures.append(chunk_sig)

        print(f"🚀 [CELERY-{request_id}] Creating chord with {len(chunk_signatures)} parallel chunk tasks (model: {active_model})")

        # Create chord callback signature with answer_styles, enable_dynamic_thinking, and chat history params
        callback_sig = combine_chunk_results.s(
            query_id, question, active_model, start_time, num_rows, total_chunks, answer_styles, enable_dynamic_thinking,
            chat_id, message_sequence, user_id
        )

        # Execute chord: parallel tasks → callback when all complete
        chord_job = chord(chunk_signatures)(callback_sig)

        print(f"🎯 [CELERY-{request_id}] Chord launched - parallel chunks will process, then callback will handle results")

        # The main task exits here - chord callback will handle the rest
        # This avoids the "Never call result.get() within a task!" error
        return {
            'status': 'chord_launched',
            'message': f'Launched chord with {total_chunks} parallel tasks',
            'chord_id': str(chord_job.id) if hasattr(chord_job, 'id') else 'unknown'
        }

    except Exception as e:
        error_msg = f"Production RAG processing error: {str(e)}"
        print(f"❌ [CELERY-{request_id}] {error_msg}")
        traceback.print_exc()

        try:
            stream_manager = RedisStreamManager()
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(stream_manager.set_query_status(query_id, 'error', error=error_msg))
            finally:
                loop.close()
        except:
            pass

        raise


@celery_app.task(bind=True, name="worker.tasks.ama.process_single_chunk_parallel", soft_time_limit=60, time_limit=90)
def process_single_chunk_parallel(self, chunk_data: List[Dict[str, Any]], chunk_idx: int,
                                question: str, model: str = "gemini-2.5-flash",
                                query_id: str = None, total_chunks: int = 0,
                                enable_dynamic_thinking: bool = True):
    """
    New parallel chunk processing task - each chunk runs as separate Celery task
    This allows chunks to be distributed across multiple workers concurrently
    Line-by-line mirror from cmrs-poc/celery_tasks.py
    """
    worker_id = self.request.hostname
    task_id = str(self.request.id)[:8]

    try:
        print(f"🚀 [CHUNK-{task_id}] Processing chunk {chunk_idx} with {len(chunk_data)} records on worker {worker_id} (model: {model}, thinking: {enable_dynamic_thinking})")
        start_time = time.time()

        # Check for cancellation BEFORE calling Gemini API (saves API costs)
        if query_id and is_query_cancelled(query_id):
            print(f"🛑 [CHUNK-{task_id}] Query {query_id} cancelled - skipping Gemini API call for chunk {chunk_idx}")
            return {
                "chunk_index": chunk_idx,
                "result": None,
                "UIDs": [],
                "record_count": len(chunk_data),
                "processing_time": 0,
                "worker_id": worker_id,
                "task_id": task_id,
                "cancelled": True
            }

        # Import AI processing functions
        from core.services.ai_processing_service import process_chunk_with_ai

        # Process chunk using actual AI function in sync context
        usage_collector = []
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            result = loop.run_until_complete(
                process_chunk_with_ai(chunk_data, chunk_idx, question, model, enable_dynamic_thinking, usage_collector=usage_collector)
            )
        finally:
            loop.close()

        # Extract UIDs for result metadata
        chunk_uids = [str(record.get('uid', '')) for record in chunk_data if 'uid' in record]

        processing_time = time.time() - start_time
        print(f"✅ [CHUNK-{task_id}] Completed chunk {chunk_idx} in {processing_time:.2f}s on worker {worker_id}")

        # Publish real-time progress immediately when chunk completes
        if query_id and total_chunks > 0:
            try:
                from core.services.redis_stream_manager import RedisStreamManager
                stream_manager = RedisStreamManager()
                stream_manager.publish_message(
                    query_id,
                    'segment_progress',
                    f'Processed segment {chunk_idx + 1}/{total_chunks}',
                    progress=chunk_idx + 1,
                    total=total_chunks,
                    chunk_index=chunk_idx
                )
                print(f"📊 [CHUNK-{task_id}] Published progress: {chunk_idx + 1}/{total_chunks}")
            except Exception as e:
                print(f"⚠️ [CHUNK-{task_id}] Failed to publish progress: {e}")

        # Return structured result with metadata for parallel processing (exact format from cmrs-poc)
        return {
            "chunk_index": chunk_idx,
            "result": result,
            "UIDs": chunk_uids,
            "record_count": len(chunk_data),
            "processing_time": processing_time,
            "worker_id": worker_id,
            "task_id": task_id,
            "usage": usage_collector[0] if usage_collector else None,
        }

    except Exception as e:
        error_msg = f"Parallel chunk {chunk_idx} error on worker {worker_id}: {str(e)}"
        print(f"❌ [CHUNK-{task_id}] {error_msg}")
        traceback.print_exc()

        return {
            "chunk_index": chunk_idx,
            "result": f"Error in chunk {chunk_idx}: {str(e)}",
            "UIDs": [],
            "record_count": len(chunk_data) if chunk_data else 0,
            "processing_time": 0,
            "worker_id": worker_id,
            "task_id": task_id,
            "error": True
        }


@celery_app.task(bind=True, name="worker.tasks.ama.combine_chunk_results")
def combine_chunk_results(self, chunk_results: List[Dict[str, Any]], query_id: str, question: str,
                         model: str, start_time: float, num_rows: int, total_chunks: int,
                         answer_styles: List[str] = None, enable_dynamic_thinking: bool = True,
                         chat_id: Optional[str] = None, message_sequence: Optional[int] = None,
                         user_id: Optional[str] = None):
    """
    Celery chord callback task - combines all parallel chunk results and performs final synthesis
    This runs AFTER all parallel chunk tasks complete
    Line-by-line mirror from cmrs-poc/celery_tasks.py

    Now also saves the assistant message to chat history if chat_id is provided.
    """
    request_id = str(self.request.id)[:8]

    # Debug logging for chat history params
    print(f"🔍 [CHORD-{request_id}] Chat history params: chat_id={chat_id}, message_sequence={message_sequence}, user_id={user_id}")

    try:
        print(f"🎯 [CHORD-{request_id}] Combining results from {len(chunk_results)} parallel chunks")

        # Import stream manager
        from core.services.redis_stream_manager import RedisStreamManager
        from core.services.litellm_client import aggregate_usage
        stream_manager = RedisStreamManager()

        # Usage collector for synthesis call(s)
        usage_collector = []

        # Check for cancellation at the start of combining
        if is_query_cancelled(query_id):
            print(f"🛑 [CHORD-{request_id}] Query {query_id} was cancelled - skipping result combination")
            stream_manager.publish_message(query_id, 'complete', 'Query was cancelled')
            return {'status': 'cancelled', 'message': 'Query cancelled by user'}

        # Sort chunk results by chunk_index for proper sequential processing (exact copy from cmrs-poc)
        sorted_chunk_results = sorted(chunk_results, key=lambda x: x.get('chunk_index', 0) if x else 0)

        # Count cancelled chunks
        cancelled_chunks = sum(1 for r in chunk_results if r and r.get('cancelled', False))
        if cancelled_chunks > 0:
            print(f"🛑 [CHORD-{request_id}] {cancelled_chunks}/{len(chunk_results)} chunks were cancelled")

        # Filter successful results and track progress in correct order
        successful_results = []
        all_raw_data_items = []

        for sequential_index, result_data in enumerate(sorted_chunk_results, 1):
            # Skip cancelled chunks
            if result_data and result_data.get('cancelled', False):
                print(f"🛑 [CHORD-{request_id}] Skipping cancelled chunk {result_data.get('chunk_index', 'unknown')}")
                continue

            if result_data and not result_data.get('error', False):
                chunk_result = result_data.get('result', '')
                chunk_index = result_data.get('chunk_index', 0)
                chunk_uids = result_data.get('UIDs', [])
                worker_id = result_data.get('worker_id', 'unknown')
                processing_time = result_data.get('processing_time', 0)

                # Check for quota errors before adding to results
                if is_quota_error(chunk_result):
                    print(f"⚠️  [CHORD-{request_id}] Filtering out quota error chunk {chunk_index} from {worker_id} - not sending to frontend")
                    # Skip this chunk entirely - don't add to results or send to stream
                    continue

                successful_results.append(chunk_result)

                # Extract only UIDs that are actually mentioned in the answer
                mentioned_uids = extract_mentioned_uids(chunk_result, chunk_uids)

                # Create raw data item matching Streamlit format with mentioned UIDs only
                raw_data_item = {
                    "answer": chunk_result,
                    "UIDs": mentioned_uids  # Only UIDs mentioned in the answer, not all 800
                }
                all_raw_data_items.append(raw_data_item)

                print(f"📊 [CHORD-{request_id}] Chunk {chunk_index}: {len(chunk_uids)} total UIDs → {len(mentioned_uids)} mentioned UIDs (answer: {len(chunk_result)} chars)")

                print(f"✅ [CHORD-{request_id}] Processing chunk {chunk_index} from {worker_id} ({processing_time:.2f}s) [Sequential: {sequential_index}/{total_chunks}]")

                # Send raw data chunk to frontend in Streamlit-compatible format
                stream_manager.publish_message(
                    query_id,
                    'raw_data_chunk',
                    json.dumps(raw_data_item)
                )

                # Note: segment_progress is now published in real-time by each chunk task
            else:
                # Handle error case
                print(f"❌ [CHORD-{request_id}] Error in chunk {sequential_index}: {result_data.get('result', 'Unknown error') if result_data else 'No result'}")

        print(f"🎯 [CHORD-{request_id}] Successfully combined {len(successful_results)} chunk results")

        stream_manager.publish_message(query_id, 'analysis_complete',
                                     f'Processing completed: {len(successful_results)} data segments')

        # Send complete raw data collection in Streamlit-compatible format
        if all_raw_data_items:
            # Calculate total mentioned UIDs across all chunks
            total_mentioned_uids = sum(len(item.get('UIDs', [])) for item in all_raw_data_items)

            # Send the raw data array directly, matching Streamlit's format
            stream_manager.publish_message(query_id, 'raw_data_complete', json.dumps(all_raw_data_items))
            print(f"📊 [CHORD-{request_id}] Sent complete raw data: {len(all_raw_data_items)} chunks, {total_mentioned_uids} mentioned UIDs (from {num_rows} total records)")

        # Generate final synthesis if we have results
        final_answer = ""
        if successful_results:
            # Check for cancellation before synthesis (saves another Gemini API call)
            if is_query_cancelled(query_id):
                print(f"🛑 [CHORD-{request_id}] Query {query_id} cancelled before synthesis - skipping")
                stream_manager.publish_message(query_id, 'complete', 'Query was cancelled')
                return {'status': 'cancelled', 'message': 'Query cancelled before synthesis'}

            stream_manager.publish_message(query_id, 'answer_start', 'Generating final synthesis...')

            try:
                # Import synthesis function
                from core.services.ai_processing_service import stream_synthesis_with_gemini

                # Set default answer_styles if not provided
                if answer_styles is None:
                    answer_styles = ["CMRS Guidelines"]

                print(f"🔄 [CHORD-{request_id}] Starting synthesis streaming (model: {model}, styles: {answer_styles}, thinking: {enable_dynamic_thinking})...")
                # Capture the accumulated answer from synthesis
                final_answer = stream_synthesis_with_gemini(question, successful_results, query_id, stream_manager, model, answer_styles, enable_dynamic_thinking, usage_collector=usage_collector)
                print(f"✅ [CHORD-{request_id}] Synthesis streaming completed ({len(final_answer) if final_answer else 0} chars)")

            except Exception as e:
                print(f"⚠️ [CHORD-{request_id}] Synthesis error: {e}")
                final_answer = "Analysis completed based on processed data segments."
                stream_manager.publish_message(query_id, 'answer_chunk', final_answer)

        # Complete processing (exact pattern from cmrs-poc)
        total_time = time.time() - start_time
        print(f"✅ [CHORD-{request_id}] Processing completed in {total_time:.2f}s")

        # Run async status update in sync context
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(
                stream_manager.set_query_status(query_id, 'completed',
                                               total_time=total_time,
                                               created_at=time.time())
            )
        finally:
            loop.close()

        # Add buffer delay to ensure all answer chunks are delivered before completion event (exact copy from cmrs-poc)
        print(f"🔄 [CHORD-{request_id}] Adding 3-second buffer to ensure all answer chunks are delivered...")
        time.sleep(3.0)

        stream_manager.publish_message(query_id, 'complete', 'Production RAG processing completed successfully')

        # Save assistant message to chat history if chat_id is provided
        print(f"🔍 [CHORD-{request_id}] Checking save conditions: chat_id={chat_id}, message_sequence={message_sequence}, final_answer_len={len(final_answer) if final_answer else 0}")
        print(f"🔍 [CHORD-{request_id}] Condition values: bool(chat_id)={bool(chat_id)}, bool(message_sequence)={bool(message_sequence)}, bool(final_answer)={bool(final_answer)}")
        if chat_id and message_sequence and final_answer:
            try:
                from core.services.chat_service import ChatService

                # Create a fresh ChatService instance for each Celery task
                # to avoid asyncio event loop issues with singleton pattern
                chat_service = ChatService()

                # Run the async operation in a new event loop
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    # Collect usage from chunk results + synthesis
                    chunk_usage_list = [r.get("usage") for r in sorted_chunk_results if r and r.get("usage")]
                    all_usage = chunk_usage_list + usage_collector
                    rag_metadata = {
                                'model': model,
                                'processing_time': total_time,
                                'chunks_processed': len(successful_results),
                                'total_rows': num_rows,
                                'answer_styles': answer_styles,
                                # Store related data (UIDs per chunk) for display
                                'related_data': all_raw_data_items if all_raw_data_items else [],
                                'message_type': 'final_answer_with_related_data' if all_raw_data_items else 'text',
                    }
                    if all_usage:
                        rag_metadata.update(aggregate_usage(all_usage))
                    message_id = loop.run_until_complete(
                        chat_service.add_message(
                            chat_id=chat_id,
                            role='assistant',
                            content=final_answer,
                            sequence=message_sequence,
                            metadata=rag_metadata,
                        )
                    )
                    print(f"💾 [CHORD-{request_id}] Saved assistant message {message_id} to chat {chat_id} (seq={message_sequence}, related_data_chunks={len(all_raw_data_items) if all_raw_data_items else 0})")
                finally:
                    loop.close()
            except Exception as chat_error:
                print(f"⚠️ [CHORD-{request_id}] Failed to save assistant message to chat: {chat_error}")
                import traceback
                traceback.print_exc()
                # Don't fail the task - chat history is best-effort
        else:
            print(f"⚠️ [CHORD-{request_id}] NOT saving assistant message - conditions not met!")
            if not chat_id:
                print(f"   - chat_id is missing or None")
            if not message_sequence:
                print(f"   - message_sequence is 0 or None: {message_sequence}")
            if not final_answer:
                print(f"   - final_answer is empty or None")

        return {
            'status': 'completed',
            'total_time': total_time,
            'records_processed': num_rows,
            'chunks_processed': total_chunks,
            'successful_chunks': len(successful_results),
            'final_answer_length': len(final_answer) if final_answer else 0,
            'chat_id': chat_id
        }

    except Exception as e:
        error_msg = f"Chord callback error: {str(e)}"
        print(f"❌ [CHORD-{request_id}] {error_msg}")
        traceback.print_exc()

        # Run async error update in sync context
        try:
            stream_manager = RedisStreamManager()
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(
                    stream_manager.set_query_status(query_id, 'error', error=error_msg)
                )
            finally:
                loop.close()
        except:
            pass

        raise
