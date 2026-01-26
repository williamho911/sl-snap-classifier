#!/usr/bin/env python3
"""
AI processing service for cmrs-classifier
Uses LiteLLM for unified multi-provider LLM access.
"""

import asyncio
import random
import time
from typing import List, Dict, Any, Optional, Tuple
import logging

from core.config import config
from core.services.litellm_client import (
    llm_completion,
    llm_acompletion,
    llm_completion_stream,
    llm_route_query,
    resolve_model_alias,
    get_available_models,
)

logger = logging.getLogger(__name__)

# Database configuration
UID_COLUMN = "uid"
SENTIMENT_COLUMN = "sentiment_classification"
CATEGORY_CLASSIFICATION_COLUMN = "category_classification"
PRODUCT_CLASSIFICATION_COLUMN = "product_classification"

# Model aliases - now fetched from config via litellm_client
MODEL_ALIASES = get_available_models()

# CMRS Guidelines prompt
CMRS_GUIDELINES = """
---

### Default answering style (use when no specific style clearly fits)
- Executive summary: headline number/trend (e.g., "Mentions increased ~40% in March vs Jan"), the main insight, and a clear implication for the brand/product.
- Trend (data observation): report approximate numerical changes or comparisons using `~` before numbers unless the user requests exact values.
- Insight: explain the likely drivers behind the trend.
- Implication: translate findings into business or brand recommendations.
- Reference snippets: include a few short anonymized quotes (keep them brief).
- Suggested next questions: prefer to end with consultative forward-looking questions to guide next steps.

---

### Style guidelines (preferences)
- Prefer to be concise, structured, and client-ready unless the user asks otherwise.
- Prefer to tell a clear story: **data → insight → implication**.
- Prefer to use approximate values with `~` for clarity; provide exact figures only when asked.
- Prefer short, consultative suggested questions that help the client decide next steps.

---

### Specific answering styles (examples / templates to follow or adapt)

**Sentiment Trend** - Overall sentiment trend: [upward / downward / stable].
- Breakdown: [~X% positive, ~Y% negative, ~Z% neutral].
- Key events influencing changes.
- Implication for brand/product.

**Volume Trends / Peaks** - Why mentions peaked and when.
- Activity trend over the chosen period.
- Month-on-month or year-on-year changes (use `~` for approximations).
- Implication: reputational risk or momentum to leverage.

**Crisis / Negative Event** - What triggered the negative spike.
- Main complaints or pain points.
- Share of negative sentiment (approximate).
- How the issue evolved and implications / suggested responses.

**Topics / Themes** - Top recurring themes and how they map to strategic pillars (Brand, Product, Customer).
- Link sentiment to each theme.
- Implication: areas to promote or fix.

**Competitor Benchmarking** - Share of voice (brand vs competitors).
- Sentiment comparison (use `~` for approximations).
- Who leads and why; key differences.
- Implication: positioning opportunities or risks.

---

### Operational notes
- Use `~` before numbers and prefer approximate values by default; provide exact numbers only if the user explicitly requests them.
- When showing code, display the code block first, then provide explanation after.
- When asked to proofread, only correct grammar and other important errors; keep the original text unchanged unless correcting is necessary, and do not add commentary.
- Prefer to combine or adapt templates when a user question spans multiple categories; ask clarifying questions only when essential to deliver an accurate response.

---

### Reminder
The **Default answering style** and **Style guidelines** at the top are the baseline preference. Prefer to follow them unless the user's request or context calls for a different approach.
"""


def determine_model_complexity_and_route(user_query: str, chat_history: List[Dict]) -> Tuple[str, str, str, str, bool]:
    """
    Auto Routing function - Analyzes query complexity and data requirement using Flash Lite.
    Returns: (model_id, model_alias, complexity_reason, data_reason, requires_data)

    Uses LiteLLM's unified interface for routing.
    """
    return llm_route_query(user_query, chat_history)


async def process_chunk_with_ai(chunk_data: List[Dict[str, Any]], chunk_idx: int,
                               question: str, model_name: str = "gemini/gemini-2.5-flash",
                               enable_dynamic_thinking: bool = True) -> str:
    """Process a single chunk with AI model with timeout protection via LiteLLM."""
    try:
        # Set conservative timeout: 30 seconds (includes retry delays)
        return await asyncio.wait_for(
            _process_chunk_with_ai_internal(chunk_data, chunk_idx, question, model_name, enable_dynamic_thinking),
            timeout=30
        )
    except asyncio.TimeoutError:
        logger.error(f"[CHUNK-{chunk_idx}] Timeout after 30 seconds (including retries)")
        return f"Error processing chunk {chunk_idx + 1}: Timeout after retries"
    except Exception as e:
        logger.error(f"Chunk {chunk_idx} processing error: {e}")
        return f"Error processing chunk {chunk_idx + 1}: {str(e)}"


async def _process_chunk_with_ai_internal(chunk_data: List[Dict[str, Any]], chunk_idx: int,
                                         question: str, model_name: str,
                                         enable_dynamic_thinking: bool = True) -> str:
    """Internal chunk processing function using LiteLLM."""
    # Resolve model alias to LiteLLM model ID
    resolved_model = resolve_model_alias(model_name)

    # Conservative retry configuration
    max_retries = 1  # 1 retry (2 total attempts)
    base_delay = 5   # 5 seconds base delay

    # Prepare data once (outside retry loop)
    cols_to_send = [UID_COLUMN, 'comment_message', SENTIMENT_COLUMN]
    csv_rows = []

    for row in chunk_data:
        csv_row = [str(row.get(col, '')) for col in cols_to_send if col in row]
        csv_rows.append(','.join(csv_row))

    chunk_csv = '\n'.join(csv_rows)

    # Create system prompt
    system_prompt = f"""Analyze this data segment and answer the user's question: {question}

Provide a concise analysis based on the data provided. Include specific UIDs when referencing data points.

Data:
{chunk_csv}"""

    # Determine thinking budget based on model
    if "-no-thinking" in model_name:
        enable_thinking = False
        thinking_budget = 0
    elif "pro" in model_name.lower():
        # Pro models require thinking - use 1024 as minimum when disabled, -1 for dynamic
        enable_thinking = enable_dynamic_thinking
        thinking_budget = -1 if enable_dynamic_thinking else 1024
    else:
        # Flash/Flash-lite models can disable thinking
        enable_thinking = enable_dynamic_thinking
        thinking_budget = -1 if enable_dynamic_thinking else 0

    # Retry loop
    for attempt in range(max_retries + 1):
        try:
            response = await llm_acompletion(
                model=resolved_model,
                prompt=question,
                system_prompt=system_prompt,
                temperature=0.7,
                enable_thinking=enable_thinking,
                thinking_budget=thinking_budget,
            )

            return response if response else f"No response for chunk {chunk_idx + 1}"

        except Exception as e:
            error_str = str(e).lower()

            # Check if it's a retryable error
            is_retryable_error = any([
                '429' in error_str,
                'quota exceeded' in error_str,
                'rate limit' in error_str,
                'resource_exhausted' in error_str,
                'too_many_requests' in error_str,
                '500' in error_str and 'internal error' in error_str,
                'an internal error has occurred' in error_str,
                'internal server error' in error_str
            ])

            if is_retryable_error and attempt < max_retries:
                delay = base_delay * (2 ** attempt) + random.uniform(0, 2)
                error_type = "500 internal" if "500" in error_str else "429 quota"
                print(f"[CHUNK-{chunk_idx}] {error_type} error, retry {attempt + 1}/{max_retries} in {delay:.1f}s")
                await asyncio.sleep(delay)
                continue
            else:
                if attempt == max_retries:
                    print(f"[CHUNK-{chunk_idx}] Max retries reached, giving up: {str(e)[:100]}...")
                else:
                    print(f"[CHUNK-{chunk_idx}] Non-retryable error: {str(e)[:100]}...")

                return f"Error processing chunk {chunk_idx + 1}: {str(e)}"

    return f"Error processing chunk {chunk_idx + 1}: Max retries exceeded"


async def synthesize_results_with_gemini(question: str, chunk_results: List[str],
                                        model_name: str = "gemini/gemini-2.5-flash",
                                        enable_dynamic_thinking: bool = True) -> str:
    """Synthesize final answer from chunk results using LiteLLM."""
    try:
        if not chunk_results:
            return "No results to synthesize."

        combined_analysis = "\n\n".join([f"Segment {i+1}: {result}" for i, result in enumerate(chunk_results)])

        synthesis_prompt = f"""Based on all the analysis segments below, provide a comprehensive final answer to: {question}

Synthesize the key insights, patterns, and findings across all segments. Provide a well-structured summary.

Analysis Segments:
{combined_analysis}"""

        # Resolve model and determine thinking settings
        resolved_model = resolve_model_alias(model_name)

        if "-no-thinking" in model_name:
            enable_thinking = False
            thinking_budget = 0
        elif "pro" in model_name.lower():
            enable_thinking = enable_dynamic_thinking
            thinking_budget = -1 if enable_dynamic_thinking else 1024
        else:
            enable_thinking = enable_dynamic_thinking
            thinking_budget = -1 if enable_dynamic_thinking else 0

        response = await llm_acompletion(
            model=resolved_model,
            prompt=synthesis_prompt,
            temperature=0.5,
            enable_thinking=enable_thinking,
            thinking_budget=thinking_budget,
        )

        return response if response else "Unable to generate final synthesis."

    except Exception as e:
        logger.error(f"Synthesis error: {e}")
        return f"Error in final synthesis: {str(e)}"


def stream_synthesis_with_gemini(question: str, chunk_results: List[str], query_id: str,
                                stream_manager, model_name: str = "gemini/gemini-2.5-flash",
                                answer_styles: List[str] = None,
                                enable_dynamic_thinking: bool = True) -> str:
    """
    Stream synthesis results in real-time chunks with retry logic and CMRS Guidelines support.

    Uses LiteLLM for unified provider access with streaming support.

    Returns:
        The accumulated full answer text for saving to chat history.
    """
    if answer_styles is None:
        answer_styles = ["CMRS Guidelines"]

    accumulated_answer = ""

    if not chunk_results:
        no_results_msg = "No results to synthesize."
        stream_manager.publish_message(query_id, 'answer_chunk', no_results_msg)
        return no_results_msg

    combined_analysis = "\n\n".join([f"Segment {i+1}: {result}" for i, result in enumerate(chunk_results)])

    # Base synthesis prompt
    synthesis_prompt = f"""Based on all the analysis segments below, provide a comprehensive final answer to: {question}

Synthesize the key insights, patterns, and findings across all segments. Provide a well-structured business report.
- Important: ALWAYS format the response as clear, nice-to-read Markdown. Use short paragraphs; helpful headings (###); bold for key points; and bullet lists or tables when appropriate. Keep it concise and skimmable.

Analysis Segments:
{combined_analysis}"""

    # Add CMRS Guidelines if selected
    if "CMRS Guidelines" in answer_styles:
        synthesis_prompt = f"**YOUR PRIMARY OBJECTIVE IS TO FOLLOW THESE GUIDELINES TO STRUCTURE YOUR ANSWER:**\n{CMRS_GUIDELINES}\n\n---\n\n{synthesis_prompt}"

    # Retry configuration
    max_retries = 3
    base_delay = 30

    # Resolve model and determine thinking settings
    resolved_model = resolve_model_alias(model_name)

    if "-no-thinking" in model_name:
        enable_thinking = False
        thinking_budget = 0
    elif "pro" in model_name.lower():
        enable_thinking = enable_dynamic_thinking
        thinking_budget = -1 if enable_dynamic_thinking else 1024
    else:
        enable_thinking = enable_dynamic_thinking
        thinking_budget = -1 if enable_dynamic_thinking else 0

    # Retry loop
    for attempt in range(max_retries + 1):
        try:
            print(f"[SYNTHESIS] Attempt {attempt + 1}/{max_retries + 1} for model {resolved_model}")

            # Try streaming
            try:
                chunk_index = 1
                for text_chunk in llm_completion_stream(
                    model=resolved_model,
                    prompt=synthesis_prompt,
                    temperature=0.5,
                    enable_thinking=enable_thinking,
                    thinking_budget=thinking_budget,
                ):
                    accumulated_answer += text_chunk
                    stream_manager.publish_message(
                        query_id,
                        'answer_chunk',
                        text_chunk,
                        chunk_index=chunk_index
                    )
                    chunk_index += 1

                print(f"[SYNTHESIS] Streaming synthesis completed successfully")
                return accumulated_answer

            except Exception as streaming_error:
                print(f"[SYNTHESIS] Streaming failed, trying non-streaming: {streaming_error}")
                # Fallback to non-streaming
                response = llm_completion(
                    model=resolved_model,
                    prompt=synthesis_prompt,
                    temperature=0.5,
                    enable_thinking=enable_thinking,
                    thinking_budget=thinking_budget,
                )
                if response:
                    accumulated_answer = response
                    chunk_size = 100
                    chunk_index = 1

                    for i in range(0, len(response), chunk_size):
                        chunk_text = response[i:i + chunk_size]
                        stream_manager.publish_message(
                            query_id,
                            'answer_chunk',
                            chunk_text,
                            chunk_index=chunk_index
                        )
                        chunk_index += 1

                    print(f"[SYNTHESIS] Non-streaming synthesis completed successfully")
                    return accumulated_answer

        except Exception as e:
            error_str = str(e).lower()

            is_retryable = any([
                '429' in error_str,
                '500' in error_str,
                'quota exceeded' in error_str,
                'rate limit' in error_str,
                'resource_exhausted' in error_str,
                'too_many_requests' in error_str,
                'internal error' in error_str,
                'service unavailable' in error_str,
                'overloaded' in error_str
            ])

            if is_retryable and attempt < max_retries:
                delay = base_delay * (2 ** attempt)
                print(f"[SYNTHESIS] Retry {attempt + 1}/{max_retries} in {delay}s due to: {str(e)[:50]}...")
                time.sleep(delay)
                continue
            else:
                error_message = f"Synthesis failed after {attempt + 1} attempts: {str(e)[:100]}"
                print(f"[SYNTHESIS] {error_message}")

                fallback_msg = f"Analysis completed based on processed data segments. (Synthesis error: {str(e)[:50]})"
                stream_manager.publish_message(query_id, 'answer_chunk', fallback_msg)
                return fallback_msg

    fallback_msg = "Analysis completed based on processed data segments."
    stream_manager.publish_message(query_id, 'answer_chunk', fallback_msg)
    return fallback_msg
