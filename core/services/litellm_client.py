"""
LiteLLM Client - Public API for LLM completions.

Provides a unified interface for calling various LLM providers (Gemini, OpenRouter,
OpenAI, Anthropic, etc.) through LiteLLM with built-in key rotation and retry support.

This module contains the public completion functions. Internal utilities
(error handling, model resolution, key management) are in llm_utils.py.
"""

import asyncio
import logging
import random
import time
from typing import AsyncGenerator, Dict, Generator, List, Optional, Tuple

import litellm
from litellm import acompletion, completion

from core.services.llm_utils import (
    # Constants
    DEFAULT_MAX_RETRIES,
    DEFAULT_BASE_DELAY,
    # Error handling
    sanitize_error_message,
    is_retryable_error,
    is_rate_limit_error,
    # Key management
    get_next_api_key,
    ensure_initialized,
    # Model resolution
    get_provider_from_model,
    resolve_model_alias,
    get_available_models,
    # Tuned model support
    is_tuned_model,
    get_tuned_model_kwargs,
    # Message building
    build_messages,
    build_extra_body,
    build_thinking_param,
)

logger = logging.getLogger(__name__)

# =============================================================================
# LiteLLM Configuration
# =============================================================================

# Suppress LiteLLM's verbose logging
litellm.suppress_debug_info = True
litellm.set_verbose = False

# Silence LiteLLM's internal logger (only show warnings and errors)
logging.getLogger("LiteLLM").setLevel(logging.WARNING)
logging.getLogger("litellm").setLevel(logging.WARNING)


# =============================================================================
# Cache Metrics Logging
# =============================================================================


def _extract_usage(response, model: str) -> Optional[dict]:
    """Extract token usage from a LiteLLM response."""
    usage = getattr(response, "usage", None)
    if not usage:
        return None
    return {
        "model": model,
        "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
        "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
        "total_tokens": getattr(usage, "total_tokens", 0) or 0,
    }


def _collect_usage(usage_data: Optional[dict], collector: Optional[list]) -> None:
    """Append usage data to collector if both are present."""
    if collector is not None and usage_data is not None:
        collector.append(usage_data)


def aggregate_usage(usage_collector: list) -> dict:
    """Sum token counts across multiple LLM calls for one message.

    Reads prompt_tokens/completion_tokens from LiteLLM responses but returns
    the canonical input_tokens/output_tokens keys used in DB storage.
    """
    input_total = sum(e.get("prompt_tokens", 0) for e in usage_collector if e)
    output_total = sum(e.get("completion_tokens", 0) for e in usage_collector if e)
    return {
        "input_tokens": input_total,
        "output_tokens": output_total,
        "total_tokens": input_total + output_total,
    }


def _log_cache_metrics(response, model: str) -> None:
    """Log Gemini context cache hit metrics from a LiteLLM response."""
    try:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        cached = getattr(usage, "cached_content_token_count", 0) or 0
        if cached == 0:
            # Also check prompt_tokens_details for providers that report there
            details = getattr(usage, "prompt_tokens_details", None)
            if details:
                cached = getattr(details, "cached_tokens", 0) or 0
        total = getattr(usage, "prompt_tokens", 0) or 0
        if cached > 0:
            logger.info(f"[CACHE] {cached:,}/{total:,} prompt tokens cached for {model}")
    except Exception:
        pass  # Never let cache logging break the main flow

# =============================================================================
# Re-exports for backward compatibility
# =============================================================================

# These are re-exported so existing imports continue to work
__all__ = [
    # Completion functions
    "llm_completion",
    "llm_acompletion",
    "llm_completion_stream",
    "llm_acompletion_stream",
    "llm_route_query",
    # Usage tracking
    "aggregate_usage",
    # Utilities (re-exported from llm_utils)
    "sanitize_error_message",
    "resolve_model_alias",
    "get_available_models",
    "get_provider_from_model",
    # For tests
    "_is_retryable_error",
    "_is_rate_limit_error",
    "_build_messages",
    "_build_extra_body",
]

# Aliases for backward compatibility with underscore-prefixed names
_is_retryable_error = is_retryable_error
_is_rate_limit_error = is_rate_limit_error
_build_messages = build_messages
_build_extra_body = build_extra_body

# =============================================================================
# Completion Functions
# =============================================================================


def llm_completion(
    model: str,
    prompt: str,
    system_prompt: Optional[str] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    temperature: float = 0.7,
    max_tokens: Optional[int] = None,
    response_format: Optional[Dict[str, str]] = None,
    enable_thinking: bool = True,
    thinking_budget: Optional[int] = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    cache_system_prompt: bool = False,
    cache_ttl: Optional[str] = None,
    usage_collector: Optional[list] = None,
    **kwargs,
) -> str:
    """Make a synchronous LLM completion call via LiteLLM.

    Includes automatic retry with key rotation on rate limit errors.

    Args:
        model: LiteLLM model ID or alias (e.g., "gemini/gemini-2.5-flash", "Fast")
        prompt: User prompt/question
        system_prompt: Optional system instruction
        chat_history: Optional list of previous messages
        temperature: Sampling temperature (0.0-2.0)
        max_tokens: Maximum tokens in response
        response_format: Response format (e.g., {"type": "json_object"})
        enable_thinking: Enable thinking/reasoning mode (Gemini)
        thinking_budget: Specific thinking budget for Gemini
        max_retries: Maximum retry attempts on rate limit errors (default: 3)
        cache_system_prompt: Whether to add cache_control to the system prompt (Gemini only)
        cache_ttl: Optional TTL for cached content (e.g., "3600s")
        **kwargs: Additional parameters passed to LiteLLM

    Returns:
        Generated text response
    """
    ensure_initialized()

    # Check if this is the fine-tuned model before resolving (need original name)
    _is_tuned = is_tuned_model(model)
    resolved_model = resolve_model_alias(model)

    if resolved_model == "auto":
        raise ValueError("Auto routing model must be handled by caller")

    messages = build_messages(
        prompt, system_prompt, chat_history,
        cache_system_prompt=cache_system_prompt,
        cache_ttl=cache_ttl,
        model=resolved_model,
    )
    thinking_param = build_thinking_param(enable_thinking, thinking_budget, resolved_model)
    provider = get_provider_from_model(resolved_model)

    last_error = None

    for attempt in range(max_retries + 1):
        # Get API key for this attempt (rotates on each retry)
        # Tuned model uses Vertex AI ADC — no API key needed
        api_key = None if _is_tuned else get_next_api_key(provider)

        try:
            call_kwargs = dict(
                model=resolved_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
                api_key=api_key,
                **kwargs,
            )
            # Inject api_base for fine-tuned Vertex AI model
            if _is_tuned:
                call_kwargs.update(get_tuned_model_kwargs())
            if thinking_param:
                call_kwargs["thinking"] = thinking_param
            response = completion(**call_kwargs)

            _log_cache_metrics(response, resolved_model)
            _collect_usage(_extract_usage(response, resolved_model), usage_collector)
            return response.choices[0].message.content or ""

        except Exception as e:
            last_error = e

            if is_retryable_error(e) and attempt < max_retries:
                # Exponential backoff with jitter
                delay = DEFAULT_BASE_DELAY * (2 ** attempt) + random.uniform(0, 1)
                logger.warning(
                    f"LiteLLM completion error (attempt {attempt + 1}/{max_retries + 1}), "
                    f"retrying with next key in {delay:.1f}s: {sanitize_error_message(e)}"
                )
                time.sleep(delay)
                continue
            else:
                logger.error(f"LiteLLM completion error for model {resolved_model}: {e}")
                raise

    # Should not reach here, but just in case
    if last_error:
        raise last_error
    raise RuntimeError("Unexpected error in llm_completion")


async def llm_acompletion(
    model: str,
    prompt: str,
    system_prompt: Optional[str] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    temperature: float = 0.7,
    max_tokens: Optional[int] = None,
    response_format: Optional[Dict[str, str]] = None,
    enable_thinking: bool = True,
    thinking_budget: Optional[int] = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    cache_system_prompt: bool = False,
    cache_ttl: Optional[str] = None,
    usage_collector: Optional[list] = None,
    **kwargs,
) -> str:
    """Make an asynchronous LLM completion call via LiteLLM.

    Includes automatic retry with key rotation on rate limit errors.

    Args:
        model: LiteLLM model ID or alias
        prompt: User prompt/question
        system_prompt: Optional system instruction
        chat_history: Optional list of previous messages
        temperature: Sampling temperature (0.0-2.0)
        max_tokens: Maximum tokens in response
        response_format: Response format (e.g., {"type": "json_object"})
        enable_thinking: Enable thinking/reasoning mode (Gemini)
        thinking_budget: Specific thinking budget for Gemini
        max_retries: Maximum retry attempts on rate limit errors (default: 3)
        cache_system_prompt: Whether to add cache_control to the system prompt (Gemini only)
        cache_ttl: Optional TTL for cached content (e.g., "3600s")
        **kwargs: Additional parameters passed to LiteLLM

    Returns:
        Generated text response
    """
    ensure_initialized()

    _is_tuned = is_tuned_model(model)
    resolved_model = resolve_model_alias(model)

    if resolved_model == "auto":
        raise ValueError("Auto routing model must be handled by caller")

    messages = build_messages(
        prompt, system_prompt, chat_history,
        cache_system_prompt=cache_system_prompt,
        cache_ttl=cache_ttl,
        model=resolved_model,
    )
    thinking_param = build_thinking_param(enable_thinking, thinking_budget, resolved_model)
    provider = get_provider_from_model(resolved_model)

    last_error = None

    for attempt in range(max_retries + 1):
        api_key = None if _is_tuned else get_next_api_key(provider)

        try:
            call_kwargs = dict(
                model=resolved_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
                api_key=api_key,
                **kwargs,
            )
            if _is_tuned:
                call_kwargs.update(get_tuned_model_kwargs())
            if thinking_param:
                call_kwargs["thinking"] = thinking_param
            response = await acompletion(**call_kwargs)

            _log_cache_metrics(response, resolved_model)
            _collect_usage(_extract_usage(response, resolved_model), usage_collector)
            return response.choices[0].message.content or ""

        except Exception as e:
            last_error = e

            if is_retryable_error(e) and attempt < max_retries:
                # Exponential backoff with jitter
                delay = DEFAULT_BASE_DELAY * (2 ** attempt) + random.uniform(0, 1)
                logger.warning(
                    f"LiteLLM async completion error (attempt {attempt + 1}/{max_retries + 1}), "
                    f"retrying with next key in {delay:.1f}s: {sanitize_error_message(e)}"
                )
                await asyncio.sleep(delay)
                continue
            else:
                logger.error(f"LiteLLM async completion error for model {resolved_model}: {e}")
                raise

    # Should not reach here, but just in case
    if last_error:
        raise last_error
    raise RuntimeError("Unexpected error in llm_acompletion")


def llm_completion_stream(
    model: str,
    prompt: str,
    system_prompt: Optional[str] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    temperature: float = 0.7,
    max_tokens: Optional[int] = None,
    enable_thinking: bool = True,
    thinking_budget: Optional[int] = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    cache_system_prompt: bool = False,
    cache_ttl: Optional[str] = None,
    usage_collector: Optional[list] = None,
    **kwargs,
) -> Generator[str, None, None]:
    """Make a synchronous streaming LLM completion call via LiteLLM.

    Includes automatic retry with key rotation on rate limit errors.

    Args:
        model: LiteLLM model ID or alias
        prompt: User prompt/question
        system_prompt: Optional system instruction
        chat_history: Optional list of previous messages
        temperature: Sampling temperature (0.0-2.0)
        max_tokens: Maximum tokens in response
        enable_thinking: Enable thinking/reasoning mode (Gemini)
        thinking_budget: Specific thinking budget for Gemini
        max_retries: Maximum retry attempts on rate limit errors (default: 3)
        cache_system_prompt: Whether to add cache_control to the system prompt (Gemini only)
        cache_ttl: Optional TTL for cached content (e.g., "3600s")
        **kwargs: Additional parameters passed to LiteLLM

    Yields:
        Text chunks as they're generated
    """
    ensure_initialized()

    _is_tuned = is_tuned_model(model)
    resolved_model = resolve_model_alias(model)

    if resolved_model == "auto":
        raise ValueError("Auto routing model must be handled by caller")

    messages = build_messages(
        prompt, system_prompt, chat_history,
        cache_system_prompt=cache_system_prompt,
        cache_ttl=cache_ttl,
        model=resolved_model,
    )
    thinking_param = build_thinking_param(enable_thinking, thinking_budget, resolved_model)
    provider = get_provider_from_model(resolved_model)

    last_error = None

    for attempt in range(max_retries + 1):
        api_key = None if _is_tuned else get_next_api_key(provider)

        try:
            call_kwargs = dict(
                model=resolved_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
                api_key=api_key,
                **kwargs,
            )
            if _is_tuned:
                call_kwargs.update(get_tuned_model_kwargs())
            if thinking_param:
                call_kwargs["thinking"] = thinking_param
            if usage_collector is not None:
                existing = call_kwargs.get("stream_options") or {}
                call_kwargs["stream_options"] = {**existing, "include_usage": True}
            response = completion(**call_kwargs)

            stream_usage = None
            for chunk in response:
                # Capture usage from the final stream chunk
                if usage_collector is not None:
                    chunk_usage = getattr(chunk, "usage", None)
                    if chunk_usage:
                        stream_usage = chunk_usage
                if not chunk.choices:
                    continue
                delta = getattr(chunk.choices[0], 'delta', None)
                if delta is None:
                    continue
                content = getattr(delta, 'content', None)
                if content:
                    yield content

            # Collect usage after stream completes
            if usage_collector is not None and stream_usage:
                usage_data = {
                    "model": resolved_model,
                    "prompt_tokens": getattr(stream_usage, "prompt_tokens", 0) or 0,
                    "completion_tokens": getattr(stream_usage, "completion_tokens", 0) or 0,
                    "total_tokens": getattr(stream_usage, "total_tokens", 0) or 0,
                }
                usage_collector.append(usage_data)

            # If we get here, streaming completed successfully
            return

        except Exception as e:
            last_error = e

            if is_retryable_error(e) and attempt < max_retries:
                # Exponential backoff with jitter
                delay = DEFAULT_BASE_DELAY * (2 ** attempt) + random.uniform(0, 1)
                logger.warning(
                    f"LiteLLM streaming error (attempt {attempt + 1}/{max_retries + 1}), "
                    f"retrying with next key in {delay:.1f}s: {sanitize_error_message(e)}"
                )
                time.sleep(delay)
                continue
            else:
                logger.error(f"LiteLLM streaming error for model {resolved_model}: {e}")
                raise

    # Should not reach here, but just in case
    if last_error:
        raise last_error


async def llm_acompletion_stream(
    model: str,
    prompt: str,
    system_prompt: Optional[str] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    temperature: float = 0.7,
    max_tokens: Optional[int] = None,
    enable_thinking: bool = True,
    thinking_budget: Optional[int] = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    cache_system_prompt: bool = False,
    cache_ttl: Optional[str] = None,
    usage_collector: Optional[list] = None,
    **kwargs,
) -> AsyncGenerator[str, None]:
    """Make an asynchronous streaming LLM completion call via LiteLLM.

    Includes automatic retry with key rotation on rate limit errors.

    Args:
        model: LiteLLM model ID or alias
        prompt: User prompt/question
        system_prompt: Optional system instruction
        chat_history: Optional list of previous messages
        temperature: Sampling temperature (0.0-2.0)
        max_tokens: Maximum tokens in response
        enable_thinking: Enable thinking/reasoning mode (Gemini)
        thinking_budget: Specific thinking budget for Gemini
        max_retries: Maximum retry attempts on rate limit errors (default: 3)
        cache_system_prompt: Whether to add cache_control to the system prompt (Gemini only)
        cache_ttl: Optional TTL for cached content (e.g., "3600s")
        **kwargs: Additional parameters passed to LiteLLM

    Yields:
        Text chunks as they're generated
    """
    ensure_initialized()

    _is_tuned = is_tuned_model(model)
    resolved_model = resolve_model_alias(model)

    if resolved_model == "auto":
        raise ValueError("Auto routing model must be handled by caller")

    messages = build_messages(
        prompt, system_prompt, chat_history,
        cache_system_prompt=cache_system_prompt,
        cache_ttl=cache_ttl,
        model=resolved_model,
    )
    thinking_param = build_thinking_param(enable_thinking, thinking_budget, resolved_model)
    provider = get_provider_from_model(resolved_model)

    last_error = None

    for attempt in range(max_retries + 1):
        api_key = None if _is_tuned else get_next_api_key(provider)

        try:
            call_kwargs = dict(
                model=resolved_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
                api_key=api_key,
                **kwargs,
            )
            if _is_tuned:
                call_kwargs.update(get_tuned_model_kwargs())
            if thinking_param:
                call_kwargs["thinking"] = thinking_param
            if usage_collector is not None:
                existing = call_kwargs.get("stream_options") or {}
                call_kwargs["stream_options"] = {**existing, "include_usage": True}
            response = await acompletion(**call_kwargs)

            stream_usage = None
            async for chunk in response:
                # Capture usage from the final stream chunk
                if usage_collector is not None:
                    chunk_usage = getattr(chunk, "usage", None)
                    if chunk_usage:
                        stream_usage = chunk_usage
                if not chunk.choices:
                    continue
                delta = getattr(chunk.choices[0], 'delta', None)
                if delta is None:
                    continue
                content = getattr(delta, 'content', None)
                if content:
                    yield content

            # Collect usage after stream completes
            if usage_collector is not None and stream_usage:
                usage_data = {
                    "model": resolved_model,
                    "prompt_tokens": getattr(stream_usage, "prompt_tokens", 0) or 0,
                    "completion_tokens": getattr(stream_usage, "completion_tokens", 0) or 0,
                    "total_tokens": getattr(stream_usage, "total_tokens", 0) or 0,
                }
                usage_collector.append(usage_data)

            # If we get here, streaming completed successfully
            return

        except Exception as e:
            last_error = e

            if is_retryable_error(e) and attempt < max_retries:
                # Exponential backoff with jitter
                delay = DEFAULT_BASE_DELAY * (2 ** attempt) + random.uniform(0, 1)
                logger.warning(
                    f"LiteLLM async streaming error (attempt {attempt + 1}/{max_retries + 1}), "
                    f"retrying with next key in {delay:.1f}s: {sanitize_error_message(e)}"
                )
                await asyncio.sleep(delay)
                continue
            else:
                logger.error(f"LiteLLM async streaming error for model {resolved_model}: {e}")
                raise

    # Should not reach here, but just in case
    if last_error:
        raise last_error


# =============================================================================
# Query Routing
# =============================================================================


def llm_route_query(
    user_query: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
    usage_collector: Optional[list] = None,
) -> Tuple[str, str, str, str, bool]:
    """Route a query to the appropriate model based on complexity.

    Uses a fast/lite model to analyze query complexity and determine routing.

    Args:
        user_query: The user's question/prompt
        chat_history: Optional conversation history

    Returns:
        Tuple of (model_id, model_alias, complexity_reason, data_reason, requires_data)
    """
    ensure_initialized()

    # Use the fastest available model for routing
    # Try gemini first, fall back to other providers
    router_model = resolve_model_alias("Basic")  # This will auto-fallback if gemini unavailable

    is_first_question = not chat_history or len(chat_history) == 0
    history_context = ""
    if not is_first_question and chat_history:
        relevant_history = chat_history[-4:]
        history_context = "\n".join(
            [f"{m['role']}: {str(m.get('content', ''))[:200]}..." for m in relevant_history]
        )

    system_prompt = f"""Analyze the user query to determine complexity and data requirements.

    1. Complexity Level (select one):
       - 'complex': Deep reasoning, synthesis, creative writing, high-stakes tasks.
       - 'medium': Standard retrieval, summarization, moderate formatting.
       - 'simple': Basic lookups, greetings, short queries.

    2. Data Requirement (True/False):
       - True: Queries requiring retrieval from the dataset.
       - False: Greetings, formatting changes, summarization of previous answer.

    Context:
    Recent History:
    {history_context}

    Query: {user_query}

    Respond in format: level|data_needed(True/False)|Complexity Reason (max 5 words)|Data Reason (max 5 words)
    Example: simple|False|Basic greeting|No new data needed
    """

    try:
        response = llm_completion(
            model=router_model,
            prompt=system_prompt,
            temperature=0.0,
            enable_thinking=False,
            thinking_budget=0,
            usage_collector=usage_collector,
        )

        response_text = response.strip() if response else "complex|True|Defaulting|Defaulting"

        parts = response_text.split("|")
        if len(parts) >= 4:
            complexity = parts[0].strip().lower()
            data_needed_str = parts[1].strip().lower()
            complexity_reason = parts[2].strip()
            data_reason = parts[3].strip()
            requires_data = "true" in data_needed_str
        else:
            complexity = "complex"
            complexity_reason = "Parsing error"
            data_reason = "Parsing error"
            requires_data = True

    except Exception as e:
        logger.error(f"Routing Error: {e}")
        complexity = "complex"
        complexity_reason = "Routing error"
        data_reason = "Routing error"
        requires_data = True

    # Map complexity to model (using resolve_model_alias for automatic fallback)
    if "simple" in complexity:
        model = resolve_model_alias("Basic")
        return model, "Basic", complexity_reason, data_reason, requires_data
    elif "medium" in complexity:
        model = resolve_model_alias("Fast")
        return model, "Fast", complexity_reason, data_reason, requires_data
    else:
        model = resolve_model_alias("Thinking")
        return model, "Thinking", complexity_reason, data_reason, requires_data
