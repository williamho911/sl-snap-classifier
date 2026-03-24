"""
LLM Utilities for the LiteLLM client.

This module contains internal utilities for:
- Error handling and sanitization
- Model resolution and alias management
- API key management and rotation
- Message building for LLM requests
- Initialization management
"""

import logging
import os
import threading
from typing import Any, Dict, List, Optional

from core.config import config

logger = logging.getLogger(__name__)

# =============================================================================
# Constants
# =============================================================================

DEFAULT_MAX_RETRIES = 3
DEFAULT_BASE_DELAY = 2.0  # seconds

# =============================================================================
# Key Rotation State
# =============================================================================

_key_indices: Dict[str, int] = {}
_key_indices_lock = threading.Lock()

# =============================================================================
# Lazy Initialization State
# =============================================================================

_litellm_keys_initialized = False
_init_lock = threading.Lock()

# =============================================================================
# Error Handling
# =============================================================================


def sanitize_error_message(error: Exception) -> str:
    """Sanitize error messages to prevent leaking sensitive information.

    Removes API keys, internal paths, and other sensitive data from error messages.

    Args:
        error: The exception to sanitize

    Returns:
        A safe error message suitable for user display
    """
    error_str = str(error).lower()

    # Map known error patterns to user-friendly messages
    if any(x in error_str for x in ['429', 'quota', 'rate limit', 'resource_exhausted', 'too_many_requests']):
        return "Rate limit exceeded. Please try again in a moment."
    if any(x in error_str for x in ['401', 'unauthorized', 'invalid api key', 'authentication']):
        return "Authentication error. Please contact support."
    if any(x in error_str for x in ['403', 'forbidden', 'permission']):
        return "Permission denied. Please contact support."
    if any(x in error_str for x in ['404', 'not found', 'model not found']):
        return "The requested model is not available."
    if any(x in error_str for x in ['500', 'internal error', 'internal server error']):
        return "The AI service is temporarily unavailable. Please try again."
    if any(x in error_str for x in ['502', '503', '504', 'bad gateway', 'service unavailable', 'timeout']):
        return "The AI service is temporarily unavailable. Please try again."
    if 'context length' in error_str or 'token limit' in error_str:
        return "The request was too large. Please try with less data."

    # Generic fallback - don't expose raw error details
    return "An error occurred while processing your request. Please try again."


def is_rate_limit_error(error: Exception) -> bool:
    """Check if an error is a rate limit / quota error that should trigger key rotation.

    Args:
        error: The exception to check

    Returns:
        True if the error indicates rate limiting
    """
    error_str = str(error).lower()
    return any(x in error_str for x in [
        '429',
        'quota exceeded',
        'rate limit',
        'resource_exhausted',
        'too_many_requests',
    ])


def is_retryable_error(error: Exception) -> bool:
    """Check if an error is retryable (rate limit or transient server error).

    Args:
        error: The exception to check

    Returns:
        True if the error is retryable
    """
    error_str = str(error).lower()
    return any(x in error_str for x in [
        '429',
        'quota exceeded',
        'rate limit',
        'resource_exhausted',
        'too_many_requests',
        '500',
        'internal error',
        'internal server error',
        '502',
        '503',
        '504',
        'bad gateway',
        'service unavailable',
        'overloaded',
    ])


# =============================================================================
# API Key Management
# =============================================================================


def get_next_api_key(provider: str) -> Optional[str]:
    """Get the next API key for a provider using round-robin rotation.

    Thread-safe implementation using a lock to prevent race conditions
    in multi-threaded environments (e.g., Celery worker threads).

    Args:
        provider: Provider name (gemini, openrouter, openai, anthropic)

    Returns:
        Next API key or None if no keys available
    """
    keys = config.get_api_keys_for_provider(provider)
    if not keys:
        return None

    # Thread-safe round-robin rotation
    with _key_indices_lock:
        current_index = _key_indices.get(provider, 0)
        key = keys[current_index % len(keys)]
        _key_indices[provider] = (current_index + 1) % len(keys)

    return key


def setup_litellm_keys():
    """Configure LiteLLM with API keys from environment/config.

    Sets the first API key for each provider. Key rotation is handled
    per-request via get_next_api_key() and passed via api_key parameter.

    Note: This is called lazily on first use via ensure_initialized().

    Raises:
        ValueError: If no LLM provider API keys are configured
    """
    # Validate at least one provider is configured before proceeding
    config.validate_llm_providers()

    # Set first API key as environment variable for LiteLLM's default behavior
    # Actual rotation happens via api_key parameter in completion calls
    if config.gemini_api_keys:
        os.environ["GEMINI_API_KEY"] = config.gemini_api_keys[0]
    if config.openrouter_api_keys:
        os.environ["OPENROUTER_API_KEY"] = config.openrouter_api_keys[0]
    if config.openai_api_keys:
        os.environ["OPENAI_API_KEY"] = config.openai_api_keys[0]
    if config.anthropic_api_keys:
        os.environ["ANTHROPIC_API_KEY"] = config.anthropic_api_keys[0]

    # Vertex AI env vars needed by LiteLLM for the fine-tuned model
    os.environ.setdefault("VERTEXAI_PROJECT", config.VERTEXAI_PROJECT)
    os.environ.setdefault("VERTEXAI_LOCATION", config.VERTEXAI_LOCATION)

    available = config.get_available_providers()
    logger.info(f"LiteLLM initialized with providers: {', '.join(available)}")


def ensure_initialized():
    """Lazily initialize LiteLLM API keys on first use.

    Thread-safe initialization that only runs once.
    """
    global _litellm_keys_initialized
    if _litellm_keys_initialized:
        return

    with _init_lock:
        # Double-check after acquiring lock
        if _litellm_keys_initialized:
            return

        setup_litellm_keys()
        _litellm_keys_initialized = True


def reset_initialization():
    """Reset initialization state (primarily for testing).

    Warning: This is not thread-safe and should only be used in tests.
    """
    global _litellm_keys_initialized
    _litellm_keys_initialized = False


# =============================================================================
# Model Resolution
# =============================================================================


def get_provider_from_model(model: str) -> str:
    """Extract provider name from LiteLLM model string.

    Args:
        model: LiteLLM model string (e.g., "gemini/gemini-2.5-flash", "openrouter/anthropic/claude-3")

    Returns:
        Provider name (e.g., "gemini", "openrouter", "openai", "anthropic")
    """
    if "/" in model:
        return model.split("/")[0].lower()
    # Default to openai for models without provider prefix (e.g., "gpt-4-turbo")
    return "openai"


def get_default_model_for_provider(provider: str) -> str:
    """Get the default model for a provider.

    Args:
        provider: Provider name

    Returns:
        Default model ID for the provider
    """
    defaults = {
        "gemini": "gemini/gemini-2.5-flash",
        "openrouter": "openrouter/google/gemini-2.5-flash",
        "openai": "gpt-4-turbo",
        "anthropic": "anthropic/claude-3-5-sonnet-20241022",
    }
    return defaults.get(provider, "gemini/gemini-2.5-flash")


TUNED_MODEL_ID = "cmrs-classifier"
# LiteLLM model ID for provider routing only — the actual tuned endpoint
# is selected via api_base override in get_tuned_model_kwargs()
TUNED_MODEL_LITELLM = "vertex_ai_beta/gemini-2.5-flash"


def is_tuned_model(model_or_alias: str) -> bool:
    """Check if a model identifier refers to the Vertex AI fine-tuned model."""
    if model_or_alias == TUNED_MODEL_ID:
        return True
    # Check if this alias maps to the tuned model in MODEL_ALIASES
    models = config.MODEL_ALIASES.get(model_or_alias, [])
    return isinstance(models, list) and TUNED_MODEL_ID in models


def get_tuned_model_kwargs() -> dict:
    """Get extra kwargs needed for calling the fine-tuned model via LiteLLM.

    Returns:
        Dict with api_base for the Vertex AI tuned model endpoint.
    """
    return {"api_base": config.tuned_model_api_base}


def get_first_available_model(models: List[str]) -> Optional[str]:
    """Get the first model from a list whose provider is available.

    Args:
        models: List of model IDs in priority order

    Returns:
        First available model ID, or None if no providers available
    """
    for model in models:
        # Tuned model uses ADC, not API keys — always available
        if is_tuned_model(model):
            return model
        provider = get_provider_from_model(model)
        if config.is_provider_available(provider):
            return model

    return None


def resolve_single_model(model: str) -> str:
    """Resolve a single model string and check provider availability.

    Args:
        model: Model ID or raw model name

    Returns:
        Resolved model ID with fallback if needed
    """
    resolved = model

    # Already has provider prefix (e.g., "gemini/gemini-2.5-flash") - use as-is
    if "/" in model:
        resolved = model
    # Handle raw model names from frontend (e.g., "gemini-2.5-flash-lite")
    elif model.startswith("gemini-"):
        resolved = f"gemini/{model}"
    # Handle GPT models - use openrouter prefix if available, else direct OpenAI
    elif model.startswith("gpt-"):
        if config.is_provider_available("openrouter"):
            resolved = f"openrouter/openai/{model}"
        else:
            resolved = model  # Direct OpenAI

    # Check if provider is available
    provider = get_provider_from_model(resolved)
    if not config.is_provider_available(provider):
        # Try to find a fallback from available providers
        available_providers = config.get_available_providers()
        if available_providers:
            fallback = get_default_model_for_provider(available_providers[0])
            logger.info(f"Provider '{provider}' unavailable, using fallback {fallback} instead of {resolved}")
            return fallback
        else:
            raise ValueError(
                f"No LLM providers available for model '{resolved}'. "
                "Configure at least one provider API key in your .env file."
            )

    return resolved


def resolve_model_alias(model_or_alias: str) -> str:
    """Resolve a model alias to its LiteLLM model ID, with automatic fallback.

    Args:
        model_or_alias: Either a display name alias, raw model name, or direct LiteLLM model ID

    Returns:
        LiteLLM-compatible model ID (with proper provider prefix)
    """
    # Handle tuned model early — uses Vertex AI ADC, not API keys
    if is_tuned_model(model_or_alias):
        return TUNED_MODEL_LITELLM

    # Check if it's a display name alias in our config (e.g., "Basic" -> list of models)
    if model_or_alias in config.MODEL_ALIASES:
        models = config.MODEL_ALIASES[model_or_alias]
        # Handle both list format and legacy string format
        if isinstance(models, list):
            available = get_first_available_model(models)
            if available:
                # Tuned model resolved from alias list
                if is_tuned_model(available):
                    return TUNED_MODEL_LITELLM
                if available != models[0]:
                    logger.info(f"Using fallback model {available} for alias '{model_or_alias}'")
                return available
            # No provider available - raise clear error
            raise ValueError(
                f"No LLM provider available for alias '{model_or_alias}'. "
                f"Tried models: {', '.join(models)}. "
                "Configure at least one provider API key in your .env file."
            )
        else:
            # Legacy string format - resolve and check availability
            return resolve_single_model(models)

    # Not an alias, resolve as single model
    return resolve_single_model(model_or_alias)


def get_available_models() -> Dict[str, str]:
    """Get all available model aliases and their primary LiteLLM IDs.

    Returns:
        Dict mapping display names to primary LiteLLM model IDs
    """
    result = {}
    for alias, models in config.MODEL_ALIASES.items():
        if isinstance(models, list):
            result[alias] = models[0] if models else ""
        else:
            result[alias] = models
    return result


# =============================================================================
# Message Building
# =============================================================================


def build_messages(
    prompt: str,
    system_prompt: Optional[str] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    cache_system_prompt: bool = False,
    cache_ttl: Optional[str] = None,
    model: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Build messages array for LiteLLM completion.

    Args:
        prompt: User prompt/question
        system_prompt: Optional system instruction
        chat_history: Optional list of previous messages
        cache_system_prompt: Whether to add cache_control to the system prompt
        cache_ttl: Optional TTL for cached content (e.g., "3600s")
        model: Resolved model string, used to determine if provider supports caching

    Returns:
        List of message dicts for LiteLLM
    """
    messages = []

    if system_prompt:
        provider = get_provider_from_model(model) if model else None
        # Gemini and Anthropic both support cache_control on content blocks.
        # OpenAI uses automatic prefix caching (no annotation needed).
        # Gemini requires minimum 1,024 tokens (~4,096 chars) for explicit caching.
        min_chars = 4096 if provider == "gemini" else 0
        should_cache = (
            cache_system_prompt
            and provider in ("gemini", "anthropic")
            and len(system_prompt) >= min_chars
        )
        if should_cache:
            cache_ctrl: Dict[str, Any] = {"type": "ephemeral"}
            # Gemini respects custom TTL; Anthropic ignores it (fixed 5-min)
            if cache_ttl and provider == "gemini":
                cache_ctrl["ttl"] = cache_ttl
            messages.append({
                "role": "system",
                "content": [{
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": cache_ctrl,
                }],
            })
        else:
            messages.append({"role": "system", "content": system_prompt})

    if chat_history:
        messages.extend(chat_history)

    messages.append({"role": "user", "content": prompt})

    return messages


def _is_gemini_3(model: str) -> bool:
    """Check if a model is a Gemini 3 model.

    Args:
        model: Model string (e.g., "gemini/gemini-3-flash-preview")

    Returns:
        True if the model is a Gemini 3 variant
    """
    return "gemini-3" in model.lower()


def build_thinking_param(
    enable_thinking: bool = True,
    thinking_budget: Optional[int] = None,
    model: str = "",
) -> Optional[Dict[str, Any]]:
    """Build the litellm `thinking` parameter for Gemini models.

    Uses litellm's native `thinking` parameter (not extra_body) so litellm
    correctly maps it to the Gemini API's generationConfig.

    Args:
        enable_thinking: Whether to enable thinking/reasoning mode
        thinking_budget: Specific thinking budget (-1 for dynamic, 0 to disable, >0 for fixed).
            For Gemini 3 models, this is ignored in favor of thinking_level.
        model: Model name to determine provider-specific handling

    Returns:
        Dict for litellm's `thinking` param, or None to skip
    """
    provider = get_provider_from_model(model)

    if provider == "gemini":
        # Gemini 3+ — skip thinking config, model uses its default behavior
        if _is_gemini_3(model):
            return None

        # Gemini 2.5 and earlier use budget_tokens
        # Pro models REQUIRE thinking (budget > 0 or -1)
        # Flash models can disable thinking (budget = 0)
        if thinking_budget is not None:
            t_budget = thinking_budget
        elif "pro" in model.lower():
            t_budget = -1 if enable_thinking else 1024
        else:
            t_budget = -1 if enable_thinking else 0

        if t_budget == 0:
            return {"type": "disabled"}

        return {"type": "enabled", "budget_tokens": t_budget}

    return None


# Backward compatibility alias
def build_extra_body(
    enable_thinking: bool = True,
    thinking_budget: Optional[int] = None,
    model: str = "",
) -> Optional[Dict[str, Any]]:
    """Deprecated: use build_thinking_param instead."""
    return build_thinking_param(enable_thinking, thinking_budget, model)
