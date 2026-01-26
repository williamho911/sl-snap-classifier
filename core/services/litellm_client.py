"""
LiteLLM Client Wrapper for unified multi-provider LLM access.

Provides a unified interface for calling various LLM providers (Gemini, OpenRouter,
OpenAI, Anthropic, etc.) through LiteLLM with built-in key rotation support.
"""

import asyncio
import logging
import os
from typing import Any, AsyncGenerator, Dict, Generator, List, Optional, Union

import litellm
from litellm import acompletion, completion

from core.config import config

logger = logging.getLogger(__name__)

# Suppress LiteLLM's verbose logging
litellm.suppress_debug_info = True

# Key rotation state (simple round-robin)
_key_indices: Dict[str, int] = {}


def _get_next_api_key(provider: str) -> Optional[str]:
    """Get the next API key for a provider using round-robin rotation.

    Args:
        provider: Provider name (gemini, openrouter, openai, anthropic)

    Returns:
        Next API key or None if no keys available
    """
    keys = config.get_api_keys_for_provider(provider)
    if not keys:
        return None

    # Round-robin rotation
    current_index = _key_indices.get(provider, 0)
    key = keys[current_index % len(keys)]
    _key_indices[provider] = (current_index + 1) % len(keys)

    return key


def _setup_litellm_keys():
    """Configure LiteLLM with API keys from environment/config.

    Sets the first API key for each provider. Key rotation is handled
    per-request via _get_next_api_key() and passed via api_key parameter.
    """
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


# Initialize keys on module load
_setup_litellm_keys()


def get_provider_from_model(model: str) -> str:
    """Extract provider name from LiteLLM model string.

    Args:
        model: LiteLLM model string (e.g., "gemini/gemini-2.5-flash", "openrouter/anthropic/claude-3")

    Returns:
        Provider name (e.g., "gemini", "openrouter", "openai")
    """
    if "/" in model:
        return model.split("/")[0].lower()
    # Default to openai for models without provider prefix
    return "openai"


def resolve_model_alias(model_or_alias: str) -> str:
    """Resolve a model alias to its LiteLLM model ID.

    Args:
        model_or_alias: Either a display name alias, raw model name, or direct LiteLLM model ID

    Returns:
        LiteLLM-compatible model ID (with proper provider prefix)
    """
    # Already has provider prefix (e.g., "gemini/gemini-2.5-flash") - return as-is
    if "/" in model_or_alias:
        return model_or_alias

    # Check if it's a display name alias in our config (e.g., "Basic" -> "gemini/gemini-2.5-flash-lite")
    if model_or_alias in config.MODEL_ALIASES:
        return config.MODEL_ALIASES[model_or_alias]

    # Handle raw model names from frontend (e.g., "gemini-2.5-flash-lite")
    # These need the "gemini/" prefix for LiteLLM to use Google AI Studio (API key) instead of Vertex AI
    if model_or_alias.startswith("gemini-"):
        return f"gemini/{model_or_alias}"

    # Handle GPT models - use openrouter prefix if OPENROUTER_API_KEY is set, else direct OpenAI
    if model_or_alias.startswith("gpt-"):
        if config.OPENROUTER_API_KEY:
            return f"openrouter/openai/{model_or_alias}"
        return model_or_alias  # Direct OpenAI

    # Return as-is for other models
    return model_or_alias


def get_available_models() -> Dict[str, str]:
    """Get all available model aliases and their LiteLLM IDs.

    Returns:
        Dict mapping display names to LiteLLM model IDs
    """
    return config.MODEL_ALIASES.copy()


def _build_messages(
    prompt: str,
    system_prompt: Optional[str] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> List[Dict[str, str]]:
    """Build messages array for LiteLLM completion.

    Args:
        prompt: User prompt/question
        system_prompt: Optional system instruction
        chat_history: Optional list of previous messages

    Returns:
        List of message dicts for LiteLLM
    """
    messages = []

    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    if chat_history:
        messages.extend(chat_history)

    messages.append({"role": "user", "content": prompt})

    return messages


def _build_extra_body(
    enable_thinking: bool = True,
    thinking_budget: Optional[int] = None,
    model: str = "",
) -> Optional[Dict[str, Any]]:
    """Build extra_body for provider-specific parameters.

    Handles Gemini's thinking mode configuration via extra_body.

    Args:
        enable_thinking: Whether to enable thinking/reasoning mode
        thinking_budget: Specific thinking budget (-1 for dynamic, 0 to disable, >0 for fixed)
        model: Model name to determine provider-specific handling

    Returns:
        Dict with provider-specific params or None
    """
    provider = get_provider_from_model(model)

    if provider == "gemini":
        # Gemini thinking mode configuration
        # Pro models REQUIRE thinking (budget > 0 or -1)
        # Flash models can disable thinking (budget = 0)
        if thinking_budget is not None:
            t_budget = thinking_budget
        elif "pro" in model.lower():
            # Pro models: use -1 for dynamic, 1024 minimum when disabled
            t_budget = -1 if enable_thinking else 1024
        else:
            # Flash models: use -1 for dynamic, 0 to disable
            t_budget = -1 if enable_thinking else 0

        return {
            "thinking_config": {"thinking_budget": t_budget}
        }

    return None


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
    **kwargs,
) -> str:
    """Make a synchronous LLM completion call via LiteLLM.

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
        **kwargs: Additional parameters passed to LiteLLM

    Returns:
        Generated text response
    """
    resolved_model = resolve_model_alias(model)

    if resolved_model == "auto":
        raise ValueError("Auto routing model must be handled by caller")

    messages = _build_messages(prompt, system_prompt, chat_history)
    extra_body = _build_extra_body(enable_thinking, thinking_budget, resolved_model)

    # Get API key for rotation
    provider = get_provider_from_model(resolved_model)
    api_key = _get_next_api_key(provider)

    try:
        response = completion(
            model=resolved_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            extra_body=extra_body,
            api_key=api_key,
            **kwargs,
        )

        return response.choices[0].message.content or ""

    except Exception as e:
        logger.error(f"LiteLLM completion error for model {resolved_model}: {e}")
        raise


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
    **kwargs,
) -> str:
    """Make an asynchronous LLM completion call via LiteLLM.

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
        **kwargs: Additional parameters passed to LiteLLM

    Returns:
        Generated text response
    """
    resolved_model = resolve_model_alias(model)

    if resolved_model == "auto":
        raise ValueError("Auto routing model must be handled by caller")

    messages = _build_messages(prompt, system_prompt, chat_history)
    extra_body = _build_extra_body(enable_thinking, thinking_budget, resolved_model)

    # Get API key for rotation
    provider = get_provider_from_model(resolved_model)
    api_key = _get_next_api_key(provider)

    try:
        response = await acompletion(
            model=resolved_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            extra_body=extra_body,
            api_key=api_key,
            **kwargs,
        )

        return response.choices[0].message.content or ""

    except Exception as e:
        logger.error(f"LiteLLM async completion error for model {resolved_model}: {e}")
        raise


def llm_completion_stream(
    model: str,
    prompt: str,
    system_prompt: Optional[str] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    temperature: float = 0.7,
    max_tokens: Optional[int] = None,
    enable_thinking: bool = True,
    thinking_budget: Optional[int] = None,
    **kwargs,
) -> Generator[str, None, None]:
    """Make a synchronous streaming LLM completion call via LiteLLM.

    Args:
        model: LiteLLM model ID or alias
        prompt: User prompt/question
        system_prompt: Optional system instruction
        chat_history: Optional list of previous messages
        temperature: Sampling temperature (0.0-2.0)
        max_tokens: Maximum tokens in response
        enable_thinking: Enable thinking/reasoning mode (Gemini)
        thinking_budget: Specific thinking budget for Gemini
        **kwargs: Additional parameters passed to LiteLLM

    Yields:
        Text chunks as they're generated
    """
    resolved_model = resolve_model_alias(model)

    if resolved_model == "auto":
        raise ValueError("Auto routing model must be handled by caller")

    messages = _build_messages(prompt, system_prompt, chat_history)
    extra_body = _build_extra_body(enable_thinking, thinking_budget, resolved_model)

    # Get API key for rotation
    provider = get_provider_from_model(resolved_model)
    api_key = _get_next_api_key(provider)

    try:
        response = completion(
            model=resolved_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            extra_body=extra_body,
            api_key=api_key,
            **kwargs,
        )

        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    except Exception as e:
        logger.error(f"LiteLLM streaming error for model {resolved_model}: {e}")
        raise


async def llm_acompletion_stream(
    model: str,
    prompt: str,
    system_prompt: Optional[str] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    temperature: float = 0.7,
    max_tokens: Optional[int] = None,
    enable_thinking: bool = True,
    thinking_budget: Optional[int] = None,
    **kwargs,
) -> AsyncGenerator[str, None]:
    """Make an asynchronous streaming LLM completion call via LiteLLM.

    Args:
        model: LiteLLM model ID or alias
        prompt: User prompt/question
        system_prompt: Optional system instruction
        chat_history: Optional list of previous messages
        temperature: Sampling temperature (0.0-2.0)
        max_tokens: Maximum tokens in response
        enable_thinking: Enable thinking/reasoning mode (Gemini)
        thinking_budget: Specific thinking budget for Gemini
        **kwargs: Additional parameters passed to LiteLLM

    Yields:
        Text chunks as they're generated
    """
    resolved_model = resolve_model_alias(model)

    if resolved_model == "auto":
        raise ValueError("Auto routing model must be handled by caller")

    messages = _build_messages(prompt, system_prompt, chat_history)
    extra_body = _build_extra_body(enable_thinking, thinking_budget, resolved_model)

    # Get API key for rotation
    provider = get_provider_from_model(resolved_model)
    api_key = _get_next_api_key(provider)

    try:
        response = await acompletion(
            model=resolved_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            extra_body=extra_body,
            api_key=api_key,
            **kwargs,
        )

        async for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    except Exception as e:
        logger.error(f"LiteLLM async streaming error for model {resolved_model}: {e}")
        raise


# Convenience function for quick routing model call
def llm_route_query(
    user_query: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> tuple[str, str, str, str, bool]:
    """Route a query to the appropriate model based on complexity.

    Uses a fast/lite model to analyze query complexity and determine routing.

    Args:
        user_query: The user's question/prompt
        chat_history: Optional conversation history

    Returns:
        Tuple of (model_id, model_alias, complexity_reason, data_reason, requires_data)
    """
    # Use the fastest available model for routing (Basic/Flash-Lite)
    router_model = "gemini/gemini-2.5-flash-lite"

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

    # Map complexity to model
    if "simple" in complexity:
        return "gemini/gemini-2.5-flash-lite", "Basic", complexity_reason, data_reason, requires_data
    elif "medium" in complexity:
        return "gemini/gemini-2.5-flash", "Fast", complexity_reason, data_reason, requires_data
    else:
        return "gemini/gemini-2.5-pro-exp-03-25", "Thinking", complexity_reason, data_reason, requires_data
