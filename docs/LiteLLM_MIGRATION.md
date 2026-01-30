# LiteLLM Migration Guide (January 2026)

This document explains the migration of cmrs-classifier from Google GenAI SDK to LiteLLM, enabling unified multi-provider support (Gemini, OpenRouter, OpenAI, Anthropic).

## Overview

- Unified LLM access via LiteLLM (one API for many providers)
- **API key rotation**: comma-separated keys per provider, handled by cmrs-classifier wrapper (thread-safe round-robin)
- **Provider fallback**: each model alias maps to a prioritized list of equivalent models; first available provider wins
- **Startup validation**: at least one provider must be configured; clear error on first LLM call if missing
- Consistent streaming and completion interfaces
- Focused on Gemini models with OpenRouter fallback

## What Changed

- Dependencies:
  - Added: `litellm`
  - Removed: `google-genai`, `google-generativeai`
- Environment variables:
  - Removed: `DEFAULT_LLM_PROVIDER` (no longer needed)
  - Kept: `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`
  - All keys are now **optional** (app starts without them, fails only when LLM call is made)
- Config:
  - `MODEL_ALIASES` now maps to **lists** of models (primary + fallbacks) in `core/config.py`
  - Added `is_provider_available()` and `get_available_providers()` helpers
- Services:
  - New LiteLLM wrapper: `core/services/litellm_client.py`
  - Thread-safe key rotation with `threading.Lock`
  - Automatic provider fallback in `resolve_model_alias()`
  - Updated: `core/services/gemini_client.py`, `core/services/ai_processing_service.py`
- Tests:
  - Added: `tests/core/services/test_litellm_client.py`
  - Tests mock `config` to verify fallback behavior
- Removed files:
  - `core/services/api_key_manager.py`
  - `docs/API_KEY_ROTATION_README.md`, `docs/API_KEY_ROTATION_SUMMARY.md`

## Environment Variables

Comma-separated values enable key rotation within each provider.

```bash
# Provider keys (comma-separated for rotation)
GEMINI_API_KEY=key1,key2
OPENROUTER_API_KEY=router_key1,router_key2
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
```

Notes:
- **At least one provider required** — app raises `ValueError` on first LLM call if no keys configured
- Keys are parsed by `core/config.Config` and exported to `os.environ` for LiteLLM
- **Rotation is thread-safe** (uses `threading.Lock` for Celery worker compatibility)

## Model Aliases with Fallback

Model aliases are defined in `core/config.py` (`MODEL_ALIASES`). Each alias maps to a **list** of equivalent models in priority order:

```python
MODEL_ALIASES = {
    "Auto Routing": ["auto"],  # Special: handled by routing logic
    "Advanced Thinking (preview)": [
        "gemini/gemini-2.5-pro-preview-05-06",
        "openrouter/google/gemini-2.5-pro-preview-05-06",
    ],
    "Thinking": [
        "gemini/gemini-2.5-pro-exp-03-25",
        "openrouter/google/gemini-2.5-pro-exp-03-25",
    ],
    "Fast": [
        "gemini/gemini-2.5-flash",
        "openrouter/google/gemini-2.5-flash",
    ],
    "Basic": [
        "gemini/gemini-2.5-flash-lite",
        "openrouter/google/gemini-2.5-flash",  # fallback (flash-lite not on openrouter)
    ],
}
```

The wrapper tries each model in order until it finds one whose provider has API keys configured.

## LiteLLM Wrapper

File: `core/services/litellm_client.py`

### Functions

- `llm_completion(model, prompt, ...)` — sync completion
- `llm_acompletion(model, prompt, ...)` — async completion
- `llm_completion_stream(model, prompt, ...)` — sync streaming generator
- `llm_acompletion_stream(model, prompt, ...)` — async streaming generator
- `llm_route_query(user_query, chat_history)` — auto-routing using Basic model
- `resolve_model_alias(model_or_alias)` — resolves alias to first available model

### Features

- **Startup validation**: `ensure_initialized()` calls `config.validate_llm_providers()` — fails fast with clear error if no provider configured
- **Thread-safe key rotation**: `_key_indices` protected by `threading.Lock`
- **Automatic fallback**: if primary provider unavailable, uses next in list; raises `ValueError` if none available
- **Defensive streaming**: guards against missing `delta`/`content` attributes
- **Gemini thinking mode**: via `extra_body`:
  - Pro models: `thinking_budget = -1` (dynamic) or `1024` when disabled
  - Flash/Lite: `thinking_budget = -1` (dynamic) or `0` to disable

## Usage Examples

Synchronous completion:

```python
from core.services.litellm_client import llm_completion

text = llm_completion(
    model="Fast",  # alias -> gemini/gemini-2.5-flash (or openrouter fallback)
    prompt="Summarize this feedback",
    temperature=0.7,
)
```

Async completion:

```python
from core.services.litellm_client import llm_acompletion

resp = await llm_acompletion(
    model="Thinking",
    prompt="Deep analysis of complaints",
    enable_thinking=True,
)
```

Streaming:

```python
from core.services.litellm_client import llm_completion_stream

for chunk in llm_completion_stream(model="Fast", prompt="Write a report"):
    print(chunk, end="")
```

Routing:

```python
from core.services.litellm_client import llm_route_query

model_id, alias, comp_reason, data_reason, needs_data = llm_route_query(
    "Analyze sentiment trends and provide recommendations",
    chat_history=[]
)
```

## Migration Checklist

1. Update env: set at least one of `GEMINI_API_KEY` or `OPENROUTER_API_KEY`
2. Remove `DEFAULT_LLM_PROVIDER` from `.env` (no longer used)
3. Install deps:

```bash
poetry lock
poetry install
```

4. Run tests:

```bash
poetry run pytest tests/core/services/test_litellm_client.py -v
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ValueError: No LLM provider API keys configured` | Set at least one of `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY` in `.env` |
| `ValueError: No LLM provider available for alias '...'` | The alias requires a provider you haven't configured; add the appropriate API key |
| Primary model fails | Check fallback is configured in `MODEL_ALIASES` |
| Uneven key rotation | Ensure you're using latest code with `threading.Lock` |
| Streaming `AttributeError` | Update to latest wrapper with defensive `getattr` guards |
| Thinking mode issues | Use aliases or pass `enable_thinking`/`thinking_budget` for Gemini |

## References

- LiteLLM: https://docs.litellm.ai
- Gemini: https://ai.google.dev
- OpenRouter: https://openrouter.ai/docs
