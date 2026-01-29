# LiteLLM Migration Guide (January 2026)

This document explains the migration of cmrs-classifier from Google GenAI SDK to LiteLLM, enabling unified multi-provider support (Gemini, OpenRouter, OpenAI, Anthropic) with native API key rotation.

## Overview

- Unified LLM access via LiteLLM (one API for many providers)
- Native key rotation: comma-separated keys per provider
- **Key rotation is handled by the cmrs-classifier wrapper, not by LiteLLM itself.**
- Consistent streaming and completion interfaces
- Unified model alias map across providers

## What Changed

- Dependencies:
  - Added: `litellm`
  - Removed: `google-genai`, `google-generativeai`
- Environment variables:
  - Added: `DEFAULT_LLM_PROVIDER`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`
  - Kept: `GEMINI_API_KEY` (now used by LiteLLM)
- Config:
  - Added unified `MODEL_ALIASES` and multi-provider key parsing in `core/config.py`
- Services:
  - New LiteLLM wrapper: `core/services/litellm_client.py`
  - Updated: `core/services/gemini_client.py`, `core/services/ai_processing_service.py`
- Tests:
  - Added: `tests/core/services/test_litellm_client.py`
  - Removed: key-rotation tests for custom manager
- Removed files:
  - `core/services/api_key_manager.py`
  - `docs/API_KEY_ROTATION_README.md`, `docs/API_KEY_ROTATION_SUMMARY.md`

## Environment Variables

LiteLLM reads provider keys from env. Comma-separated values enable rotation. **Key rotation is performed by the cmrs-classifier wrapper, not by LiteLLM itself.**

```
# Provider keys (comma-separated for rotation)
GEMINI_API_KEY=key1,key2
OPENROUTER_API_KEY=router_key1,router_key2
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
```

Notes:
- Keys are parsed by `core/config.Config` and also exported to `os.environ` by the LiteLLM wrapper.
- **Rotation is handled by the cmrs-classifier wrapper via round-robin, not by LiteLLM.**

## Unified Model Aliases

Model aliases are defined in `core/config.py` (`MODEL_ALIASES`). Examples:

```
"Auto Routing" -> "auto" (handled by routing helper)
"Advanced Thinking (preview)" -> "gemini/gemini-2.5-pro-preview-05-06"
"Thinking" -> "gemini/gemini-2.5-pro-exp-03-25"
"Fast" -> "gemini/gemini-2.5-flash"
"Basic" -> "gemini/gemini-2.5-flash-lite"
"Claude 3.5 Sonnet" -> "openrouter/anthropic/claude-3.5-sonnet"
"Claude 3 Opus" -> "openrouter/anthropic/claude-3-opus"
"GPT-4o" -> "openrouter/openai/gpt-4o"
"GPT-4 Turbo" -> "gpt-4-turbo"
```

Use aliases with the LiteLLM wrapper; it resolves to provider-specific IDs.

## New LiteLLM Wrapper

File: `core/services/litellm_client.py`

- `llm_completion(model, prompt, ...)` — sync
- `llm_acompletion(model, prompt, ...)` — async
- `llm_completion_stream(model, prompt, ...)` — sync streaming generator
- `llm_acompletion_stream(model, prompt, ...)` — async streaming generator
- `llm_route_query(user_query, chat_history)` — fast router using a lite model
- Handles Gemini thinking via `extra_body`:
  - Pro models: `thinking_budget = -1` (dynamic) or `1024` when disabled
  - Flash/Lite: `thinking_budget = -1` (dynamic) or `0` to disable

## Usage Examples

Synchronous completion:

```python
from core.services.litellm_client import llm_completion

text = llm_completion(
    model="Fast",  # alias -> gemini/gemini-2.5-flash
    prompt="Summarize this feedback",
    temperature=0.7,
)
```

Async completion:

```python
from core.services.litellm_client import llm_acompletion

resp = await llm_acompletion(
    model="Thinking",  # alias -> gemini/gemini-2.5-pro-exp-03-25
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

1. Update env: set `GEMINI_API_KEY`, optionally other provider keys
2. Install deps:

```bash
poetry lock
poetry install
```

3. Run tests:

```bash
poetry run pytest tests/core/services/test_litellm_client.py -v
```

## Troubleshooting

- Missing keys: `core/config.Config` will raise if required keys (e.g., GEMINI_API_KEY) are unset
- Streaming differences: LiteLLM uses OpenAI-style `delta.content`; wrapper normalizes usage
- Thinking mode: ensure you use aliases or pass `enable_thinking`/`thinking_budget` for Gemini
- **API key rotation is performed by the cmrs-classifier wrapper, not by LiteLLM.**

## References

- LiteLLM: https://docs.litellm.ai
- Gemini: https://ai.google.dev
