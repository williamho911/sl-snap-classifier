"""
LiteLLM model adapter for smolagents.

Extends smolagents' built-in LiteLLMModel to integrate with the existing
key rotation and model alias resolution infrastructure.
"""

import logging
import time

from smolagents import LiteLLMModel

from core.services.llm_utils import get_next_api_key, resolve_model_alias, is_rate_limit_error, is_tuned_model, get_tuned_model_kwargs

logger = logging.getLogger(__name__)


class RotatingKeyLiteLLMModel(LiteLLMModel):
    """LiteLLMModel that uses our key rotation and model alias resolution.

    On each generate() call, fetches a fresh API key via round-robin rotation
    so that load is distributed across configured keys.  If a call fails with
    a 429 / rate-limit error, it retries with the next rotated key (up to
    max_retries attempts) with exponential backoff.
    """

    def __init__(self, model_alias: str = "Fast", max_retries: int = 3, **kwargs):
        self._is_tuned = is_tuned_model(model_alias)
        model_id = resolve_model_alias(model_alias)
        self._provider = model_id.split("/")[0] if "/" in model_id else "gemini"
        self._max_retries = max_retries
        logger.info(f"Analytics model: alias={model_alias} resolved={model_id} provider={self._provider}")

        # Tuned model uses Vertex AI ADC — no API key needed
        api_key = None if self._is_tuned else get_next_api_key(self._provider)
        # 5-min timeout prevents a single LLM call from blocking the entire agent
        kwargs.setdefault("timeout", 300)
        # Inject api_base for the fine-tuned Vertex AI model
        if self._is_tuned:
            kwargs.update(get_tuned_model_kwargs())
        super().__init__(model_id=model_id, api_key=api_key, **kwargs)

    def generate(self, messages, **kwargs):
        last_error = None
        for attempt in range(self._max_retries + 1):
            # Rotate key before each attempt (tuned model uses ADC)
            if not self._is_tuned:
                fresh_key = get_next_api_key(self._provider)
                if fresh_key:
                    self.api_key = fresh_key
            try:
                return super().generate(messages, **kwargs)
            except Exception as e:
                last_error = e
                if is_rate_limit_error(e) and attempt < self._max_retries:
                    delay = (attempt + 1) * 5  # 5s, 10s, 15s
                    logger.warning(
                        f"Rate limit hit (attempt {attempt + 1}/{self._max_retries + 1}), "
                        f"retrying with next key in {delay}s: {e}"
                    )
                    time.sleep(delay)
                    continue
                raise
        raise last_error
