"""
LiteLLM model adapter for smolagents.

Extends smolagents' built-in LiteLLMModel to integrate with the existing
key rotation and model alias resolution infrastructure.
"""

import logging

from smolagents import LiteLLMModel

from core.services.llm_utils import get_next_api_key, resolve_model_alias

logger = logging.getLogger(__name__)


class RotatingKeyLiteLLMModel(LiteLLMModel):
    """LiteLLMModel that uses our key rotation and model alias resolution.

    On each generate() call, fetches a fresh API key via round-robin rotation
    so that load is distributed across configured keys.
    """

    def __init__(self, model_alias: str = "Fast", **kwargs):
        model_id = resolve_model_alias(model_alias)
        self._provider = model_id.split("/")[0] if "/" in model_id else "gemini"
        logger.info(f"Analytics model: alias={model_alias} resolved={model_id} provider={self._provider}")

        # Get initial key — will be refreshed per-call
        api_key = get_next_api_key(self._provider)
        # 5-min timeout prevents a single LLM call from blocking the entire agent
        kwargs.setdefault("timeout", 300)
        super().__init__(model_id=model_id, api_key=api_key, **kwargs)

    def generate(self, messages, **kwargs):
        # Rotate key before each call
        fresh_key = get_next_api_key(self._provider)
        if fresh_key:
            self.api_key = fresh_key
        return super().generate(messages, **kwargs)
