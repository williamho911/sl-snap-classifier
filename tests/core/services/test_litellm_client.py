"""
Test suite for LiteLLM client functionality.

Tests cover:
- Model alias resolution
- Provider extraction
- LiteLLM completion calls (mocked)
- Configuration integration
"""

import pytest
from unittest.mock import patch, MagicMock, AsyncMock


class TestModelAliasResolution:
    """Test cases for model alias resolution."""

    @patch('core.services.litellm_client.config')
    def test_resolve_known_alias(self, mock_config):
        """Test resolving a known model alias when gemini is available."""
        from core.services.litellm_client import resolve_model_alias

        mock_config.MODEL_ALIASES = {
            "Fast": ["gemini/gemini-2.5-flash", "openrouter/openai/gpt-4o-mini"],
        }
        mock_config.is_provider_available.return_value = True

        result = resolve_model_alias("Fast")
        assert result == "gemini/gemini-2.5-flash"

    @patch('core.services.litellm_client.config')
    def test_resolve_thinking_alias(self, mock_config):
        """Test resolving the Thinking alias when gemini is available."""
        from core.services.litellm_client import resolve_model_alias

        mock_config.MODEL_ALIASES = {
            "Thinking": ["gemini/gemini-2.5-pro-exp-03-25", "openrouter/anthropic/claude-3.5-sonnet"],
        }
        mock_config.is_provider_available.return_value = True

        result = resolve_model_alias("Thinking")
        assert result == "gemini/gemini-2.5-pro-exp-03-25"

    @patch('core.services.litellm_client.config')
    def test_resolve_alias_fallback_when_primary_unavailable(self, mock_config):
        """Test that alias falls back to second model when first provider unavailable."""
        from core.services.litellm_client import resolve_model_alias

        mock_config.MODEL_ALIASES = {
            "Fast": ["gemini/gemini-2.5-flash", "openrouter/openai/gpt-4o-mini"],
        }
        # Gemini unavailable, openrouter available
        mock_config.is_provider_available.side_effect = lambda p: p == "openrouter"

        result = resolve_model_alias("Fast")
        assert result == "openrouter/openai/gpt-4o-mini"

    @patch('core.services.litellm_client.config')
    def test_resolve_direct_model_id(self, mock_config):
        """Test that direct model IDs are returned as-is when provider available."""
        from core.services.litellm_client import resolve_model_alias

        mock_config.MODEL_ALIASES = {}
        mock_config.is_provider_available.return_value = True

        result = resolve_model_alias("gemini/gemini-2.5-flash")
        assert result == "gemini/gemini-2.5-flash"

    @patch('core.services.litellm_client.config')
    def test_resolve_unknown_returns_input(self, mock_config):
        """Test that unknown aliases return input as-is."""
        from core.services.litellm_client import resolve_model_alias

        mock_config.MODEL_ALIASES = {}
        mock_config.is_provider_available.return_value = True

        result = resolve_model_alias("unknown-model")
        assert result == "unknown-model"

    @patch('core.services.litellm_client.config')
    def test_resolve_raw_gemini_model_adds_prefix(self, mock_config):
        """Test that raw gemini model names get the gemini/ prefix."""
        from core.services.litellm_client import resolve_model_alias

        mock_config.MODEL_ALIASES = {}
        mock_config.is_provider_available.return_value = True

        result = resolve_model_alias("gemini-2.5-flash-lite")
        assert result == "gemini/gemini-2.5-flash-lite"

    @patch('core.services.litellm_client.config')
    def test_resolve_raw_gemini_flash(self, mock_config):
        """Test that gemini-2.5-flash gets the prefix."""
        from core.services.litellm_client import resolve_model_alias

        mock_config.MODEL_ALIASES = {}
        mock_config.is_provider_available.return_value = True

        result = resolve_model_alias("gemini-2.5-flash")
        assert result == "gemini/gemini-2.5-flash"

    @patch('core.services.litellm_client.config')
    def test_resolve_raw_gemini_pro(self, mock_config):
        """Test that gemini-2.5-pro gets the prefix."""
        from core.services.litellm_client import resolve_model_alias

        mock_config.MODEL_ALIASES = {}
        mock_config.is_provider_available.return_value = True

        result = resolve_model_alias("gemini-2.5-pro")
        assert result == "gemini/gemini-2.5-pro"


class TestProviderExtraction:
    """Test cases for provider extraction from model strings."""

    def test_extract_gemini_provider(self):
        """Test extracting gemini provider."""
        from core.services.litellm_client import get_provider_from_model

        result = get_provider_from_model("gemini/gemini-2.5-flash")
        assert result == "gemini"

    def test_extract_openrouter_provider(self):
        """Test extracting openrouter provider."""
        from core.services.litellm_client import get_provider_from_model

        result = get_provider_from_model("openrouter/anthropic/claude-3-opus")
        assert result == "openrouter"

    def test_default_to_openai_no_prefix(self):
        """Test that models without provider prefix default to openai."""
        from core.services.litellm_client import get_provider_from_model

        result = get_provider_from_model("gpt-4-turbo")
        assert result == "openai"


class TestAvailableModels:
    """Test cases for getting available models."""

    def test_get_available_models_not_empty(self):
        """Test that available models dict is not empty."""
        from core.services.litellm_client import get_available_models

        models = get_available_models()
        assert len(models) > 0
        assert isinstance(models, dict)

    def test_available_models_has_standard_aliases(self):
        """Test that standard aliases are present."""
        from core.services.litellm_client import get_available_models

        models = get_available_models()
        assert "Fast" in models
        assert "Thinking" in models
        assert "Basic" in models


class TestMessageBuilding:
    """Test cases for message building."""

    def test_build_messages_simple(self):
        """Test building messages with just a prompt."""
        from core.services.litellm_client import _build_messages

        messages = _build_messages("Hello")
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "Hello"

    def test_build_messages_with_system(self):
        """Test building messages with system prompt."""
        from core.services.litellm_client import _build_messages

        messages = _build_messages("Hello", system_prompt="You are helpful")
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == "You are helpful"
        assert messages[1]["role"] == "user"

    def test_build_messages_with_history(self):
        """Test building messages with chat history."""
        from core.services.litellm_client import _build_messages

        history = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"}
        ]
        messages = _build_messages("How are you?", chat_history=history)
        assert len(messages) == 3
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"
        assert messages[2]["role"] == "user"
        assert messages[2]["content"] == "How are you?"


class TestExtraBodyBuilding:
    """Test cases for extra_body parameter building."""

    def test_build_extra_body_gemini_with_thinking(self):
        """Test building extra_body for Gemini with thinking enabled."""
        from core.services.litellm_client import _build_extra_body

        result = _build_extra_body(
            enable_thinking=True,
            model="gemini/gemini-2.5-flash"
        )
        assert result is not None
        assert "thinking_config" in result
        assert result["thinking_config"]["thinking_budget"] == -1

    def test_build_extra_body_gemini_without_thinking(self):
        """Test building extra_body for Gemini with thinking disabled."""
        from core.services.litellm_client import _build_extra_body

        result = _build_extra_body(
            enable_thinking=False,
            model="gemini/gemini-2.5-flash"
        )
        assert result is not None
        assert result["thinking_config"]["thinking_budget"] == 0

    def test_build_extra_body_gemini_pro_requires_thinking(self):
        """Test that Gemini Pro models use minimum budget when thinking disabled."""
        from core.services.litellm_client import _build_extra_body

        result = _build_extra_body(
            enable_thinking=False,
            model="gemini/gemini-2.5-pro"
        )
        assert result["thinking_config"]["thinking_budget"] == 1024

    def test_build_extra_body_non_gemini(self):
        """Test that non-Gemini models return None for extra_body."""
        from core.services.litellm_client import _build_extra_body

        result = _build_extra_body(
            enable_thinking=True,
            model="gpt-4-turbo"
        )
        assert result is None


class TestLLMCompletion:
    """Test cases for LLM completion (mocked)."""

    @patch('core.services.litellm_client.completion')
    def test_llm_completion_calls_litellm(self, mock_completion):
        """Test that llm_completion calls LiteLLM completion."""
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Test response"
        mock_completion.return_value = mock_response

        from core.services.litellm_client import llm_completion

        result = llm_completion(
            model="gemini/gemini-2.5-flash",
            prompt="Hello"
        )

        assert result == "Test response"
        mock_completion.assert_called_once()

    @patch('core.services.litellm_client.completion')
    def test_llm_completion_auto_routing_raises(self, mock_completion):
        """Test that auto routing model raises ValueError."""
        from core.services.litellm_client import llm_completion

        with pytest.raises(ValueError, match="Auto routing model must be handled"):
            llm_completion(model="Auto Routing", prompt="Hello")


class TestLLMAsyncCompletion:
    """Test cases for async LLM completion (mocked)."""

    @pytest.mark.asyncio
    @patch('core.services.litellm_client.acompletion')
    async def test_llm_acompletion_calls_litellm(self, mock_acompletion):
        """Test that llm_acompletion calls LiteLLM acompletion."""
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Async response"
        mock_acompletion.return_value = mock_response

        from core.services.litellm_client import llm_acompletion

        result = await llm_acompletion(
            model="gemini/gemini-2.5-flash",
            prompt="Hello async"
        )

        assert result == "Async response"
        mock_acompletion.assert_called_once()


class TestConfigIntegration:
    """Test cases for config integration."""

    @patch.dict('os.environ', {'GEMINI_API_KEY': 'test_key1,test_key2'})
    def test_gemini_api_keys_parsed(self):
        """Test that GEMINI_API_KEY is parsed correctly."""
        from importlib import reload
        import core.config
        reload(core.config)
        from core.config import config as fresh_config

        keys = fresh_config.gemini_api_keys
        assert len(keys) == 2
        assert keys == ["test_key1", "test_key2"]

    @patch.dict('os.environ', {'OPENROUTER_API_KEY': 'router_key'})
    def test_openrouter_api_keys_parsed(self):
        """Test that OPENROUTER_API_KEY is parsed correctly."""
        from importlib import reload
        import core.config
        reload(core.config)
        from core.config import config as fresh_config

        keys = fresh_config.openrouter_api_keys
        assert len(keys) == 1
        assert keys == ["router_key"]

    @patch.dict('os.environ', {'OPENROUTER_API_KEY': ''})
    def test_optional_keys_empty_returns_empty_list(self):
        """Test that optional keys with empty value return empty list."""
        from importlib import reload
        import core.config
        reload(core.config)
        from core.config import config as fresh_config

        keys = fresh_config.openrouter_api_keys
        assert keys == []


class TestRouteQuery:
    """Test cases for query routing."""

    @patch('core.services.litellm_client.llm_completion')
    def test_route_simple_query(self, mock_completion):
        """Test routing a simple query."""
        mock_completion.return_value = "simple|False|Basic greeting|No data"

        from core.services.litellm_client import llm_route_query

        model_id, alias, complexity_reason, data_reason, requires_data = llm_route_query(
            "Hello!",
            chat_history=[]
        )

        assert alias == "Basic"
        assert requires_data is False

    @patch('core.services.litellm_client.llm_completion')
    def test_route_complex_query(self, mock_completion):
        """Test routing a complex query."""
        mock_completion.return_value = "complex|True|Needs analysis|Data required"

        from core.services.litellm_client import llm_route_query

        model_id, alias, complexity_reason, data_reason, requires_data = llm_route_query(
            "Analyze sentiment trends and provide strategic recommendations",
            chat_history=[]
        )

        assert alias == "Thinking"
        assert requires_data is True

    @patch('core.services.litellm_client.llm_completion')
    def test_route_error_falls_back_to_complex(self, mock_completion):
        """Test that routing errors fall back to complex model."""
        mock_completion.side_effect = Exception("API Error")

        from core.services.litellm_client import llm_route_query

        model_id, alias, complexity_reason, data_reason, requires_data = llm_route_query(
            "test query",
            chat_history=[]
        )

        assert alias == "Thinking"
        assert complexity_reason == "Routing error"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
