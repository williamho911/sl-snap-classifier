"""
Test suite for API key rotation functionality.

Tests cover:
- Round-robin rotation logic
- Thread-safety of concurrent key requests
- Integration with config parsing
- Edge cases (single key, multiple keys, malformed env)
"""

import pytest
import threading
from unittest.mock import patch, MagicMock
from core.services.api_key_manager import APIKeyManager


class TestAPIKeyManager:
    """Test cases for APIKeyManager round-robin rotation."""

    def test_init_with_valid_keys(self):
        """Test initialization with valid keys."""
        keys = ["key1", "key2", "key3"]
        manager = APIKeyManager(keys)

        assert manager.get_total_keys() == 3
        assert manager.get_all_keys() == keys
        assert manager.get_current_index() == 0

    def test_init_with_single_key(self):
        """Test initialization with a single key."""
        keys = ["only_key"]
        manager = APIKeyManager(keys)

        assert manager.get_total_keys() == 1
        assert manager.get_all_keys() == keys

    def test_init_with_empty_keys_raises_error(self):
        """Test that empty key list raises ValueError."""
        with pytest.raises(ValueError, match="At least one API key is required"):
            APIKeyManager([])

    def test_round_robin_rotation(self):
        """Test that keys rotate in round-robin order."""
        keys = ["key1", "key2", "key3"]
        manager = APIKeyManager(keys)

        # First three calls should return keys in order
        assert manager.get_next_key() == "key1"
        assert manager.get_next_key() == "key2"
        assert manager.get_next_key() == "key3"

        # Should wrap around
        assert manager.get_next_key() == "key1"
        assert manager.get_next_key() == "key2"

    def test_single_key_rotation(self):
        """Test round-robin with single key always returns same key."""
        keys = ["only_key"]
        manager = APIKeyManager(keys)

        for _ in range(5):
            assert manager.get_next_key() == "only_key"

    def test_thread_safety_concurrent_requests(self):
        """Test thread-safety with concurrent key requests."""
        keys = ["key1", "key2", "key3", "key4", "key5"]
        manager = APIKeyManager(keys)

        collected_keys = []
        lock = threading.Lock()

        def get_key_multiple_times(num_requests):
            """Helper to get multiple keys from different threads."""
            for _ in range(num_requests):
                key = manager.get_next_key()
                with lock:
                    collected_keys.append(key)

        # Create 5 threads, each requesting 10 keys
        threads = []
        for i in range(5):
            t = threading.Thread(target=get_key_multiple_times, args=(10,))
            threads.append(t)
            t.start()

        # Wait for all threads to complete
        for t in threads:
            t.join()

        # Should have collected 50 keys total
        assert len(collected_keys) == 50

        # Verify all keys are used (at least once each)
        assert set(collected_keys) == set(keys)

        # Verify even distribution (roughly 10 times each)
        for key in keys:
            count = collected_keys.count(key)
            assert 8 <= count <= 12, f"Key {key} used {count} times, expected ~10"

    def test_get_all_keys_returns_copy(self):
        """Test that get_all_keys returns a copy, not the original."""
        keys = ["key1", "key2"]
        manager = APIKeyManager(keys)

        returned_keys = manager.get_all_keys()
        returned_keys.append("key3")

        # Original should not be modified
        assert manager.get_all_keys() == keys
        assert len(manager.get_all_keys()) == 2

    def test_reset_counter(self):
        """Test that reset_counter resets rotation position."""
        keys = ["key1", "key2", "key3"]
        manager = APIKeyManager(keys)

        # Advance rotation
        manager.get_next_key()
        manager.get_next_key()
        assert manager.get_current_index() == 2

        # Reset
        manager.reset_counter()
        assert manager.get_current_index() == 0
        assert manager.get_next_key() == "key1"

    def test_provider_name_in_logging(self):
        """Test that provider name is used in logging output."""
        keys = ["key1"]
        manager = APIKeyManager(keys, provider="custom_provider")

        # Just verify it doesn't crash with custom provider
        key = manager.get_next_key()
        assert key == "key1"


class TestConfigAPIParsing:
    """Test cases for config.gemini_api_keys parsing."""

    @patch.dict('os.environ', {'GEMINI_API_KEY': 'key1,key2,key3'})
    def test_parse_multiple_comma_separated_keys(self):
        """Test parsing multiple comma-separated API keys."""
        # Create a fresh config instance to test parsing
        from importlib import reload
        import core.config
        reload(core.config)
        from core.config import config as fresh_config

        keys = fresh_config.gemini_api_keys
        assert len(keys) == 3
        assert keys == ["key1", "key2", "key3"]

    @patch.dict('os.environ', {'GEMINI_API_KEY': 'single_key'})
    def test_parse_single_key_no_comma(self):
        """Test parsing single key without comma."""
        from importlib import reload
        import core.config
        reload(core.config)
        from core.config import config as fresh_config

        keys = fresh_config.gemini_api_keys
        assert len(keys) == 1
        assert keys == ["single_key"]

    @patch.dict('os.environ', {'GEMINI_API_KEY': '  key1 , key2 , key3  '})
    def test_parse_keys_with_whitespace(self):
        """Test parsing keys with whitespace (should be trimmed)."""
        from importlib import reload
        import core.config
        reload(core.config)
        from core.config import config as fresh_config

        keys = fresh_config.gemini_api_keys
        assert len(keys) == 3
        assert keys == ["key1", "key2", "key3"]
        assert all(not key.startswith(' ') and not key.endswith(' ') for key in keys)

    @patch.dict('os.environ', {'GEMINI_API_KEY': ''})
    def test_missing_gemini_api_key_raises_error(self):
        """Test that missing GEMINI_API_KEY raises ValueError."""
        from importlib import reload
        import core.config
        reload(core.config)

        with pytest.raises(ValueError, match="GEMINI_API_KEY is not set"):
            from core.config import config as fresh_config
            _ = fresh_config.gemini_api_keys

    @patch.dict('os.environ', {'GEMINI_API_KEY': ',,,'})
    def test_only_commas_raises_error(self):
        """Test that string with only commas raises ValueError."""
        from importlib import reload
        import core.config
        reload(core.config)

        with pytest.raises(ValueError, match="GEMINI_API_KEY contains no valid keys"):
            from core.config import config as fresh_config
            _ = fresh_config.gemini_api_keys


class TestIntegrationWithGeminiClient:
    """Integration tests for API key rotation with GeminiClient."""

    @patch('core.services.gemini_client.get_google_client')
    def test_gemini_client_uses_api_key_manager(self, mock_get_client):
        """Test that GeminiClient initializes and uses API key manager."""
        # This test requires mocking the genai.Client as it requires actual API key
        mock_get_client.return_value = MagicMock()

        from core.services.gemini_client import GeminiClient

        # Save original singleton state
        original_api_key_manager = GeminiClient._api_key_manager

        try:
            # Reset singleton for test
            GeminiClient._api_key_manager = None

            # Create multiple clients and verify they use different keys
            with patch('core.config.config.gemini_api_keys', ['key1', 'key2', 'key3']):
                client1 = GeminiClient()
                client2 = GeminiClient()
                client3 = GeminiClient()

                # Verify get_google_client was called 3 times
                assert mock_get_client.call_count == 3
        finally:
            # Restore original singleton state
            GeminiClient._api_key_manager = original_api_key_manager

    @patch('core.services.ai_processing_service.genai.Client')
    def test_ai_processing_service_uses_key_rotation(self, mock_client_init):
        """Test that get_google_client in ai_processing_service uses key rotation."""
        from core.services.ai_processing_service import get_google_client

        # Save original state for cleanup
        original_has_attr = hasattr(get_google_client, '_api_key_manager')
        original_value = getattr(get_google_client, '_api_key_manager', None) if original_has_attr else None

        try:
            # Clear function attribute cache for test
            if hasattr(get_google_client, '_api_key_manager'):
                delattr(get_google_client, '_api_key_manager')

            mock_client_init.return_value = MagicMock()

            with patch('core.config.config.gemini_api_keys', ['key1', 'key2', 'key3']):
                # Call get_google_client multiple times
                get_google_client()
                get_google_client()
                get_google_client()

                # Verify each call created a new client (with key rotation happening)
                assert mock_client_init.call_count == 3
        finally:
            # Restore original state
            if original_has_attr:
                get_google_client._api_key_manager = original_value
            elif hasattr(get_google_client, '_api_key_manager'):
                delattr(get_google_client, '_api_key_manager')


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_api_key_with_special_characters(self):
        """Test that API keys with special characters are preserved."""
        keys = [
            "AIabCde-1234567890abcdefghijklmnop",  # Gemini-style key
            "sk-proj-1234567890abcdefghijklmnop",  # OpenAI-style key
        ]
        manager = APIKeyManager(keys)

        assert manager.get_next_key() == keys[0]
        assert manager.get_next_key() == keys[1]

    def test_very_long_api_key(self):
        """Test handling of very long API keys."""
        long_key = "x" * 1000
        manager = APIKeyManager([long_key, "short_key"])

        assert manager.get_next_key() == long_key
        assert manager.get_next_key() == "short_key"

    def test_rapid_concurrent_calls(self):
        """Stress test with rapid concurrent calls."""
        keys = ["key1", "key2", "key3", "key4", "key5"]
        manager = APIKeyManager(keys)

        collected_keys = []
        lock = threading.Lock()

        def rapid_requests():
            """Make rapid key requests."""
            for _ in range(100):
                key = manager.get_next_key()
                with lock:
                    collected_keys.append(key)
                # No sleep - just as fast as possible

        threads = [threading.Thread(target=rapid_requests) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Should have 1000 keys total
        assert len(collected_keys) == 1000

        # All keys should be used
        assert set(collected_keys) == set(keys)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
