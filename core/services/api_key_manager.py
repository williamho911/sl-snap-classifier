"""
API Key Manager for round-robin key rotation across multiple API keys.

Provides thread-safe round-robin key rotation for distributing API requests
evenly across multiple keys (e.g., Gemini, OpenAI).
"""

import logging
import threading
from typing import List

logger = logging.getLogger(__name__)


class APIKeyManager:
    """
    Manages round-robin rotation of API keys.

    Thread-safe implementation using threading.Lock to ensure proper
    rotation even when called from multiple threads/async contexts.

    Attributes:
        _keys: List of API keys for the provider
        _current_index: Current position in round-robin rotation
        _lock: Thread lock for safe concurrent access
        _provider: Name of the provider (for logging)
    """

    def __init__(self, api_keys: List[str], provider: str = "gemini"):
        """
        Initialize the API Key Manager.

        Args:
            api_keys: List of API keys to rotate through
            provider: Name of the provider (default: "gemini")

        Raises:
            ValueError: If api_keys list is empty
        """
        if not api_keys:
            raise ValueError(f"At least one API key is required for {provider}")

        self._keys = api_keys
        self._current_index = 0
        self._lock = threading.Lock()
        self._provider = provider

    def _mask_key(self, key: str) -> str:
        """
        Mask an API key for safe logging (show only first 4 and last 4 characters).

        Args:
            key: The API key to mask

        Returns:
            Masked key string (e.g., "AIza...BKQ")
        """
        if len(key) <= 8:
            return "****"
        return f"{key[:4]}...{key[-4:]}"

    def get_next_key(self) -> str:
        """
        Get the next API key in round-robin order.

        Returns:
            The next API key in rotation
        """
        with self._lock:
            key = self._keys[self._current_index]

            # Log key usage for debugging (with masked key for security)
            logger.info(
                f"🔑 [API-KEY] Using {self._provider} key index {self._current_index+1}/{len(self._keys)} [{self._mask_key(key)}]"
            )

            # Advance index for next call (round-robin)
            self._current_index = (self._current_index + 1) % len(self._keys)

            return key

    def get_all_keys(self) -> List[str]:
        """
        Get all available API keys.

        Returns:
            List of all API keys
        """
        return self._keys.copy()

    def get_current_index(self) -> int:
        """
        Get the current position in round-robin rotation.

        Returns:
            Current index (0-based)
        """
        with self._lock:
            # Return next index (not current, as we increment after returning)
            return self._current_index

    def get_total_keys(self) -> int:
        """
        Get the total number of available API keys.

        Returns:
            Total number of keys
        """
        return len(self._keys)

    def reset_counter(self) -> None:
        """Reset the round-robin counter to the beginning."""
        with self._lock:
            self._current_index = 0
            logger.info(f"🔑 [API-KEY] Reset {self._provider} key rotation counter")
