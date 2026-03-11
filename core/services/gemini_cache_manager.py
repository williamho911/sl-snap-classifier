"""
Gemini Explicit Context Cache Manager.

Uses the google-genai SDK to create and manage explicit Gemini context caches
with Redis-backed cross-process sharing. This provides guaranteed reduced token
pricing compared to LiteLLM's implicit ephemeral cache annotations.

Usage:
    from core.services.gemini_cache_manager import get_cache_manager

    manager = get_cache_manager()
    cache_name = manager.get_or_create_cache(
        model="gemini/gemini-2.5-flash",
        system_instruction="Your system prompt here...",
        display_name="my-cache",
        ttl_seconds=3600,
    )
    if cache_name:
        for chunk in manager.generate_content_stream(
            cache_name=cache_name,
            model="gemini/gemini-2.5-flash",
            contents="User prompt here",
            temperature=0.5,
        ):
            print(chunk, end="")
"""

import hashlib
import logging
import threading
import time
from typing import Generator, Optional

import redis

from core.config import config
from core.services.llm_utils import get_next_api_key

logger = logging.getLogger(__name__)

# Gemini explicit caching requires a minimum of 2,048 tokens.
# We use a conservative chars-per-token estimate to pre-check before calling the API.
GEMINI_MIN_CACHE_TOKENS = 2048
CHARS_PER_TOKEN_ESTIMATE = 4  # ~4 chars/token for English text (measured from CMRS Guidelines)

# Lazy import google-genai to avoid import errors when not installed
_genai = None
_genai_types = None


def _ensure_genai_imported():
    """Lazily import google-genai SDK."""
    global _genai, _genai_types
    if _genai is None:
        from google import genai
        from google.genai import types
        _genai = genai
        _genai_types = types


def _litellm_model_to_genai(model: str) -> str:
    """Convert LiteLLM model format to google-genai format.

    Examples:
        "gemini/gemini-2.5-flash" -> "models/gemini-2.5-flash"
        "gemini/gemini-3-flash-preview" -> "models/gemini-3-flash-preview"
    """
    if model.startswith("gemini/"):
        return f"models/{model[len('gemini/'):]}"
    if model.startswith("models/"):
        return model
    return f"models/{model}"


def _is_gemini_3(model: str) -> bool:
    """Check if a model is a Gemini 3 model."""
    return "gemini-3" in model.lower()


class GeminiCacheManager:
    """Manages explicit Gemini context caches with Redis-backed sharing."""

    def __init__(self):
        self._redis_client = None
        self._init_lock = threading.Lock()
        self._initialize_redis()

    def _initialize_redis(self):
        """Initialize sync Redis client (same pattern as RedisStreamManager)."""
        try:
            redis_url = config.redis_url
            ssl_config = {}
            if config.redis_tls_enabled:
                ssl_config = {
                    'ssl_cert_reqs': None,
                    'ssl_check_hostname': False,
                    'ssl_ca_certs': None,
                }
            self._redis_client = redis.from_url(
                redis_url,
                socket_connect_timeout=10,
                socket_timeout=10,
                **ssl_config,
            )
        except Exception as e:
            logger.warning(f"[CACHE] Failed to initialize Redis for cache manager: {e}")
            self._redis_client = None

    def _get_client(self, api_key: str):
        """Create a google-genai Client with the given API key."""
        _ensure_genai_imported()
        return _genai.Client(api_key=api_key)

    def _content_hash(self, content: str, model: str) -> str:
        """Generate a SHA-256 hash of content + model for Redis key."""
        h = hashlib.sha256(f"{content}:{model}".encode("utf-8")).hexdigest()[:16]
        return h

    def _redis_cache_key(self, content_hash: str, model: str) -> str:
        """Build the Redis key for storing a cache name."""
        genai_model = _litellm_model_to_genai(model)
        return f"gemini_cache:{content_hash}:{genai_model}"

    def _redis_lock_key(self, content_hash: str, model: str) -> str:
        """Build the Redis key for the distributed creation lock."""
        genai_model = _litellm_model_to_genai(model)
        return f"gemini_cache_lock:{content_hash}:{genai_model}"

    def get_or_create_cache(
        self,
        model: str,
        system_instruction: str,
        display_name: str = "cmrs-guidelines",
        ttl_seconds: int = 3600,
    ) -> Optional[str]:
        """Get an existing cache from Redis or create a new one via the Gemini API.

        Args:
            model: LiteLLM-format model name (e.g., "gemini/gemini-2.5-flash")
            system_instruction: The system prompt to cache
            display_name: Human-readable name for the cache
            ttl_seconds: Cache TTL in seconds (default: 1 hour)

        Returns:
            The cache name (e.g., "cachedContents/abc123") or None on failure
        """
        # Pre-flight check: estimate token count to avoid 400 INVALID_ARGUMENT
        estimated_tokens = len(system_instruction) // CHARS_PER_TOKEN_ESTIMATE
        if estimated_tokens < GEMINI_MIN_CACHE_TOKENS:
            logger.info(
                f"[CACHE] Content too small for explicit caching "
                f"(~{estimated_tokens} tokens, minimum {GEMINI_MIN_CACHE_TOKENS}). "
                f"Falling back to ephemeral cache."
            )
            return None

        genai_model = _litellm_model_to_genai(model)
        content_hash = self._content_hash(system_instruction, model)
        redis_key = self._redis_cache_key(content_hash, model)
        lock_key = self._redis_lock_key(content_hash, model)

        # Fast path: check Redis for existing cache name
        if self._redis_client:
            try:
                cached_name = self._redis_client.get(redis_key)
                if cached_name:
                    name = cached_name.decode() if isinstance(cached_name, bytes) else cached_name
                    logger.info(f"[CACHE] Reusing explicit cache from Redis: {name}")
                    return name
            except Exception as e:
                logger.warning(f"[CACHE] Redis read error: {e}")

        # Cache miss - acquire distributed lock and create
        lock_acquired = False
        if self._redis_client:
            try:
                lock_acquired = self._redis_client.set(lock_key, "1", nx=True, ex=30)
            except Exception as e:
                logger.warning(f"[CACHE] Redis lock error: {e}")

        if not lock_acquired and self._redis_client:
            # Another process is creating the cache - wait and retry Redis
            logger.info("[CACHE] Waiting for another process to create cache...")
            for _ in range(6):  # Wait up to 3 seconds
                time.sleep(0.5)
                try:
                    cached_name = self._redis_client.get(redis_key)
                    if cached_name:
                        name = cached_name.decode() if isinstance(cached_name, bytes) else cached_name
                        logger.info(f"[CACHE] Got cache from Redis after waiting: {name}")
                        return name
                except Exception:
                    pass
            logger.warning("[CACHE] Timed out waiting for cache creation by another process")

        # Create the cache
        try:
            _ensure_genai_imported()
            api_key = get_next_api_key("gemini")
            if not api_key:
                logger.warning("[CACHE] No Gemini API key available for cache creation")
                return None

            client = self._get_client(api_key)
            ttl_str = f"{ttl_seconds}s"

            cache = client.caches.create(
                model=genai_model,
                config=_genai_types.CreateCachedContentConfig(
                    display_name=f"{config.GEMINI_CACHE_DISPLAY_NAME_PREFIX}-{display_name}",
                    system_instruction=system_instruction,
                    ttl=ttl_str,
                ),
            )

            cache_name = cache.name
            logger.info(f"[CACHE] Created explicit cache: {cache_name}")

            # Store in Redis with TTL at 90% of cache TTL
            if self._redis_client:
                redis_ttl = int(ttl_seconds * 0.9)
                try:
                    self._redis_client.set(redis_key, cache_name, ex=redis_ttl)
                    logger.info(f"[CACHE] Stored cache name in Redis (TTL={redis_ttl}s)")
                except Exception as e:
                    logger.warning(f"[CACHE] Failed to store cache in Redis: {e}")

            return cache_name

        except Exception as e:
            logger.warning(f"[CACHE] Failed to create explicit cache: {e}")
            return None
        finally:
            # Release lock
            if lock_acquired and self._redis_client:
                try:
                    self._redis_client.delete(lock_key)
                except Exception:
                    pass

    def _build_thinking_config(self, model: str, enable_thinking: bool):
        """Build thinking config for the google-genai SDK.

        Mirrors the logic from llm_utils.build_extra_body().
        """
        _ensure_genai_imported()

        if _is_gemini_3(model):
            level = "HIGH" if enable_thinking else "MINIMAL"
            return _genai_types.ThinkingConfig(thinking_level=level)

        # Gemini 2.5
        if "pro" in model.lower():
            budget = -1 if enable_thinking else 1024
        else:
            budget = -1 if enable_thinking else 0
        return _genai_types.ThinkingConfig(thinking_budget=budget)

    def generate_content_stream(
        self,
        cache_name: str,
        model: str,
        contents: str,
        temperature: float = 0.5,
        enable_thinking: bool = True,
        usage_collector: Optional[list] = None,
    ) -> Generator[str, None, None]:
        """Stream content generation using an explicit cache.

        Args:
            cache_name: The cache name from get_or_create_cache()
            model: LiteLLM-format model name
            contents: The user prompt
            temperature: Sampling temperature
            enable_thinking: Whether to enable thinking mode

        Yields:
            Text chunks as they are generated
        """
        _ensure_genai_imported()
        genai_model = _litellm_model_to_genai(model)
        api_key = get_next_api_key("gemini")
        if not api_key:
            raise RuntimeError("No Gemini API key available")

        client = self._get_client(api_key)
        thinking_config = self._build_thinking_config(model, enable_thinking)

        response = client.models.generate_content_stream(
            model=genai_model,
            contents=contents,
            config=_genai_types.GenerateContentConfig(
                cached_content=cache_name,
                temperature=temperature,
                thinking_config=thinking_config,
            ),
        )

        usage_metadata = None
        for chunk in response:
            if chunk.text:
                yield chunk.text
            um = getattr(chunk, "usage_metadata", None)
            if um:
                usage_metadata = um

        if usage_collector is not None and usage_metadata:
            usage_collector.append({
                "model": model,
                "prompt_tokens": getattr(usage_metadata, "prompt_token_count", 0) or 0,
                "completion_tokens": getattr(usage_metadata, "candidates_token_count", 0) or 0,
                "total_tokens": getattr(usage_metadata, "total_token_count", 0) or 0,
            })

    def generate_content(
        self,
        cache_name: str,
        model: str,
        contents: str,
        temperature: float = 0.5,
        enable_thinking: bool = True,
        usage_collector: Optional[list] = None,
    ) -> str:
        """Generate content using an explicit cache (non-streaming).

        Args:
            cache_name: The cache name from get_or_create_cache()
            model: LiteLLM-format model name
            contents: The user prompt
            temperature: Sampling temperature
            enable_thinking: Whether to enable thinking mode

        Returns:
            Full generated text
        """
        _ensure_genai_imported()
        genai_model = _litellm_model_to_genai(model)
        api_key = get_next_api_key("gemini")
        if not api_key:
            raise RuntimeError("No Gemini API key available")

        client = self._get_client(api_key)
        thinking_config = self._build_thinking_config(model, enable_thinking)

        response = client.models.generate_content(
            model=genai_model,
            contents=contents,
            config=_genai_types.GenerateContentConfig(
                cached_content=cache_name,
                temperature=temperature,
                thinking_config=thinking_config,
            ),
        )

        if usage_collector is not None:
            um = getattr(response, "usage_metadata", None)
            if um:
                usage_collector.append({
                    "model": model,
                    "prompt_tokens": getattr(um, "prompt_token_count", 0) or 0,
                    "completion_tokens": getattr(um, "candidates_token_count", 0) or 0,
                    "total_tokens": getattr(um, "total_token_count", 0) or 0,
                })

        return response.text or ""


# =============================================================================
# Module-level singleton
# =============================================================================

_instance: Optional[GeminiCacheManager] = None
_instance_lock = threading.Lock()


def get_cache_manager() -> GeminiCacheManager:
    """Get or create the singleton GeminiCacheManager instance."""
    global _instance
    if _instance is None:
        with _instance_lock:
            if _instance is None:
                _instance = GeminiCacheManager()
    return _instance
