from enum import Enum
from typing import Optional
import inspect

from pydantic import PostgresDsn, RedisDsn, computed_field
from pydantic_settings import BaseSettings


class EnvironmentType(str, Enum):
    DEVELOPMENT = "development"
    PRODUCTION = "production"
    TEST = "test"


class BaseConfig(BaseSettings):
    model_config = {"case_sensitive": True, "env_file": ".env", "env_file_encoding": "utf-8", "extra": "forbid"}


class Config(BaseConfig):
    DEBUG: int = 0
    DEFAULT_LOCALE: str = "en_US"
    ENVIRONMENT: str = EnvironmentType.DEVELOPMENT

    # Database Configuration (Individual Components)
    DB_TYPE: str = "postgresql+asyncpg"
    DB_HOST: str = "127.0.0.1"
    DB_PORT: int = 5431
    DB_USERNAME: str = "postgres"
    DB_PASSWORD: str = "password123"
    DB_DATABASE: str = "db-test"

    # Legacy support - will be computed from individual components
    POSTGRES_URL: Optional[str] = None

    @computed_field
    @property
    def database_url(self) -> str:
        """Construct database URL from individual components."""
        return f"{self.DB_TYPE}://{self.DB_USERNAME}:{self.DB_PASSWORD}@{self.DB_HOST}:{self.DB_PORT}/{self.DB_DATABASE}"

    # Redis Configuration (Individual Components)
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_PASSWORD: Optional[str] = None
    REDIS_DB: int = 7
    REDIS_SSL: bool = False  # Legacy support
    REDIS_TLS_ENABLED: bool = False  # Production environment variable
    REDIS_CACHE_ENABLED: bool = True  # Production environment variable

    # Legacy support - will be computed from individual components
    REDIS_URL: Optional[str] = None

    @computed_field
    @property
    def redis_tls_enabled(self) -> bool:
        """Check if Redis TLS is enabled using either environment variable."""
        return self.REDIS_TLS_ENABLED or self.REDIS_SSL

    @computed_field
    @property
    def redis_url(self) -> str:
        """Construct Redis URL from individual components."""
        password_part = f":{self.REDIS_PASSWORD}@" if self.REDIS_PASSWORD else ""
        protocol = "rediss" if self.redis_tls_enabled else "redis"
        ssl_params = "?ssl_cert_reqs=none" if self.redis_tls_enabled else ""
        return f"{protocol}://{password_part}{self.REDIS_HOST}:{self.REDIS_PORT}/{self.REDIS_DB}{ssl_params}"

    # Celery Configuration (Using Redis components)
    CELERY_BROKER_DB: int = 1
    CELERY_BACKEND_DB: int = 2

    @computed_field
    @property
    def celery_broker_url(self) -> str:
        """Construct Celery broker URL from Redis components."""
        password_part = f":{self.REDIS_PASSWORD}@" if self.REDIS_PASSWORD else ""
        protocol = "rediss" if self.redis_tls_enabled else "redis"
        ssl_params = "?ssl_cert_reqs=none" if self.redis_tls_enabled else ""
        return f"{protocol}://{password_part}{self.REDIS_HOST}:{self.REDIS_PORT}/{self.CELERY_BROKER_DB}{ssl_params}"

    @computed_field
    @property
    def celery_backend_url(self) -> str:
        """Construct Celery backend URL from Redis components."""
        password_part = f":{self.REDIS_PASSWORD}@" if self.REDIS_PASSWORD else ""
        protocol = "rediss" if self.redis_tls_enabled else "redis"
        ssl_params = "?ssl_cert_reqs=none" if self.redis_tls_enabled else ""
        return f"{protocol}://{password_part}{self.REDIS_HOST}:{self.REDIS_PORT}/{self.CELERY_BACKEND_DB}{ssl_params}"

    # Legacy support - computed properties will be used instead
    CELERY_BROKER_URL: Optional[str] = None
    CELERY_BACKEND_URL: Optional[str] = None

    RELEASE_VERSION: str = "0.1"
    SHOW_SQL_ALCHEMY_QUERIES: int = 0
    SECRET_KEY: str = "super-secret-key"
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = 60 * 24

    # =============================================================================
    # LLM Provider Configuration (via LiteLLM)
    # =============================================================================
    GEMINI_API_KEY: str = ""
    OOZOU_GEMINI_API_KEY: str = ""
    OPENROUTER_API_KEY: str = ""
    OPENAI_API_KEY: str = ""
    ANTHROPIC_API_KEY: str = ""

    # Gemini Context Caching
    GEMINI_CONTEXT_CACHING_ENABLED: bool = True
    GEMINI_CACHE_TTL: str = "3600s"  # 1 hour
    GEMINI_EXPLICIT_CACHING_ENABLED: bool = True
    GEMINI_CACHE_DISPLAY_NAME_PREFIX: str = "cmrs"

    # Default classification model
    DEFAULT_CLASSIFICATION_MODEL: str = "cmrs-classifier"

    # Vertex AI tuned model configuration
    VERTEXAI_PROJECT: str = "snapbycmrs"
    VERTEXAI_LOCATION: str = "us-central1"
    TUNED_MODEL_ENDPOINT: str = "projects/871696812812/locations/us-central1/endpoints/1381303813591269376"

    # Model aliases map (display names -> prioritized model list)
    # Each alias maps to a list of equivalent models in priority order (first available wins)
    # LiteLLM format: "provider/model-name" or just "model-name" for OpenAI
    MODEL_ALIASES: dict = {
        "Auto Routing": ["auto"],  # Special: handled by routing logic
        "CMRS 2.5 Flash Classifier": ["cmrs-classifier"],  # Special: Vertex AI fine-tuned model
        # "Advanced Thinking (preview)": [
        #     "gemini/gemini-2.5-pro-preview-05-06",
        #     "openrouter/google/gemini-2.5-pro-preview-05-06",
        # ],
        # "Thinking": [  # Old: Gemini 2.5 Pro
        #     "gemini/gemini-2.5-pro-exp-03-25",
        #     "openrouter/google/gemini-2.5-pro-exp-03-25",
        # ],
        "Thinking": [
            "gemini/gemini-3-flash-preview",
            "openrouter/google/gemini-3-flash-preview",
        ],
        "Fast": [
            "gemini/gemini-2.5-flash",
            "openrouter/google/gemini-2.5-flash",
        ],
        "Basic": [
            "gemini/gemini-2.5-flash-lite",
            "openrouter/google/gemini-2.5-flash",  # flash-lite not on openrouter, use flash
        ],
    }

    @computed_field
    @property
    def tuned_model_api_base(self) -> str:
        """Full API base URL for the Vertex AI fine-tuned model endpoint."""
        return f"https://{self.VERTEXAI_LOCATION}-aiplatform.googleapis.com/v1beta1/{self.TUNED_MODEL_ENDPOINT}"

    @computed_field
    @property
    def gemini_api_keys(self) -> list[str]:
        """Parse comma-separated Gemini API keys for LiteLLM rotation."""
        return self._parse_api_keys(self.GEMINI_API_KEY, "GEMINI_API_KEY", required=False)

    @computed_field
    @property
    def openrouter_api_keys(self) -> list[str]:
        """Parse comma-separated OpenRouter API keys for LiteLLM rotation."""
        return self._parse_api_keys(self.OPENROUTER_API_KEY, "OPENROUTER_API_KEY", required=False)

    @computed_field
    @property
    def openai_api_keys(self) -> list[str]:
        """Parse comma-separated OpenAI API keys for LiteLLM rotation."""
        return self._parse_api_keys(self.OPENAI_API_KEY, "OPENAI_API_KEY", required=False)

    @computed_field
    @property
    def anthropic_api_keys(self) -> list[str]:
        """Parse comma-separated Anthropic API keys for LiteLLM rotation."""
        return self._parse_api_keys(self.ANTHROPIC_API_KEY, "ANTHROPIC_API_KEY", required=False)

    def _parse_api_keys(self, raw: str, env_var_name: str, required: bool = True) -> list[str]:
        """Parse comma-separated API keys from environment variable.

        Args:
            raw: Raw environment variable value
            env_var_name: Name of the environment variable (for error messages)
            required: If True, raise ValueError when no keys found

        Returns:
            List of parsed API keys
        """
        # Allow unittest.mock.patch attribute setup to retrieve a harmless original
        # value without triggering validation errors.
        try:
            for frame in inspect.stack():
                if frame.filename.endswith('unittest/mock.py') and frame.function in {'__enter__', 'get_original', '__exit__'}:
                    return []
        except Exception:
            pass

        if not raw:
            if required:
                raise ValueError(f"{env_var_name} is not set in .env file or environment.")
            return []

        keys = [key.strip() for key in raw.split(",") if key.strip()]
        if not keys and required:
            raise ValueError(f"{env_var_name} contains no valid keys after parsing.")
        return keys

    def get_api_keys_for_provider(self, provider: str) -> list[str]:
        """Get API keys for a specific provider.

        Args:
            provider: Provider name (gemini, openrouter, openai, anthropic)

        Returns:
            List of API keys for the provider
        """
        provider_map = {
            "gemini": self.gemini_api_keys,
            "openrouter": self.openrouter_api_keys,
            "openai": self.openai_api_keys,
            "anthropic": self.anthropic_api_keys,
        }
        return provider_map.get(provider.lower(), [])

    def get_available_providers(self) -> list[str]:
        """Get list of providers that have API keys configured.

        Returns:
            List of provider names with valid API keys
        """
        providers = []
        if self.gemini_api_keys:
            providers.append("gemini")
        if self.openrouter_api_keys:
            providers.append("openrouter")
        if self.openai_api_keys:
            providers.append("openai")
        if self.anthropic_api_keys:
            providers.append("anthropic")
        return providers

    def is_provider_available(self, provider: str) -> bool:
        """Check if a provider has API keys configured.

        Args:
            provider: Provider name (gemini, openrouter, openai, anthropic)

        Returns:
            True if provider has at least one API key configured
        """
        return len(self.get_api_keys_for_provider(provider)) > 0

    def validate_llm_providers(self) -> None:
        """Validate that at least one LLM provider is configured.

        Raises:
            ValueError: If no LLM provider API keys are configured
        """
        available = self.get_available_providers()
        if not available:
            raise ValueError(
                "No LLM provider API keys configured. "
                "Set at least one of: GEMINI_API_KEY, OPENROUTER_API_KEY, "
                "OPENAI_API_KEY, or ANTHROPIC_API_KEY in your .env file."
            )

    # Rate Limit Handling
    RATE_LIMIT_COOLDOWN_SECONDS: int = 120  # Cooldown when Gemini rate limit hit
    RATE_LIMIT_MAX_RETRIES: int = 10         # Max cooldown retries per batch before skipping

    # Gemini Batch API
    GEMINI_BATCH_API_ENABLED: bool = False
    GEMINI_BATCH_THRESHOLD_ROWS: int = 100000
    # Hard limit for real-time processing — files above this must use the Batch API.
    # Prevents Celery task timeout (2h) for datasets too large for real-time.
    REALTIME_MAX_ROWS: int = 100000
    # GEMINI_BATCH_POLL_INTERVAL: int = 1800  # seconds (30 minutes)
    GEMINI_BATCH_POLL_INTERVAL: int = 30  # seconds
    GEMINI_BATCH_MAX_POLL_HOURS: int = 48

    # AWS S3 Configuration (load from environment)
    AWS_ACCESS_KEY_ID: Optional[str] = None
    AWS_SECRET_ACCESS_KEY: Optional[str] = None
    AWS_S3_ACCESS_KEY_ID: Optional[str] = None
    AWS_S3_SECRET_ACCESS_KEY: Optional[str] = None
    AWS_S3_BUCKET_REGION: str = "ap-southeast-1"
    AWS_S3_BUCKET_NAME: str = ""

    # OpenSearch Configuration
    # Can use either OPENSEARCH_NODE (full URL) or individual HOST/PORT
    OPENSEARCH_NODE: Optional[str] = None  # e.g., https://vpc-xxx.es.amazonaws.com
    OPENSEARCH_HOST: str = "localhost"
    OPENSEARCH_PORT: int = 9200
    OPENSEARCH_USE_SSL: bool = False
    OPENSEARCH_VERIFY_CERTS: bool = False
    OPENSEARCH_USERNAME: Optional[str] = None
    OPENSEARCH_PASSWORD: Optional[str] = None
    OPENSEARCH_INDEX_PREFIX: str = "cmrs"
    OPENSEARCH_ENABLED: bool = True

    @computed_field
    @property
    def opensearch_hosts(self) -> list:
        """Construct OpenSearch hosts list."""
        # If OPENSEARCH_NODE is provided, use it directly
        if self.OPENSEARCH_NODE:
            return [self.OPENSEARCH_NODE]
        # Otherwise construct from individual components
        protocol = "https" if self.OPENSEARCH_USE_SSL else "http"
        return [f"{protocol}://{self.OPENSEARCH_HOST}:{self.OPENSEARCH_PORT}"]


config: Config = Config()
