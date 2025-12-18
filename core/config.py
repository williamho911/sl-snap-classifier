from enum import Enum
from typing import Optional

from pydantic import PostgresDsn, RedisDsn, computed_field
from pydantic_settings import BaseSettings


class EnvironmentType(str, Enum):
    DEVELOPMENT = "development"
    PRODUCTION = "production"
    TEST = "test"


class BaseConfig(BaseSettings):
    model_config = {"case_sensitive": True, "env_file": ".env", "env_file_encoding": "utf-8"}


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
    
    REDIS_URL: RedisDsn = "redis://localhost:6379/7"
    RELEASE_VERSION: str = "0.1"
    SHOW_SQL_ALCHEMY_QUERIES: int = 0
    SECRET_KEY: str = "super-secret-key"
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = 60 * 24
    CELERY_BROKER_URL: str = "redis://localhost:6379/1"
    CELERY_BACKEND_URL: str = "redis://localhost:6379/2"
    GEMINI_API_KEY: str = "your_gemini_api_key_here"
    
    # AWS S3 Configuration
    AWS_ACCESS_KEY_ID: str = "YOUR_AWS_ACCESS_KEY_ID_HERE"
    AWS_SECRET_ACCESS_KEY: str = "YOUR_AWS_SECRET_ACCESS_KEY_HERE"
    AWS_S3_ACCESS_KEY_ID: str = "YOUR_AWS_ACCESS_KEY_ID_HERE"
    AWS_S3_SECRET_ACCESS_KEY: str = "YOUR_AWS_SECRET_ACCESS_KEY_HERE"
    AWS_S3_BUCKET_REGION: str = "ap-southeast-1"  # Fixed region - ap-southeast-7 doesn't exist
    AWS_S3_BUCKET_NAME: str = "demo-bucket-cmrs"


config: Config = Config()
