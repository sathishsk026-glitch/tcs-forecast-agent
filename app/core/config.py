"""
Centralized application configuration.

All runtime configuration is read from environment variables (optionally via a
`.env` file). Nothing in this codebase should read `os.environ` directly
outside of this module -- import `settings` instead.
"""

import os
from functools import lru_cache
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # ------------------------------------------------------------------ #
    # General
    # ------------------------------------------------------------------ #
    APP_NAME: str = "TCS Financial Forecast Agent"
    APP_VERSION: str = "2.0.0"
    ENVIRONMENT: str = Field(default="development", description="development | staging | production")
    DEBUG: bool = False
    API_V1_PREFIX: str = "/api/v1"

    # CORS - comma separated origins in .env, e.g. "http://localhost:3000,http://localhost:5173"
    CORS_ORIGINS: str = "*"

    # ------------------------------------------------------------------ #
    # Database (PostgreSQL)
    # ------------------------------------------------------------------ #
    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = "postgres"
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "tcs_forecast_agent"

    # If DATABASE_URL is explicitly set, it takes precedence over the
    # individual POSTGRES_* fields above.
    DATABASE_URL: str | None = None

    DB_POOL_SIZE: int = 5
    DB_MAX_OVERFLOW: int = 10
    DB_POOL_TIMEOUT: int = 30
    DB_ECHO: bool = False

    # ------------------------------------------------------------------ #
    # Google Gemini / LangChain
    # ------------------------------------------------------------------ #
    GOOGLE_API_KEY: str = Field(default="", description="Google Gemini API key")

    GEMINI_CHAT_MODEL: str = "gemini-2.5-flash"
    GEMINI_EXTRACTION_MODEL: str = "gemini-2.5-flash"
    GEMINI_EMBEDDING_MODEL: str = "models/gemini-embedding-001"
    LLM_TEMPERATURE_REASONING: float = 0.2
    LLM_TEMPERATURE_EXTRACTION: float = 0.0
    LLM_REQUEST_TIMEOUT_SECONDS: int = 120
    LLM_MAX_RETRIES: int = 2

    # ------------------------------------------------------------------ #
    # Data sources / RAG
    # ------------------------------------------------------------------ #
    REPORTS_DIR: str = "data/reports"
    TRANSCRIPTS_DIR: str = "data/transcripts"
    VECTORSTORE_DIR: str = "data/vectorstore"
    CHROMA_COLLECTION_NAME: str = "tcs_earnings_transcripts"
    RAG_CHUNK_SIZE: int = 1500
    RAG_CHUNK_OVERLAP: int = 150
    RAG_TOP_K: int = 8
    DEFAULT_N_QUARTERS: int = 3
    MAX_REPORT_TEXT_CHARS: int = 20000

    # ------------------------------------------------------------------ #
    # Optional market data tool
    # ------------------------------------------------------------------ #
    ENABLE_MARKET_DATA_TOOL: bool = True
    MARKET_DATA_TICKER: str = "TCS.NS"

    # ------------------------------------------------------------------ #
    # Logging
    # ------------------------------------------------------------------ #
    LOG_LEVEL: str = "INFO"
    LOG_DIR: str = "logs"
    LOG_FILE_NAME: str = "app.log"
    LOG_JSON: bool = False

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    @field_validator("ENVIRONMENT")
    @classmethod
    def _validate_environment(cls, v: str) -> str:
        allowed = {"development", "staging", "production"}
        if v.lower() not in allowed:
            raise ValueError(f"ENVIRONMENT must be one of {allowed}")
        return v.lower()

    @property
    def cors_origins_list(self) -> List[str]:
        if self.CORS_ORIGINS.strip() == "*":
            return ["*"]
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    @property
    def sqlalchemy_database_uri(self) -> str:
        """Build the PostgreSQL connection string (psycopg2 driver)."""
        if self.DATABASE_URL:
            return self.DATABASE_URL
        return (
            f"postgresql+psycopg2://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (singleton)."""
    return Settings()


settings = get_settings()

# LangChain's Google GenAI clients (ChatGoogleGenerativeAI,
# GoogleGenerativeAIEmbeddings) fall back to reading the GOOGLE_API_KEY
# environment variable if no api_key/google_api_key kwarg is passed.
# Propagate it here so the rest of the app never touches os.environ
# directly for secrets.
if settings.GOOGLE_API_KEY:
    os.environ["GOOGLE_API_KEY"] = settings.GOOGLE_API_KEY
