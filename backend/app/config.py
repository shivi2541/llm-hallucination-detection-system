"""Application configuration loaded exclusively from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed runtime settings for the FastAPI backend."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "LLM Hallucination Detection System"
    app_env: str = "development"
    log_level: str = "INFO"

    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Hugging Face DeBERTa-v3-base settings
    deberta_model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    checkpoint_path: Optional[str] = None
    hf_token: Optional[str] = None
    device: str = "auto"
    max_seq_length: int = Field(default=512, ge=64, le=1024)
    load_model_on_startup: bool = True

    # Semantic similarity embedding model (Transformers + PyTorch)
    similarity_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Google Gemini API settings (loaded only from environment / .env)
    gemini_api_key: Optional[str] = None
    gemini_model: str = "gemini-2.5-flash"
    gemini_timeout_seconds: float = Field(default=30.0, gt=1.0, le=120.0)

    # Input limits & scoring thresholds
    max_input_chars: int = Field(default=12000, ge=100, le=100000)
    deberta_weight: float = Field(default=1.0 / 3.0, ge=0.0, le=1.0)
    gemini_weight: float = Field(default=1.0 / 3.0, ge=0.0, le=1.0)
    semantic_weight: float = Field(default=1.0 / 3.0, ge=0.0, le=1.0)
    hallucination_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    uncertain_threshold: float = Field(default=0.35, ge=0.0, le=1.0)

    # Evaluation dataset settings
    datasets_dir: str = str(BACKEND_ROOT.parent / "datasets")
    max_eval_samples: int = Field(default=200, ge=1, le=5000)
    eval_batch_size: int = Field(default=16, ge=1, le=128)

    @field_validator("checkpoint_path", "gemini_api_key", "hf_token", mode="before")
    @classmethod
    def _empty_string_to_none(cls, value: Optional[str]) -> Optional[str]:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def cors_origin_list(self) -> List[str]:
        """Parse comma-separated CORS origins into a clean list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @staticmethod
    def _resolve_relative_to_backend(raw_path: str) -> Path:
        candidate = Path(raw_path)
        if candidate.is_absolute():
            return candidate
        return (BACKEND_ROOT / candidate).resolve()

    @property
    def resolved_datasets_dir(self) -> Path:
        """Resolve datasets directory relative to backend root when not absolute."""
        return self._resolve_relative_to_backend(self.datasets_dir)

    @property
    def resolved_checkpoint_path(self) -> Optional[Path]:
        """Resolve optional local checkpoint path relative to backend root."""
        if not self.checkpoint_path:
            return None
        return self._resolve_relative_to_backend(self.checkpoint_path)

    @property
    def is_gemini_configured(self) -> bool:
        """Return True when a non-empty Gemini API key is configured."""
        return bool(self.gemini_api_key and self.gemini_api_key.strip())


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
