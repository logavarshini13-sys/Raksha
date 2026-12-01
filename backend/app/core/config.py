"""Application configuration with environment-based secret management."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "DISASTER-X"
    app_env: str = Field(default="development", pattern="^(development|test|staging|production)$")
    debug: bool = False
    log_level: str = "INFO"

    secret_key: str = Field(
        default="dev-only-change-before-production-minimum-32-chars",
        min_length=32,
    )
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = Field(default=60, ge=5, le=1440)
    allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://localhost:3000"]
    )
    rate_limit_per_minute: int = Field(default=120, ge=10, le=10000)

    active_region_code: str = "chennai_gcc"
    regions_config_dir: Path = Path("configs/regions")
    security_config_path: Path = Path("configs/security.yaml")
    models_config_path: Path = Path("configs/models.yaml")

    database_url: str = "sqlite:///./disaster_x_dev.db"
    storage_backend: str = Field(default="local", pattern="^(local|gcs|firebase)$")
    local_storage_dir: Path = Path("data/storage")
    gcs_bucket_name: str = ""

    # Firebase (Auth, Cloud Firestore, Firebase Cloud Storage)
    firebase_enabled: bool = False
    firebase_project_id: str = ""
    firebase_credentials_path: str = ""
    firebase_storage_bucket: str = ""

    # Google AI (Gemini API / Vertex AI)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    vertex_ai_project_id: str = ""
    vertex_ai_location: str = "asia-south1"

    # Google Earth Engine
    gee_project_id: str = ""
    gee_service_account_email: str = ""
    gee_private_key_path: str = ""

    # Google Maps Platform (Server-side API key)
    google_maps_api_key: str = ""

    # ISRO / NRSC Services
    bhuvan_base_url: str = "https://bhuvan-vec1.nrsc.gov.in/bhuvan/wms"
    bhuvan_api_token: str = ""
    ndem_enabled: bool = False
    ndem_base_url: str = "https://ndem.nrsc.gov.in"
    ndem_username: str = ""
    ndem_password: str = ""

    inference_profile: str = Field(
        default="cpu_onnx", pattern="^(cpu_onnx|gpu_pytorch|edge_tensorrt)$"
    )
    max_upload_mb: int = Field(default=500, ge=1, le=5120)

    @model_validator(mode="after")
    def validate_production_constraints(self) -> Settings:
        """Prevent running production with insecure default secrets or local-only storage."""
        if self.app_env == "production":
            if self.secret_key.startswith("dev-only-"):
                raise ValueError("Production requires a non-default SECRET_KEY.")
            if self.storage_backend == "local":
                raise ValueError("Production requires cloud storage (gcs or firebase).")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()


def load_yaml_config(path: Path) -> dict[str, Any]:
    """Load a YAML configuration file safely."""
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML file: {path}")
    return data
