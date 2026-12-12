"""Backend settings from environment variables (see .env.example)."""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Demand Forecasting & Inventory Optimization API"
    api_prefix: str = "/api/v1"
    run_tag: str | None = None          # defaults to artifacts/LATEST_RUN
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"  # Streamlit dashboard
    torch_worker_timeout_s: int = 120


settings = Settings()
