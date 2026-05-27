"""
ingestion/settings.py
──────────────────────
Centralised configuration loaded from environment variables / .env file.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    football_api_key: str = "YOUR_KEY_HERE"
    competition_code: str = "PL"
    season: int = 2024
    duckdb_path: str = "data/processed/football.duckdb"
    raw_data_path: str = "data/raw"
    log_level: str = "INFO"
