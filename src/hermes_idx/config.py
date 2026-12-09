"""Application configuration and environment settings loader."""

import json
from pathlib import Path

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppConfig(BaseModel):
    """Static operational parameters loaded from config/config.json."""

    timezone: str = "Asia/Jakarta"
    heartbeat_time_wib: str = "08:20"
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_fallback_models: list[str] = Field(
        default_factory=lambda: ["gemini-3.5-flash", "gemini-3.1-flash-lite"]
    )
    idx_edge_base_url: str = "https://stock.arjum.com"
    zapi_base_url: str = "https://api.zapi.ink"
    idx_edge_daily_quota: int = Field(gt=0)
    zapi_monthly_quota: int = Field(gt=0)
    zapi_daily_hard_cap: int = Field(gt=0)
    zapi_idx_max_cost: int = Field(gt=0)
    zapi_pluang_stockbit_max_cost: int = Field(gt=0)
    virtual_capital_idr: int = Field(gt=0)
    max_risk_per_trade_pct: float = Field(gt=0)
    max_open_positions: int = Field(gt=0)
    buy_fee_pct: float = Field(ge=0)
    sell_fee_pct: float = Field(ge=0)
    slippage_pct: float = Field(ge=0)
    circuit_breaker_max_dd_pct: float = Field(gt=0)
    circuit_breaker_consecutive_sl: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_zapi_quota_bounds(self) -> "AppConfig":
        """Ensure daily Zap cap never exceeds the monthly Zap quota."""
        if self.zapi_daily_hard_cap > self.zapi_monthly_quota:
            raise ValueError(
                "zapi_daily_hard_cap must be <= zapi_monthly_quota"
            )
        return self


class EnvSettings(BaseSettings):
    """Runtime secrets and environment overrides loaded from .env and OS env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    idx_edge_api_key: str = ""
    zapi_api_key: str = ""
    gemini_api_key: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    db_path: Path = Path("data/hermes_idx.db")
    log_level: str = "INFO"


class Settings(BaseModel):
    """Combined application configuration and environment settings."""

    app: AppConfig
    env: EnvSettings


def load_settings(
    config_path: Path = Path("config/config.json"),
    env_file: Path | None = Path(".env"),
) -> Settings:
    """Load and validate application config JSON and environment settings."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    app_config = AppConfig.model_validate(raw_config)
    env_settings = EnvSettings(_env_file=env_file)
    return Settings(app=app_config, env=env_settings)
