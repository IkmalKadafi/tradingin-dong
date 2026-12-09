from pathlib import Path

import pytest
from pydantic import ValidationError

from hermes_idx.config import load_settings


def test_load_default_config_json(tmp_path: Path) -> None:
    empty_env = tmp_path / ".env.empty"
    empty_env.write_text("", encoding="utf-8")

    settings = load_settings(
        config_path=Path("config/config.json"),
        env_file=empty_env,
    )

    assert settings.app.timezone == "Asia/Jakarta"
    assert settings.app.heartbeat_time_wib == "08:20"
    assert settings.app.idx_edge_daily_quota == 1000
    assert settings.app.zapi_monthly_quota == 600
    assert settings.app.zapi_daily_hard_cap == 25
    assert settings.app.virtual_capital_idr == 100_000_000


def test_env_settings_override_via_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("IDX_EDGE_API_KEY", "idx-key-123")
    monkeypatch.setenv("ZAPI_API_KEY", "zapi-key-456")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key-789")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "bot-token-abc")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "99887766")
    custom_db = tmp_path / "custom.db"
    monkeypatch.setenv("DB_PATH", str(custom_db))

    settings = load_settings(
        config_path=Path("config/config.json"),
        env_file=None,
    )

    assert settings.env.idx_edge_api_key == "idx-key-123"
    assert settings.env.zapi_api_key == "zapi-key-456"
    assert settings.env.gemini_api_key == "gem-key-789"
    assert settings.env.telegram_bot_token == "bot-token-abc"
    assert settings.env.telegram_chat_id == "99887766"
    assert settings.env.db_path == custom_db


def test_missing_config_file_raises_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.json"
    with pytest.raises(FileNotFoundError):
        load_settings(config_path=missing, env_file=None)


def test_invalid_zapi_daily_cap_rejected(tmp_path: Path) -> None:
    bad_config = tmp_path / "bad_config.json"
    bad_config.write_text(
        """
        {
          "timezone": "Asia/Jakarta",
          "heartbeat_time_wib": "08:20",
          "idx_edge_base_url": "https://stock.arjum.com",
          "zapi_base_url": "https://zapi.ink",
          "idx_edge_daily_quota": 1000,
          "zapi_monthly_quota": 600,
          "zapi_daily_hard_cap": 700,
          "zapi_idx_max_cost": 2,
          "zapi_pluang_stockbit_max_cost": 5,
          "virtual_capital_idr": 100000000,
          "max_risk_per_trade_pct": 1.5,
          "max_open_positions": 5,
          "buy_fee_pct": 0.15,
          "sell_fee_pct": 0.25,
          "slippage_pct": 0.20,
          "circuit_breaker_max_dd_pct": 10.0,
          "circuit_breaker_consecutive_sl": 5
        }
        """,
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_settings(config_path=bad_config, env_file=None)
