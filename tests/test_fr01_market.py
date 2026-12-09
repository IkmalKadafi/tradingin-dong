from datetime import date
from pathlib import Path

import pytest

from hermes_idx.db.database import init_db
from hermes_idx.market.holidays import get_holiday_name, is_idx_trading_day
from hermes_idx.market.ihsg_regime import classify_ihsg_regime, fetch_ihsg_regime


def test_is_idx_trading_day_rejects_weekend_and_holiday() -> None:
    assert is_idx_trading_day(date(2026, 12, 5)) is False
    assert is_idx_trading_day(date(2026, 12, 6)) is False
    assert is_idx_trading_day(date(2026, 8, 17)) is False
    assert is_idx_trading_day(date(2026, 12, 8)) is True

    holiday_name = get_holiday_name(date(2026, 8, 17))
    assert holiday_name is not None and len(holiday_name) > 0


def test_classify_ihsg_regime_bullish() -> None:
    closes = [7000.0 + i * 10.0 for i in range(60)]
    result = classify_ihsg_regime(closes, as_of="2026-12-08")

    assert result.regime == "BULLISH"
    assert result.close > result.ma20 > result.ma50


def test_classify_ihsg_regime_bearish() -> None:
    closes = [7600.0 - i * 10.0 for i in range(60)]
    result = classify_ihsg_regime(closes, as_of="2026-12-08")

    assert result.regime == "BEARISH"
    assert result.close < result.ma50


def test_classify_ihsg_regime_sideways() -> None:
    closes = [7200.0 + (20.0 if i % 2 == 0 else -20.0) for i in range(60)]
    result = classify_ihsg_regime(closes, as_of="2026-12-08")

    assert result.regime == "SIDEWAYS"


def test_classify_ihsg_regime_requires_50_bars() -> None:
    closes = [7200.0 + i for i in range(20)]
    with pytest.raises(ValueError):
        classify_ihsg_regime(closes)


def test_fetch_ihsg_regime_uses_sqlite_cache(tmp_path: Path) -> None:
    db_path = tmp_path / "ihsg_cache.db"
    init_db(db_path)
    calls = 0

    def mock_fetcher() -> list[float]:
        nonlocal calls
        calls += 1
        return [7000.0 + i * 10.0 for i in range(60)]

    first = fetch_ihsg_regime(
        db_path=db_path,
        cache_ttl_seconds=3600,
        fetcher=mock_fetcher,
    )
    assert first.cache_hit is False
    assert first.regime == "BULLISH"
    assert calls == 1

    second = fetch_ihsg_regime(
        db_path=db_path,
        cache_ttl_seconds=3600,
        fetcher=mock_fetcher,
    )
    assert second.cache_hit is True
    assert second.regime == "BULLISH"
    assert calls == 1
