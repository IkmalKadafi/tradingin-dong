"""IHSG (^JKSE) market regime classifier and SQLite-cached yfinance fetcher."""

from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import yfinance as yf
from pydantic import BaseModel

from hermes_idx.clients.base import read_cache, write_cache
from hermes_idx.db.database import db_session

WIB = ZoneInfo("Asia/Jakarta")
IHSG_CACHE_KEY = "market:ihsg_regime"

RegimeType = Literal["BULLISH", "SIDEWAYS", "BEARISH"]


class IhsgRegimeResult(BaseModel):
    """Classified IHSG market regime and moving-average snapshot."""

    regime: RegimeType
    close: float
    change_pct: float
    ma20: float
    ma50: float
    ma20_slope_pct: float
    as_of: str = ""
    source: str = "yfinance"
    cache_hit: bool = False


def classify_ihsg_regime(
    closes: Sequence[float],
    as_of: str = "",
) -> IhsgRegimeResult:
    """Classify IHSG regime (BULLISH, SIDEWAYS, BEARISH) from daily closing prices."""
    if len(closes) < 50:
        raise ValueError(f"At least 50 closing bars are required, got {len(closes)}")

    close = float(closes[-1])
    prev_close = float(closes[-2])
    change_pct = ((close - prev_close) / prev_close * 100.0) if prev_close else 0.0

    ma20 = sum(float(c) for c in closes[-20:]) / 20.0
    ma50 = sum(float(c) for c in closes[-50:]) / 50.0
    ma20_prev5 = sum(float(c) for c in closes[-25:-5]) / 20.0
    ma20_slope_pct = ((ma20 - ma20_prev5) / ma20_prev5 * 100.0) if ma20_prev5 else 0.0

    if change_pct <= -3.0 or (close < ma50 and (ma20 < ma50 or change_pct <= -2.0)):
        regime: RegimeType = "BEARISH"
    elif close > ma20 > ma50 and ma20_slope_pct >= 0.0:
        regime = "BULLISH"
    else:
        regime = "SIDEWAYS"

    return IhsgRegimeResult(
        regime=regime,
        close=round(close, 2),
        change_pct=round(change_pct, 2),
        ma20=round(ma20, 2),
        ma50=round(ma50, 2),
        ma20_slope_pct=round(ma20_slope_pct, 2),
        as_of=as_of,
    )


def _fetch_jkse_closes_yfinance() -> list[float]:
    history = yf.Ticker("^JKSE").history(period="6mo", interval="1d")
    if history.empty or "Close" not in history:
        raise RuntimeError("yfinance returned empty history for ^JKSE")
    return [float(val) for val in history["Close"].dropna().tolist()]


def fetch_ihsg_regime(
    db_path: Path,
    cache_ttl_seconds: int = 3600,
    fetcher: Callable[[], Sequence[float]] | None = None,
) -> IhsgRegimeResult:
    """Fetch ^JKSE closes (or cached result) and return classified IHSG regime."""
    if cache_ttl_seconds > 0:
        with db_session(db_path) as conn:
            cached = read_cache(conn, IHSG_CACHE_KEY)
        if isinstance(cached, dict):
            result = IhsgRegimeResult.model_validate(cached)
            return result.model_copy(update={"cache_hit": True})

    fetch_fn = fetcher or _fetch_jkse_closes_yfinance
    closes = fetch_fn()
    as_of = datetime.now(WIB).strftime("%Y-%m-%d")
    result = classify_ihsg_regime(closes, as_of=as_of)

    if cache_ttl_seconds > 0:
        with db_session(db_path) as conn:
            write_cache(
                conn,
                IHSG_CACHE_KEY,
                "yfinance",
                result.model_dump(),
                cache_ttl_seconds,
            )

    return result
