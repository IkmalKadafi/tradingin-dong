"""FR-02 Intraday Trigger pipeline (09.15-15.45 WIB) without EOD broker-flow mixing."""

from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from hermes_idx.clients.idx_edge import IdxEdgeClient
from hermes_idx.db.database import get_circuit_breaker_status, is_manual_paused
from hermes_idx.market.holidays import is_idx_trading_day
from hermes_idx.pipelines.watchlist import WatchlistItem, load_watchlist
from hermes_idx.screener.technicals import round_to_idx_tick

WIB = ZoneInfo("Asia/Jakarta")


class IntradayBar(BaseModel):
    """Intraday price and volume snapshot for a Watchlist ticker."""

    ticker: str
    last_price: float
    day_open: float
    day_high: float
    day_low: float
    intraday_volume: float
    avg_volume_20d: float
    spread_pct: float | None = None


class IntradayTriggerEvent(BaseModel):
    """Intraday trigger event ready for Stage 2 reasoning and chart generation."""

    ticker: str
    scan_phase: Literal["INTRADAY"] = "INTRADAY"
    trigger_type: Literal["BREAKOUT_VOLUME", "PULLBACK_BOUNCE", "MOMENTUM_SURGE"]
    last_price: float
    volume_ratio: float
    suggested_entry: int
    suggested_tp1: int
    suggested_sl: int
    watchlist_eod_date: str


class IntradayScanResult(BaseModel):
    """Result envelope for an Intraday Trigger scan execution."""

    skipped: bool = False
    skip_reason: str | None = None
    watchlist_count: int = 0
    triggers: list[IntradayTriggerEvent] = Field(default_factory=list)


def _extract_bar_from_payload(ticker: str, payload: Any) -> IntradayBar | None:
    if isinstance(payload, dict) and isinstance(payload.get("data"), (dict, list)):
        payload = payload["data"]

    if isinstance(payload, dict) and "last_price" in payload:
        last_price = float(payload["last_price"])
        return IntradayBar(
            ticker=ticker,
            last_price=last_price,
            day_open=float(payload.get("day_open", last_price)),
            day_high=float(payload.get("day_high", last_price)),
            day_low=float(payload.get("day_low", last_price)),
            intraday_volume=float(payload.get("intraday_volume", 0.0)),
            avg_volume_20d=float(payload.get("avg_volume_20d", 0.0)),
            spread_pct=(
                float(payload["spread_pct"])
                if payload.get("spread_pct") is not None
                else None
            ),
        )

    rows: Any = None
    if isinstance(payload, dict):
        rows = payload.get("rows") or payload.get("candles") or payload.get("bars")
    elif isinstance(payload, list):
        rows = payload

    if not isinstance(rows, list) or not rows:
        return None

    valid_rows = [r for r in rows if isinstance(r, dict) and r.get("close") is not None]
    if not valid_rows:
        return None

    latest = valid_rows[-1]
    last_price = float(latest["close"])
    day_open = float(valid_rows[0].get("open", last_price))
    day_high = max(float(r.get("high", last_price)) for r in valid_rows)
    day_low = min(float(r.get("low", last_price)) for r in valid_rows)
    total_vol = sum(float(r.get("volume", 0.0)) for r in valid_rows)
    avg_vol = float(latest.get("avg_volume_20d", total_vol))
    return IntradayBar(
        ticker=ticker,
        last_price=last_price,
        day_open=day_open,
        day_high=day_high,
        day_low=day_low,
        intraday_volume=total_vol,
        avg_volume_20d=avg_vol,
    )


def fetch_intraday_bar(
    ticker: str,
    idx_client: IdxEdgeClient,
    endpoint: str = "/api/chart/{ticker}",
) -> IntradayBar | None:
    """Fetch current intraday OHLCV bar from IDX Edge without calling broker endpoints."""
    if "{ticker}" in endpoint:
        target_ep = endpoint.format(ticker=ticker)
        params = None
    else:
        target_ep = endpoint
        params = {"ticker": ticker}

    res = idx_client.get(target_ep, params=params, cache_ttl_seconds=0)
    if not res.ok:
        return None

    return _extract_bar_from_payload(ticker, res.data)


def evaluate_intraday_trigger(
    item: WatchlistItem,
    bar: IntradayBar,
    min_volume_ratio: float = 1.2,
    max_spread_pct: float = 2.0,
) -> IntradayTriggerEvent | None:
    """Evaluate intraday price action & volume triggers against the EOD watchlist item."""
    if bar.spread_pct is not None and bar.spread_pct > max_spread_pct:
        return None
    if bar.last_price <= item.suggested_sl:
        return None

    volume_ratio = (
        bar.intraday_volume / bar.avg_volume_20d if bar.avg_volume_20d > 0 else 0.0
    )

    trigger_type: Literal["BREAKOUT_VOLUME", "PULLBACK_BOUNCE", "MOMENTUM_SURGE"] | None = None
    if bar.last_price >= item.eod_resistance_20d and volume_ratio >= min_volume_ratio:
        trigger_type = "BREAKOUT_VOLUME"
    elif (
        bar.day_low <= item.eod_support_20d * 1.015
        and bar.last_price > bar.day_open
        and volume_ratio >= 1.0
    ):
        trigger_type = "PULLBACK_BOUNCE"
    elif (
        bar.last_price >= item.eod_close * 1.015
        and volume_ratio >= min_volume_ratio * 1.15
    ):
        trigger_type = "MOMENTUM_SURGE"

    if trigger_type is None:
        return None

    entry = round_to_idx_tick(bar.last_price, "nearest")
    if item.suggested_tp1 <= entry or item.suggested_sl >= entry:
        return None

    return IntradayTriggerEvent(
        ticker=item.ticker,
        trigger_type=trigger_type,
        last_price=round(bar.last_price, 2),
        volume_ratio=round(volume_ratio, 2),
        suggested_entry=entry,
        suggested_tp1=item.suggested_tp1,
        suggested_sl=item.suggested_sl,
        watchlist_eod_date=item.scan_date,
    )


def run_intraday_trigger_scan(
    db_path: Path,
    idx_client: IdxEdgeClient,
    now_wib: datetime | None = None,
    force: bool = False,
    endpoint: str = "/api/chart/{ticker}",
    min_volume_ratio: float = 1.2,
) -> IntradayScanResult:
    """Monitor the EOD watchlist intraday based solely on price action and volume."""
    dt = now_wib or datetime.now(WIB)
    if not force and not is_idx_trading_day(dt):
        return IntradayScanResult(skipped=True, skip_reason="NON_TRADING_DAY")

    if not force and is_manual_paused(db_path):
        return IntradayScanResult(skipped=True, skip_reason="MANUAL_PAUSED")

    if not force and get_circuit_breaker_status(db_path) != "ACTIVE":
        return IntradayScanResult(skipped=True, skip_reason="CIRCUIT_BREAKER_HALT")

    watchlist = load_watchlist(db_path)
    if watchlist is None or not watchlist.items:
        return IntradayScanResult(skipped=True, skip_reason="EMPTY_WATCHLIST")

    triggers: list[IntradayTriggerEvent] = []
    for item in watchlist.items:
        bar = fetch_intraday_bar(item.ticker, idx_client=idx_client, endpoint=endpoint)
        if bar is None:
            continue
        event = evaluate_intraday_trigger(
            item=item,
            bar=bar,
            min_volume_ratio=min_volume_ratio,
        )
        if event is not None:
            triggers.append(event)

    return IntradayScanResult(
        skipped=False,
        watchlist_count=len(watchlist.items),
        triggers=triggers,
    )
