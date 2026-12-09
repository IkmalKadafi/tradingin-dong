"""FR-02 EOD Deep Scan pipeline (17.30-19.00 WIB) using official daily broker flow."""

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import pandas as pd
from pydantic import BaseModel

from hermes_idx.bot.telegram_bot import is_manual_paused
from hermes_idx.clients.idx_edge import IdxEdgeClient
from hermes_idx.market.gatekeeper import BoardSnapshot, normalize_ticker
from hermes_idx.market.holidays import is_idx_trading_day
from hermes_idx.pipelines.watchlist import (
    WatchlistItem,
    WatchlistSnapshot,
    save_watchlist,
)
from hermes_idx.screener.stage1 import run_stage1_screener

WIB = ZoneInfo("Asia/Jakarta")


class BrokerFlowSummary(BaseModel):
    """Daily EOD broker accumulation/distribution verdict from IDX Edge."""

    ticker: str
    net_buy_value: float = 0.0
    verdict: Literal["ACCUMULATION", "NEUTRAL", "DISTRIBUTION"] = "NEUTRAL"


class EodScanResult(BaseModel):
    """Result envelope for an EOD Deep Scan execution."""

    skipped: bool = False
    skip_reason: str | None = None
    watchlist: WatchlistSnapshot | None = None
    vetoed_count: int = 0
    total_evaluated: int = 0


def classify_broker_flow(
    net_buy_value: float,
    threshold_idr: float = 1_000_000_000.0,
) -> Literal["ACCUMULATION", "NEUTRAL", "DISTRIBUTION"]:
    """Classify EOD broker net value into ACCUMULATION, NEUTRAL, or DISTRIBUTION."""
    if net_buy_value >= threshold_idr:
        return "ACCUMULATION"
    if net_buy_value <= -threshold_idr:
        return "DISTRIBUTION"
    return "NEUTRAL"


def _extract_net_buy_value(payload: Any) -> float:
    if not isinstance(payload, dict):
        return 0.0
    for key in ("net_buy_value", "net_buy", "net_value", "foreign_net"):
        if key in payload and payload[key] is not None:
            return float(payload[key])

    brokers = payload.get("brokers")
    if isinstance(brokers, list) and brokers:
        nvals = [
            float(b["nval"])
            for b in brokers
            if isinstance(b, dict) and b.get("nval") is not None
        ]
        if nvals:
            top5 = sorted(nvals, key=abs, reverse=True)[:5]
            return sum(top5)

    for nested_key in ("data", "summary"):
        nested = payload.get(nested_key)
        if isinstance(nested, dict):
            return _extract_net_buy_value(nested)
    return 0.0


def fetch_eod_broker_flow(
    ticker: str,
    idx_client: IdxEdgeClient,
    summary_endpoint: str = "/api/broker-summary/{ticker}",
) -> BrokerFlowSummary:
    """Fetch official daily broker flow for a ticker via IDX Edge."""
    norm = normalize_ticker(ticker)
    if "{ticker}" in summary_endpoint:
        endpoint = summary_endpoint.format(ticker=norm)
        params = None
    else:
        endpoint = summary_endpoint
        params = {"ticker": norm}

    res = idx_client.get(
        endpoint,
        params=params,
        cache_ttl_seconds=43200,
    )
    if not res.ok:
        return BrokerFlowSummary(ticker=norm, net_buy_value=0.0, verdict="NEUTRAL")

    net_val = _extract_net_buy_value(res.data)
    return BrokerFlowSummary(
        ticker=norm,
        net_buy_value=net_val,
        verdict=classify_broker_flow(net_val),
    )


def fetch_screener_tickers(
    idx_client: IdxEdgeClient,
    limit: int = 20,
    endpoint: str = "/api/screener/latest",
) -> list[str]:
    """Fetch candidate stock tickers from IDX Edge screener endpoint."""
    res = idx_client.get(endpoint, cache_ttl_seconds=1800)
    if not res.ok or not isinstance(res.data, dict):
        return []

    rows = res.data.get("rows") or res.data.get("data") or res.data.get("items") or []
    if not isinstance(rows, list):
        return []

    tickers: list[str] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        code = row.get("stock_code") or row.get("ticker") or row.get("code")
        if not isinstance(code, str) or not code.strip():
            continue
        norm = normalize_ticker(code)
        if norm not in seen:
            seen.add(norm)
            tickers.append(norm)
        if len(tickers) >= limit:
            break
    return tickers


def fetch_history_ohlcv(
    ticker: str,
    idx_client: IdxEdgeClient,
    endpoint_template: str = "/api/history/{ticker}",
) -> pd.DataFrame | None:
    """Fetch daily OHLCV DataFrame sorted ascending from IDX Edge history endpoint."""
    norm = normalize_ticker(ticker)
    endpoint = endpoint_template.format(ticker=norm)
    res = idx_client.get(endpoint, cache_ttl_seconds=3600)
    if not res.ok or not isinstance(res.data, dict):
        return None

    rows = res.data.get("rows") or res.data.get("data") or []
    if not isinstance(rows, list) or not rows:
        return None

    records: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        dt_val = row.get("date") or row.get("Date")
        if not dt_val or row.get("close") is None:
            continue
        close_val = float(row["close"])
        records.append(
            {
                "Date": dt_val,
                "Open": float(row.get("open", close_val)),
                "High": float(row.get("high", close_val)),
                "Low": float(row.get("low", close_val)),
                "Close": close_val,
                "Volume": float(row.get("volume", 0.0)),
            }
        )

    if not records:
        return None

    df = pd.DataFrame(records)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index()
    return df[["Open", "High", "Low", "Close", "Volume"]]


def run_eod_deep_scan(
    universe_ohlcv: dict[str, pd.DataFrame],
    board_snapshot: BoardSnapshot,
    db_path: Path,
    idx_client: IdxEdgeClient | None = None,
    now_wib: datetime | None = None,
    force: bool = False,
    dry_run: bool = False,
    max_watchlist: int = 5,
    broker_fetcher: Callable[[str], BrokerFlowSummary] | None = None,
    spread_pct_map: dict[str, float] | None = None,
) -> EodScanResult:
    """Run EOD Deep Scan (Stage 1 + daily broker flow) and persist Watchlist Besok."""
    dt = now_wib or datetime.now(WIB)
    if not force and not is_idx_trading_day(dt):
        return EodScanResult(skipped=True, skip_reason="NON_TRADING_DAY")

    if not force and is_manual_paused(db_path):
        return EodScanResult(skipped=True, skip_reason="MANUAL_PAUSED")

    broker_summaries: dict[str, BrokerFlowSummary] = {}
    for raw_ticker in universe_ohlcv:
        norm = normalize_ticker(raw_ticker)
        if broker_fetcher is not None:
            broker_summaries[norm] = broker_fetcher(norm)
        elif idx_client is not None:
            broker_summaries[norm] = fetch_eod_broker_flow(norm, idx_client)
        else:
            broker_summaries[norm] = BrokerFlowSummary(ticker=norm)

    dist_flags = {
        ticker: (summary.verdict == "DISTRIBUTION")
        for ticker, summary in broker_summaries.items()
    }
    net_buy_map = {
        ticker: summary.net_buy_value for ticker, summary in broker_summaries.items()
    }

    screen_out = run_stage1_screener(
        universe_ohlcv=universe_ohlcv,
        board_snapshot=board_snapshot,
        db_path=db_path,
        max_candidates=max_watchlist,
        as_of_date=dt.date(),
        broker_distribution_flags=dist_flags,
        broker_net_buy=net_buy_map,
        spread_pct_map=spread_pct_map,
        log_vetoes=not dry_run,
    )

    scan_date = dt.strftime("%Y-%m-%d")
    items = [
        WatchlistItem(
            ticker=c.ticker,
            scan_date=scan_date,
            stage1_score=c.stage1_score,
            eod_close=c.technicals.close,
            eod_resistance_20d=c.technicals.resistance_20d,
            eod_support_20d=c.technicals.support_20d,
            suggested_entry=c.technicals.suggested_entry,
            suggested_tp1=c.technicals.suggested_tp1,
            suggested_sl=c.technicals.suggested_sl,
            rr_ratio=c.technicals.rr_ratio,
            broker_flow_verdict=broker_summaries[c.ticker].verdict,
            eod_broker_net_buy=c.eod_broker_net_buy,
        )
        for c in screen_out.candidates
    ]

    watchlist = WatchlistSnapshot(
        generated_at_wib=dt.isoformat(),
        scan_date=scan_date,
        items=items,
    )
    if not dry_run:
        save_watchlist(db_path, watchlist)

    return EodScanResult(
        skipped=False,
        watchlist=watchlist,
        vetoed_count=screen_out.vetoed_count,
        total_evaluated=screen_out.total_evaluated,
    )
