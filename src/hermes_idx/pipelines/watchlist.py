"""SQLite persistence for EOD Watchlist handoff to Intraday Trigger pipeline."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from hermes_idx.clients.base import read_cache, write_cache
from hermes_idx.db.database import db_session

WATCHLIST_CACHE_KEY = "pipeline:eod_watchlist"


class WatchlistItem(BaseModel):
    """Single stock selected by EOD Deep Scan for next-day Intraday monitoring."""

    ticker: str
    scan_date: str
    stage1_score: float
    eod_close: float
    eod_resistance_20d: float
    eod_support_20d: float
    suggested_entry: int
    suggested_tp1: int
    suggested_sl: int
    rr_ratio: float
    broker_flow_verdict: Literal["ACCUMULATION", "NEUTRAL", "DISTRIBUTION"]
    eod_broker_net_buy: float | None = None


class WatchlistSnapshot(BaseModel):
    """Watchlist output produced by EOD Deep Scan and consumed by Intraday Trigger."""

    generated_at_wib: str
    scan_date: str
    items: list[WatchlistItem] = Field(default_factory=list)


def save_watchlist(
    db_path: Path,
    snapshot: WatchlistSnapshot,
    ttl_seconds: int = 259200,
) -> None:
    """Persist the latest EOD watchlist snapshot in SQLite data_cache."""
    with db_session(db_path) as conn:
        write_cache(
            conn,
            WATCHLIST_CACHE_KEY,
            "eod_deep_scan",
            snapshot.model_dump(mode="json"),
            ttl_seconds,
        )


def load_watchlist(db_path: Path) -> WatchlistSnapshot | None:
    """Load the unexpired EOD watchlist snapshot from SQLite data_cache."""
    with db_session(db_path) as conn:
        cached = read_cache(conn, WATCHLIST_CACHE_KEY)
    if not isinstance(cached, dict):
        return None
    return WatchlistSnapshot.model_validate(cached)
