"""Daily post-EOD paper trading Triple-Barrier evaluator & Circuit Breaker runner."""

import html
import logging
import sqlite3
import tempfile
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf
from pydantic import BaseModel, Field

from hermes_idx.clients.idx_edge import IdxEdgeClient
from hermes_idx.config import AppConfig
from hermes_idx.db.database import db_session
from hermes_idx.market.gatekeeper import normalize_ticker
from hermes_idx.market.holidays import is_idx_trading_day
from hermes_idx.paper.circuit_breaker import (
    CircuitBreakerResult,
    evaluate_circuit_breaker,
    format_circuit_breaker_alert,
)
from hermes_idx.paper.portfolio import (
    ClosedPositionResult,
    DailyBar,
    evaluate_open_positions,
    evaluate_shadow_vetoes,
)
from hermes_idx.pipelines.eod_scan import fetch_history_ohlcv

WIB = ZoneInfo("Asia/Jakarta")
logger = logging.getLogger(__name__)


class DailyPaperUpdateResult(BaseModel):
    """Structured outcome of a daily paper trading mark-to-market run."""

    skipped: bool = False
    skip_reason: str | None = None
    tickers_checked: list[str] = Field(default_factory=list)
    closed_positions: list[ClosedPositionResult] = Field(default_factory=list)
    shadow_vetoes_labeled: int = 0
    circuit_breaker: CircuitBreakerResult | None = None
    dry_run: bool = False
    summary_html: str = ""
    alert_html: str | None = None


def _collect_pending_tickers(db_path: Path) -> list[str]:
    tickers: set[str] = set()
    with db_session(db_path) as conn:
        open_rows = conn.execute(
            "SELECT DISTINCT ticker FROM signals_ledger WHERE status = 'OPEN'"
        ).fetchall()
        veto_rows = conn.execute(
            """
            SELECT DISTINCT ticker FROM shadow_veto_log
            WHERE triple_barrier_label IS NULL
              AND virtual_tp IS NOT NULL
              AND virtual_sl IS NOT NULL
            """
        ).fetchall()

    for row in (*open_rows, *veto_rows):
        norm = normalize_ticker(str(row["ticker"]))
        if norm:
            tickers.add(norm)
    return sorted(tickers)


def fetch_latest_daily_bars(
    tickers: Sequence[str],
    idx_client: IdxEdgeClient | None = None,
) -> dict[str, DailyBar]:
    """Fetch the latest completed OHLC bar and prior close for each ticker."""
    bars: dict[str, DailyBar] = {}
    required = ["Open", "High", "Low", "Close"]

    for raw in tickers:
        norm = normalize_ticker(raw)
        df: pd.DataFrame | None = None
        if idx_client is not None:
            df = fetch_history_ohlcv(norm, idx_client)

        if df is None or len(df.dropna(subset=required)) < 2:
            try:
                df_yf = yf.Ticker(f"{norm}.JK").history(period="1mo", interval="1d")
                if not df_yf.empty:
                    df = df_yf
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                logger.warning("Failed to fetch daily bar for %s: %s", norm, exc)
                df = None

        if df is None:
            continue

        clean = df[required].dropna()
        if len(clean) < 2:
            continue

        prev_row = clean.iloc[-2]
        last_row = clean.iloc[-1]
        raw_idx = clean.index[-1]
        bar_date = (
            raw_idx.strftime("%Y-%m-%d")
            if hasattr(raw_idx, "strftime")
            else str(raw_idx)[:10]
        )

        bars[norm] = DailyBar(
            date=bar_date,
            open=float(last_row["Open"]),
            high=float(last_row["High"]),
            low=float(last_row["Low"]),
            close=float(last_row["Close"]),
            prev_close=float(prev_row["Close"]),
        )

    return bars


def format_paper_update_summary(
    closed_positions: Sequence[ClosedPositionResult],
    shadow_vetoes_labeled: int,
    cb: CircuitBreakerResult,
    as_of_wib: str,
) -> str:
    """Format closed paper positions, shadow veto labels, and equity status in HTML."""
    esc = html.escape
    lines = [
        "📒 <b>UPDATE PAPER TRADING HARIAN</b>",
        f"🕒 {esc(as_of_wib)}",
        "",
    ]

    if closed_positions:
        lines.append(f"• <b>Posisi Ditutup ({len(closed_positions)}):</b>")
        for pos in closed_positions:
            lines.append(
                f"  - <b>{esc(pos.ticker)}.JK</b> [<code>{esc(pos.triple_barrier_label)}</code>] "
                f"Rp {pos.entry_price:,.0f} → Rp {pos.exit_price:,.0f} | "
                f"<b>Rp {pos.net_pnl_idr:+,.0f}</b> ({pos.net_pnl_pct:+.2f}%)"
            )
    else:
        lines.append("• Tidak ada posisi OPEN yang menyentuh barrier hari ini.")

    lines.extend(
        [
            f"• <b>Shadow Veto Berlabel:</b> {shadow_vetoes_labeled}",
            f"• <b>Ekuitas Virtual:</b> Rp {cb.equity_idr:,.0f} (DD {cb.current_drawdown_pct:.2f}% | Consec SL {cb.consecutive_sl})",
            f"• <b>Circuit Breaker:</b> <b>{esc(cb.status)}</b>",
        ]
    )
    return "\n".join(lines)


def _clone_db_for_dry_run(src_db: Path, dst_db: Path) -> None:
    src_conn = sqlite3.connect(src_db)
    dst_conn = sqlite3.connect(dst_db)
    try:
        src_conn.execute("PRAGMA busy_timeout=5000;")
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()


def _evaluate_on_db(
    target_db: Path,
    daily_bars: dict[str, DailyBar],
    app_config: AppConfig,
    dt: datetime,
    max_holding_days: int,
) -> tuple[list[ClosedPositionResult], int, CircuitBreakerResult]:
    closed = evaluate_open_positions(
        target_db,
        daily_bars,
        app_config,
        max_holding_days=max_holding_days,
    )
    vetoes_labeled = evaluate_shadow_vetoes(
        target_db,
        daily_bars,
        max_holding_days=max_holding_days,
    )
    cb = evaluate_circuit_breaker(target_db, app_config, now_wib=dt)
    return closed, vetoes_labeled, cb


def run_daily_paper_update(
    db_path: Path,
    app_config: AppConfig,
    *,
    idx_client: IdxEdgeClient | None = None,
    bars_fetcher: Callable[[list[str]], dict[str, DailyBar]] | None = None,
    now_wib: datetime | None = None,
    max_holding_days: int = 10,
    force: bool = False,
    dry_run: bool = False,
) -> DailyPaperUpdateResult:
    """Evaluate open paper positions, unlabeled shadow vetoes, and Circuit Breaker."""
    dt = now_wib or datetime.now(WIB)
    if not force and not is_idx_trading_day(dt):
        return DailyPaperUpdateResult(
            skipped=True,
            skip_reason="NON_TRADING_DAY",
            dry_run=dry_run,
        )

    tickers = _collect_pending_tickers(db_path)
    daily_bars = (
        bars_fetcher(tickers)
        if bars_fetcher is not None
        else fetch_latest_daily_bars(tickers, idx_client=idx_client)
    ) if tickers else {}

    if dry_run:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "dry_run_paper.db"
            _clone_db_for_dry_run(db_path, tmp_db)
            closed, vetoes_labeled, cb = _evaluate_on_db(
                tmp_db, daily_bars, app_config, dt, max_holding_days
            )
    else:
        closed, vetoes_labeled, cb = _evaluate_on_db(
            db_path, daily_bars, app_config, dt, max_holding_days
        )

    as_of_wib = dt.strftime("%Y-%m-%d %H:%M WIB")
    summary_html = (
        format_paper_update_summary(closed, vetoes_labeled, cb, as_of_wib)
        if (closed or vetoes_labeled > 0)
        else ""
    )
    alert_html = format_circuit_breaker_alert(cb, as_of_wib) if cb.triggered_now else None

    return DailyPaperUpdateResult(
        skipped=False,
        tickers_checked=tickers,
        closed_positions=closed,
        shadow_vetoes_labeled=vetoes_labeled,
        circuit_breaker=cb,
        dry_run=dry_run,
        summary_html=summary_html,
        alert_html=alert_html,
    )
