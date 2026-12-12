"""Real execution reconciliation (/fill, /close) and /portfolio formatter (FR-08)."""

import math
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from hermes_idx.db.database import db_session
from hermes_idx.market.gatekeeper import normalize_ticker
from hermes_idx.paper.portfolio import PortfolioSnapshot

SHARES_PER_LOT = 100
WIB = ZoneInfo("Asia/Jakarta")


class RealExecutionRecord(BaseModel):
    """Recorded manual broker fill or close with slippage vs plan and realized P&L."""

    execution_id: int
    signal_id: int | None = None
    ticker: str
    action: Literal["BUY", "SELL"]
    fill_price: float
    lots: int
    broker_fee_pct: float
    planned_price: float | None = None
    slippage_vs_plan_pct: float | None = None
    gross_value_idr: float
    fee_idr: float
    net_cash_flow_idr: float
    realized_pnl_idr: float | None = None
    realized_pnl_pct: float | None = None
    remaining_lots: int = 0
    executed_at: str


class RealHolding(BaseModel):
    """Open real holding aggregated by average-cost method."""

    ticker: str
    open_lots: int
    avg_buy_price: float
    avg_cost_incl_fee: float
    invested_idr: float


class RealPortfolioSummary(BaseModel):
    """Summary of open real holdings, realized P&L, and execution slippage."""

    holdings: list[RealHolding] = Field(default_factory=list)
    total_invested_idr: float
    realized_pnl_idr: float
    total_buys: int
    total_sells: int
    avg_slippage_pct: float | None = None


def _validate_ticker(raw_ticker: str) -> str:
    norm = normalize_ticker(raw_ticker)
    if not norm or not norm.isalnum() or not (2 <= len(norm) <= 10):
        raise ValueError(f"Kode saham tidak valid: {raw_ticker!r}")
    return norm


def _find_latest_signal(
    conn: sqlite3.Connection,
    ticker: str,
) -> sqlite3.Row | None:
    return conn.execute(
        """
        SELECT * FROM signals_ledger
        WHERE ticker = ?
        ORDER BY CASE WHEN status = 'OPEN' THEN 0 ELSE 1 END, id DESC
        LIMIT 1
        """,
        (ticker,),
    ).fetchone()


def _replay_real_positions(
    conn: sqlite3.Connection,
) -> tuple[dict[str, dict[str, float]], float, int, int, list[float]]:
    rows = conn.execute(
        "SELECT * FROM real_executions_log ORDER BY id ASC"
    ).fetchall()
    positions: dict[str, dict[str, float]] = {}
    realized_pnl = 0.0
    total_buys = 0
    total_sells = 0
    slippages: list[float] = []

    for row in rows:
        ticker = normalize_ticker(str(row["ticker"]))
        action = str(row["action"])
        price = float(row["fill_price"])
        lots = int(row["lots"])
        fee_pct = float(row["broker_fee_pct"])
        shares = lots * SHARES_PER_LOT

        if row["slippage_vs_plan_pct"] is not None:
            slippages.append(float(row["slippage_vs_plan_pct"]))

        pos = positions.setdefault(
            ticker,
            {"lots": 0.0, "total_cost_incl_fee": 0.0, "total_gross_buy": 0.0},
        )
        if action == "BUY":
            total_buys += 1
            gross = price * shares
            cost = gross * (1.0 + fee_pct / 100.0)
            pos["lots"] += float(lots)
            pos["total_cost_incl_fee"] += cost
            pos["total_gross_buy"] += gross
        elif action == "SELL":
            total_sells += 1
            net_inflow = price * shares * (1.0 - fee_pct / 100.0)
            existing_lots = int(pos["lots"])
            if existing_lots > 0:
                avg_cost_per_lot = pos["total_cost_incl_fee"] / existing_lots
                avg_gross_per_lot = pos["total_gross_buy"] / existing_lots
                sold_lots = min(lots, existing_lots)
                cost_basis = avg_cost_per_lot * sold_lots
                realized_pnl += net_inflow - cost_basis
                pos["lots"] = float(existing_lots - sold_lots)
                pos["total_cost_incl_fee"] = max(
                    0.0, pos["total_cost_incl_fee"] - cost_basis
                )
                pos["total_gross_buy"] = max(
                    0.0, pos["total_gross_buy"] - avg_gross_per_lot * sold_lots
                )

    return positions, realized_pnl, total_buys, total_sells, slippages


def record_real_fill(
    db_path: Path,
    ticker: str,
    fill_price: float,
    lots: int,
    buy_fee_pct: float = 0.15,
    executed_at: datetime | None = None,
) -> RealExecutionRecord:
    """Record a manual broker BUY fill in real_executions_log."""
    norm = _validate_ticker(ticker)
    if not math.isfinite(fill_price) or fill_price <= 0:
        raise ValueError("Harga beli harus > 0.")
    if lots <= 0:
        raise ValueError("Jumlah lot harus > 0.")

    ts = (executed_at or datetime.now(WIB)).isoformat()
    gross = fill_price * lots * SHARES_PER_LOT
    fee = gross * (buy_fee_pct / 100.0)
    net_cash = -(gross + fee)

    with db_session(db_path) as conn:
        signal_row = _find_latest_signal(conn, norm)
        signal_id: int | None = None
        planned_price: float | None = None
        slippage: float | None = None
        if signal_row is not None:
            signal_id = int(signal_row["id"])
            planned_price = float(signal_row["entry_price"])
            if planned_price > 0:
                slippage = round(
                    (fill_price - planned_price) / planned_price * 100.0, 4
                )

        cursor = conn.execute(
            """
            INSERT INTO real_executions_log (
                signal_id, ticker, action, fill_price, lots,
                broker_fee_pct, slippage_vs_plan_pct, executed_at
            )
            VALUES (?, ?, 'BUY', ?, ?, ?, ?, ?)
            """,
            (signal_id, norm, float(fill_price), int(lots), buy_fee_pct, slippage, ts),
        )
        assert cursor.lastrowid is not None
        exec_id = int(cursor.lastrowid)
        positions, _rpnl, _buys, _sells, _slips = _replay_real_positions(conn)
        remaining_lots = int(positions.get(norm, {}).get("lots", 0))

    return RealExecutionRecord(
        execution_id=exec_id,
        signal_id=signal_id,
        ticker=norm,
        action="BUY",
        fill_price=float(fill_price),
        lots=int(lots),
        broker_fee_pct=buy_fee_pct,
        planned_price=planned_price,
        slippage_vs_plan_pct=slippage,
        gross_value_idr=round(gross, 2),
        fee_idr=round(fee, 2),
        net_cash_flow_idr=round(net_cash, 2),
        realized_pnl_idr=None,
        realized_pnl_pct=None,
        remaining_lots=remaining_lots,
        executed_at=ts,
    )


def record_real_close(
    db_path: Path,
    ticker: str,
    sell_price: float,
    lots: int,
    sell_fee_pct: float = 0.25,
    executed_at: datetime | None = None,
) -> RealExecutionRecord:
    """Record a manual broker SELL execution and calculate average-cost realized P&L."""
    norm = _validate_ticker(ticker)
    if not math.isfinite(sell_price) or sell_price <= 0:
        raise ValueError("Harga jual harus > 0.")
    if lots <= 0:
        raise ValueError("Jumlah lot harus > 0.")

    ts = (executed_at or datetime.now(WIB)).isoformat()

    with db_session(db_path) as conn:
        positions, _rpnl, _buys, _sells, _slips = _replay_real_positions(conn)
        pos = positions.get(norm, {})
        held_lots = int(pos.get("lots", 0))
        if held_lots < lots:
            raise ValueError(
                f"Posisi riil {norm} tidak cukup (dimiliki: {held_lots} lot, "
                f"diminta jual: {lots} lot)."
            )

        avg_cost_per_lot = float(pos["total_cost_incl_fee"]) / held_lots
        gross = sell_price * lots * SHARES_PER_LOT
        fee = gross * (sell_fee_pct / 100.0)
        net_inflow = gross - fee
        cost_basis = avg_cost_per_lot * lots
        realized_pnl_idr = round(net_inflow - cost_basis, 2)
        realized_pnl_pct = (
            round(realized_pnl_idr / cost_basis * 100.0, 4) if cost_basis > 0 else 0.0
        )

        signal_row = _find_latest_signal(conn, norm)
        signal_id: int | None = None
        planned_price: float | None = None
        slippage: float | None = None
        if signal_row is not None:
            signal_id = int(signal_row["id"])
            entry_ref = float(signal_row["entry_price"])
            planned_price = (
                float(signal_row["tp1"])
                if sell_price >= entry_ref
                else float(signal_row["sl"])
            )
            if planned_price > 0:
                slippage = round(
                    (planned_price - sell_price) / planned_price * 100.0, 4
                )

        cursor = conn.execute(
            """
            INSERT INTO real_executions_log (
                signal_id, ticker, action, fill_price, lots,
                broker_fee_pct, slippage_vs_plan_pct, executed_at
            )
            VALUES (?, ?, 'SELL', ?, ?, ?, ?, ?)
            """,
            (signal_id, norm, float(sell_price), int(lots), sell_fee_pct, slippage, ts),
        )
        assert cursor.lastrowid is not None
        exec_id = int(cursor.lastrowid)

    return RealExecutionRecord(
        execution_id=exec_id,
        signal_id=signal_id,
        ticker=norm,
        action="SELL",
        fill_price=float(sell_price),
        lots=int(lots),
        broker_fee_pct=sell_fee_pct,
        planned_price=planned_price,
        slippage_vs_plan_pct=slippage,
        gross_value_idr=round(gross, 2),
        fee_idr=round(fee, 2),
        net_cash_flow_idr=round(net_inflow, 2),
        realized_pnl_idr=realized_pnl_idr,
        realized_pnl_pct=realized_pnl_pct,
        remaining_lots=held_lots - lots,
        executed_at=ts,
    )


def get_real_portfolio_summary(db_path: Path) -> RealPortfolioSummary:
    """Return open real holdings, realized P&L, execution counts, and mean slippage."""
    with db_session(db_path) as conn:
        positions, realized_pnl, total_buys, total_sells, slippages = (
            _replay_real_positions(conn)
        )

    holdings: list[RealHolding] = []
    total_invested = 0.0
    for ticker in sorted(positions):
        pos = positions[ticker]
        lots = int(pos["lots"])
        if lots <= 0:
            continue
        shares = lots * SHARES_PER_LOT
        invested = float(pos["total_cost_incl_fee"])
        total_invested += invested
        holdings.append(
            RealHolding(
                ticker=ticker,
                open_lots=lots,
                avg_buy_price=round(float(pos["total_gross_buy"]) / shares, 2),
                avg_cost_incl_fee=round(invested / shares, 2),
                invested_idr=round(invested, 2),
            )
        )

    avg_slip = round(sum(slippages) / len(slippages), 2) if slippages else None
    return RealPortfolioSummary(
        holdings=holdings,
        total_invested_idr=round(total_invested, 2),
        realized_pnl_idr=round(realized_pnl, 2),
        total_buys=total_buys,
        total_sells=total_sells,
        avg_slippage_pct=avg_slip,
    )


def format_portfolio_message(
    paper: PortfolioSnapshot,
    real: RealPortfolioSummary,
    cb_status: str,
    max_open_positions: int = 5,
) -> str:
    """Format a concise combined virtual + real portfolio summary for Telegram."""
    open_list = ", ".join(paper.open_tickers) if paper.open_tickers else "-"
    lines = [
        "PORTOFOLIO HERMES-IDX",
        "",
        "1. Paper Trading (Virtual)",
        f"- Ekuitas: Rp {paper.equity_idr:,.0f} (Modal Rp {paper.initial_capital_idr:,.0f})",
        f"- Realized P&L: Rp {paper.realized_pnl_idr:+,.0f} | Drawdown: {paper.current_drawdown_pct:.2f}%",
        f"- Win Rate: {paper.win_rate_pct:.1f}% ({paper.win_count}W / {paper.loss_count}L)",
        f"- Posisi Terbuka ({paper.open_positions_count}/{max_open_positions}): {open_list}",
        f"- Circuit Breaker: {cb_status}",
        "",
        "2. Eksekusi Riil (/fill & /close)",
    ]

    if real.holdings:
        for h in real.holdings:
            lines.append(
                f"- {h.ticker}: {h.open_lots} lot @ Avg Rp {h.avg_buy_price:,.0f} "
                f"(Modal Rp {h.invested_idr:,.0f})"
            )
    else:
        lines.append("- Posisi Terbuka: -")

    lines.extend(
        [
            f"- Total Modal Terpasang: Rp {real.total_invested_idr:,.0f}",
            f"- Realized P&L Riil: Rp {real.realized_pnl_idr:+,.0f}",
            f"- Transaksi: {real.total_buys} Beli / {real.total_sells} Jual",
        ]
    )
    if real.avg_slippage_pct is not None:
        lines.append(f"- Rata-rata Slippage vs Plan: {real.avg_slippage_pct:+.2f}%")

    return "\n".join(lines)
