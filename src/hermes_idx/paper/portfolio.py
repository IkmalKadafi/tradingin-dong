"""Realistic BEI Paper Trading Engine: position sizing, friction, ledger, and Triple-Barrier."""

import json
import math
from datetime import date, datetime
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from hermes_idx.config import AppConfig
from hermes_idx.db.database import db_session, get_circuit_breaker_status
from hermes_idx.market.gatekeeper import normalize_ticker
from hermes_idx.reasoning.confluence import SignalDecision
from hermes_idx.screener.technicals import is_near_ara_or_arb

SHARES_PER_LOT = 100
WIB = ZoneInfo("Asia/Jakarta")


class PositionSizeResult(BaseModel):
    """Virtual BEI lot sizing output respecting max risk per trade and cash limits."""

    lots: int
    shares: int
    effective_entry_price: float
    notional_idr: float
    risk_idr: float
    reason: str | None = None


class TradePnlResult(BaseModel):
    """Net P&L breakdown after BEI buy/sell fees and slippage."""

    effective_entry_price: float
    effective_exit_price: float
    total_buy_outflow_idr: float
    net_sell_inflow_idr: float
    total_fees_idr: float
    net_pnl_idr: float
    net_pnl_pct: float


class DailyBar(BaseModel):
    """OHLC bar with prior close used for Triple-Barrier and ARA/ARB lock checks."""

    date: str
    open: float
    high: float
    low: float
    close: float
    prev_close: float


class PortfolioSnapshot(BaseModel):
    """Current virtual portfolio state aggregated from signals_ledger."""

    initial_capital_idr: float
    realized_pnl_idr: float
    equity_idr: float
    peak_equity_idr: float
    allocated_cash_idr: float
    available_cash_idr: float
    current_drawdown_pct: float
    max_drawdown_pct: float
    open_positions_count: int
    open_tickers: list[str] = Field(default_factory=list)
    closed_positions_count: int
    win_count: int
    loss_count: int
    win_rate_pct: float
    consecutive_sl: int


class OpenPositionResult(BaseModel):
    """Result of attempting to open a virtual paper trading position."""

    opened: bool
    signal_id: int | None = None
    ticker: str
    virtual_lots: int = 0
    effective_entry_price: float = 0.0
    notional_idr: float = 0.0
    risk_idr: float = 0.0
    reason: str | None = None


class ClosedPositionResult(BaseModel):
    """Result of closing a virtual position via Triple-Barrier evaluation."""

    signal_id: int
    ticker: str
    triple_barrier_label: Literal["TP1_HIT", "SL_HIT", "TIME_EXPIRED"]
    entry_price: float
    exit_price: float
    virtual_lots: int
    net_pnl_idr: float
    net_pnl_pct: float
    holding_days: int
    closed_date: str


def _safe_json_dict(raw: str | None) -> dict[str, object]:
    """Parse JSON text into a dict safely, returning empty dict on failure."""
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _is_real_number(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def calculate_position_size(
    equity_idr: float,
    entry_price: float,
    sl_price: float,
    max_risk_per_trade_pct: float = 1.5,
    buy_fee_pct: float = 0.15,
    sell_fee_pct: float = 0.25,
    slippage_pct: float = 0.20,
    available_cash_idr: float | None = None,
    max_allocation_pct: float = 25.0,
) -> PositionSizeResult:
    """Compute virtual BEI lot count (1 lot = 100 shares) bounded by risk and cash."""
    if equity_idr <= 0 or entry_price <= 0 or sl_price <= 0 or sl_price >= entry_price:
        return PositionSizeResult(
            lots=0,
            shares=0,
            effective_entry_price=0.0,
            notional_idr=0.0,
            risk_idr=0.0,
            reason="INVALID_PRICE_OR_EQUITY",
        )

    eff_entry = entry_price * (1.0 + slippage_pct / 100.0)
    eff_sl = sl_price * (1.0 - slippage_pct / 100.0)
    buy_cost_per_share = eff_entry * (1.0 + buy_fee_pct / 100.0)
    sl_net_per_share = eff_sl * (1.0 - sell_fee_pct / 100.0)
    risk_per_share = max(buy_cost_per_share - sl_net_per_share, 1e-6)

    risk_budget = equity_idr * (max_risk_per_trade_pct / 100.0)
    lots_by_risk = math.floor(risk_budget / (risk_per_share * SHARES_PER_LOT))

    avail = available_cash_idr if available_cash_idr is not None else equity_idr
    cash_limit = min(avail, equity_idr * (max_allocation_pct / 100.0))
    lots_by_cash = math.floor(
        max(0.0, cash_limit) / (buy_cost_per_share * SHARES_PER_LOT)
    )

    lots = max(0, min(lots_by_risk, lots_by_cash))
    shares = lots * SHARES_PER_LOT
    notional_idr = round(buy_cost_per_share * shares, 2)
    risk_idr = round(risk_per_share * shares, 2)
    reason = None if lots > 0 else "INSUFFICIENT_RISK_BUDGET_OR_CASH"

    return PositionSizeResult(
        lots=lots,
        shares=shares,
        effective_entry_price=round(eff_entry, 4),
        notional_idr=notional_idr,
        risk_idr=risk_idr,
        reason=reason,
    )


def calculate_net_pnl(
    entry_price: float,
    exit_price: float,
    lots: int,
    buy_fee_pct: float = 0.15,
    sell_fee_pct: float = 0.25,
    slippage_pct: float = 0.20,
) -> TradePnlResult:
    """Calculate realized IDR and percentage P&L net of BEI fees and slippage."""
    shares = lots * SHARES_PER_LOT
    eff_entry = entry_price * (1.0 + slippage_pct / 100.0)
    eff_exit = exit_price * (1.0 - slippage_pct / 100.0)

    gross_buy = eff_entry * shares
    buy_fee = gross_buy * (buy_fee_pct / 100.0)
    total_buy_outflow = gross_buy + buy_fee

    gross_sell = eff_exit * shares
    sell_fee = gross_sell * (sell_fee_pct / 100.0)
    net_sell_inflow = gross_sell - sell_fee

    total_fees = buy_fee + sell_fee
    net_pnl_idr = net_sell_inflow - total_buy_outflow
    net_pnl_pct = (
        (net_pnl_idr / total_buy_outflow * 100.0) if total_buy_outflow > 0 else 0.0
    )

    return TradePnlResult(
        effective_entry_price=round(eff_entry, 4),
        effective_exit_price=round(eff_exit, 4),
        total_buy_outflow_idr=round(total_buy_outflow, 2),
        net_sell_inflow_idr=round(net_sell_inflow, 2),
        total_fees_idr=round(total_fees, 2),
        net_pnl_idr=round(net_pnl_idr, 2),
        net_pnl_pct=round(net_pnl_pct, 4),
    )


def compute_portfolio_snapshot(
    db_path: Path,
    app_config: AppConfig,
) -> PortfolioSnapshot:
    """Aggregate realized P&L, equity curve, drawdown, and open slots from SQLite."""
    with db_session(db_path) as conn:
        rows = conn.execute("SELECT * FROM signals_ledger ORDER BY id ASC").fetchall()

    initial_capital = float(app_config.virtual_capital_idr)
    equity = initial_capital
    peak = initial_capital
    realized_pnl = 0.0
    max_dd = 0.0
    allocated_cash = 0.0
    open_tickers: list[str] = []
    closed_count = 0
    win_count = 0
    loss_count = 0
    consecutive_sl = 0

    for row in rows:
        status = str(row["status"])
        entry_price = float(row["entry_price"])
        lots = int(row["virtual_lots"])
        buy_outflow = (
            entry_price
            * (1.0 + app_config.slippage_pct / 100.0)
            * (1.0 + app_config.buy_fee_pct / 100.0)
            * lots
            * SHARES_PER_LOT
        )

        if status == "CLOSED":
            closed_count += 1
            snap = _safe_json_dict(row["feature_snapshot_json"])
            raw_pnl_idr = snap.get("net_pnl_idr")
            pnl_pct = (
                float(row["net_pnl_pct"]) if row["net_pnl_pct"] is not None else 0.0
            )
            if _is_real_number(raw_pnl_idr):
                pnl_idr = float(raw_pnl_idr)  # type: ignore[arg-type]
            else:
                pnl_idr = buy_outflow * (pnl_pct / 100.0)

            realized_pnl += pnl_idr
            equity += pnl_idr
            peak = max(peak, equity)
            dd = ((peak - equity) / peak * 100.0) if peak > 0 else 0.0
            max_dd = max(max_dd, dd)

            if pnl_pct > 0:
                win_count += 1
            else:
                loss_count += 1

            if row["triple_barrier_label"] == "SL_HIT":
                consecutive_sl += 1
            else:
                consecutive_sl = 0
        elif status == "OPEN":
            open_tickers.append(str(row["ticker"]))
            allocated_cash += buy_outflow

    current_dd = ((peak - equity) / peak * 100.0) if peak > 0 else 0.0
    available_cash = max(0.0, equity - allocated_cash)
    win_rate = (win_count / closed_count * 100.0) if closed_count > 0 else 0.0

    return PortfolioSnapshot(
        initial_capital_idr=round(initial_capital, 2),
        realized_pnl_idr=round(realized_pnl, 2),
        equity_idr=round(equity, 2),
        peak_equity_idr=round(peak, 2),
        allocated_cash_idr=round(allocated_cash, 2),
        available_cash_idr=round(available_cash, 2),
        current_drawdown_pct=round(current_dd, 4),
        max_drawdown_pct=round(max_dd, 4),
        open_positions_count=len(open_tickers),
        open_tickers=open_tickers,
        closed_positions_count=closed_count,
        win_count=win_count,
        loss_count=loss_count,
        win_rate_pct=round(win_rate, 2),
        consecutive_sl=consecutive_sl,
    )


def open_paper_position(
    db_path: Path,
    decision: SignalDecision,
    app_config: AppConfig,
    scan_phase: str,
    ihsg_regime: str,
    ihsg_sentiment_score: float | None = None,
    signal_date: str | None = None,
    feature_snapshot: dict[str, object] | None = None,
    ml_win_prob: float | None = None,
    ara_arb_flag: str | None = None,
    input_payload: dict[str, object] | None = None,
) -> OpenPositionResult:
    """Open a virtual position in signals_ledger + training_dataset if all guards pass."""
    norm_ticker = normalize_ticker(decision.ticker)

    if decision.action != "BUY":
        return OpenPositionResult(
            opened=False, ticker=norm_ticker, reason="NOT_BUY_SIGNAL"
        )

    if get_circuit_breaker_status(db_path) != "ACTIVE":
        return OpenPositionResult(
            opened=False, ticker=norm_ticker, reason="CIRCUIT_BREAKER_HALT"
        )

    if ara_arb_flag in {"ARA_LOCKED", "ARB_LOCKED"}:
        return OpenPositionResult(
            opened=False, ticker=norm_ticker, reason="ARA_ARB_LOCKED"
        )

    snapshot = compute_portfolio_snapshot(db_path, app_config)
    if snapshot.open_positions_count >= app_config.max_open_positions:
        return OpenPositionResult(
            opened=False, ticker=norm_ticker, reason="MAX_OPEN_POSITIONS_REACHED"
        )

    if norm_ticker in snapshot.open_tickers:
        return OpenPositionResult(
            opened=False, ticker=norm_ticker, reason="ALREADY_OPEN_TICKER"
        )

    sizing = calculate_position_size(
        equity_idr=snapshot.equity_idr,
        entry_price=float(decision.entry_price),
        sl_price=float(decision.sl),
        max_risk_per_trade_pct=app_config.max_risk_per_trade_pct,
        buy_fee_pct=app_config.buy_fee_pct,
        sell_fee_pct=app_config.sell_fee_pct,
        slippage_pct=app_config.slippage_pct,
        available_cash_idr=snapshot.available_cash_idr,
        max_allocation_pct=100.0 / max(1, app_config.max_open_positions),
    )
    if sizing.lots <= 0:
        return OpenPositionResult(
            opened=False,
            ticker=norm_ticker,
            reason=sizing.reason or "ZERO_LOTS_CALCULATED",
        )

    now_dt = datetime.now(WIB)
    sig_date = signal_date or now_dt.strftime("%Y-%m-%d")

    equity_score = (
        decision.analysis.equity.equity_score if decision.analysis else None
    )
    quant_score = decision.analysis.quant.quant_score if decision.analysis else None
    macro_bias = decision.analysis.macro.macro_bias if decision.analysis else None

    merged_snapshot: dict[str, object] = dict(feature_snapshot or {})
    merged_snapshot.update(
        {
            "effective_entry_price": sizing.effective_entry_price,
            "notional_idr": sizing.notional_idr,
            "risk_idr": sizing.risk_idr,
            "rr_ratio": decision.rr_ratio,
        }
    )

    llm_output_json = (
        decision.analysis.model_dump_json()
        if decision.analysis is not None
        else json.dumps({"summary_id": decision.summary_id})
    )
    input_json_str = json.dumps(input_payload or merged_snapshot)
    snapshot_json_str = json.dumps(merged_snapshot)

    with db_session(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO signals_ledger (
                ticker, scan_phase, signal_date, playbook_version_id, model_version,
                regime_ihsg, ihsg_sentiment_score, equity_score, quant_score,
                macro_bias, soft_risk_veto, ml_win_prob, entry_price, tp1, sl,
                virtual_lots, status, triple_barrier_label, net_pnl_pct,
                feature_snapshot_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', NULL, NULL, ?)
            """,
            (
                norm_ticker,
                scan_phase,
                sig_date,
                decision.playbook_version_id,
                decision.model_version,
                ihsg_regime,
                ihsg_sentiment_score,
                equity_score,
                quant_score,
                macro_bias,
                decision.soft_risk_veto,
                ml_win_prob,
                float(decision.entry_price),
                float(decision.tp1),
                float(decision.sl),
                sizing.lots,
                snapshot_json_str,
            ),
        )
        assert cursor.lastrowid is not None
        signal_id = int(cursor.lastrowid)

        conn.execute(
            """
            INSERT INTO training_dataset (
                signal_id, playbook_version_id, model_version, input_json,
                llm_output_json, actual_outcome, is_curated_for_ft, created_at
            )
            VALUES (?, ?, ?, ?, ?, NULL, 0, ?)
            """,
            (
                signal_id,
                decision.playbook_version_id,
                decision.model_version,
                input_json_str,
                llm_output_json,
                now_dt.isoformat(),
            ),
        )

    return OpenPositionResult(
        opened=True,
        signal_id=signal_id,
        ticker=norm_ticker,
        virtual_lots=sizing.lots,
        effective_entry_price=sizing.effective_entry_price,
        notional_idr=sizing.notional_idr,
        risk_idr=sizing.risk_idr,
    )


def _evaluate_bar_against_barrier(
    tp: float,
    sl: float,
    holding_days: int,
    bar: DailyBar,
    max_holding_days: int,
    lock_flag: str | None,
) -> tuple[Literal["TP1_HIT", "SL_HIT", "TIME_EXPIRED"] | None, float | None, bool]:
    """Evaluate a daily bar conservatively (SL before TP1), deferring exit on ARB lock."""
    if bar.open <= sl or bar.low <= sl:
        if lock_flag == "ARB_LOCKED":
            return None, None, True
        return "SL_HIT", min(bar.open, sl), False

    if bar.open >= tp or bar.high >= tp:
        return "TP1_HIT", max(bar.open, tp), False

    if holding_days >= max_holding_days:
        if lock_flag == "ARB_LOCKED":
            return None, None, True
        return "TIME_EXPIRED", bar.close, False

    return None, None, False


def evaluate_open_positions(
    db_path: Path,
    daily_bars: dict[str, DailyBar],
    app_config: AppConfig,
    max_holding_days: int = 10,
) -> list[ClosedPositionResult]:
    """Close OPEN signals hitting TP1, SL, or max holding horizon and record net P&L."""
    from hermes_idx.learning.episodic_rag import (
        build_post_mortem_summary,
        record_trade_post_mortem_on_conn,
    )

    normalized_bars = {normalize_ticker(k): v for k, v in daily_bars.items()}
    closed_results: list[ClosedPositionResult] = []

    with db_session(db_path) as conn:
        open_rows = conn.execute(
            "SELECT * FROM signals_ledger WHERE status = 'OPEN' ORDER BY id ASC"
        ).fetchall()

        for row in open_rows:
            ticker = normalize_ticker(str(row["ticker"]))
            bar = normalized_bars.get(ticker)
            if bar is None:
                continue

            _, lock_flag = is_near_ara_or_arb(
                prev_close=bar.prev_close,
                close=bar.close,
                high=bar.high,
                low=bar.low,
            )
            open_dt = date.fromisoformat(str(row["signal_date"])[:10])
            bar_dt = date.fromisoformat(bar.date[:10])
            if bar_dt <= open_dt:
                continue
            holding_days = (bar_dt - open_dt).days

            label, raw_exit, arb_deferred = _evaluate_bar_against_barrier(
                tp=float(row["tp1"]),
                sl=float(row["sl"]),
                holding_days=holding_days,
                bar=bar,
                max_holding_days=max_holding_days,
                lock_flag=lock_flag,
            )

            snap = _safe_json_dict(row["feature_snapshot_json"])
            if arb_deferred:
                snap["arb_exit_deferred_date"] = bar.date
                conn.execute(
                    "UPDATE signals_ledger SET feature_snapshot_json = ? WHERE id = ?",
                    (json.dumps(snap), int(row["id"])),
                )
                continue

            if label is None or raw_exit is None:
                continue

            entry_price = float(row["entry_price"])
            lots = int(row["virtual_lots"])
            pnl = calculate_net_pnl(
                entry_price=entry_price,
                exit_price=raw_exit,
                lots=lots,
                buy_fee_pct=app_config.buy_fee_pct,
                sell_fee_pct=app_config.sell_fee_pct,
                slippage_pct=app_config.slippage_pct,
            )
            snap.update(
                {
                    "exit_price": raw_exit,
                    "effective_exit_price": pnl.effective_exit_price,
                    "total_fees_idr": pnl.total_fees_idr,
                    "net_pnl_idr": pnl.net_pnl_idr,
                    "net_pnl_pct": pnl.net_pnl_pct,
                    "closed_date": bar.date,
                    "holding_days": holding_days,
                }
            )
            signal_id = int(row["id"])
            conn.execute(
                """
                UPDATE signals_ledger
                SET status = 'CLOSED',
                    triple_barrier_label = ?,
                    net_pnl_pct = ?,
                    feature_snapshot_json = ?
                WHERE id = ?
                """,
                (label, round(pnl.net_pnl_pct, 4), json.dumps(snap), signal_id),
            )
            conn.execute(
                "UPDATE training_dataset SET actual_outcome = ? WHERE signal_id = ?",
                (label, signal_id),
            )

            sector = str(snap.get("sector") or "IDX_GENERAL")
            raw_tags = [
                str(snap.get(k) or "").strip()
                for k in (
                    "candle_pattern",
                    "broker_flow_verdict",
                    "scan_phase",
                    "macro_bias",
                )
            ]
            pattern_tags = " ".join(t for t in raw_tags if t)
            regime_str = str(row["regime_ihsg"])
            pm_summary = build_post_mortem_summary(
                ticker=ticker,
                regime_ihsg=regime_str,
                outcome_label=label,
                entry_price=entry_price,
                exit_price=raw_exit,
                net_pnl_pct=pnl.net_pnl_pct,
                holding_days=holding_days,
                pattern_tags=pattern_tags,
                playbook_version_id=str(row["playbook_version_id"]),
                soft_risk_veto=str(row["soft_risk_veto"] or "N/A"),
            )
            record_trade_post_mortem_on_conn(
                conn,
                episode_id=f"signal_{signal_id}",
                ticker=ticker,
                sector=sector,
                regime_ihsg=regime_str,
                pattern_tags=pattern_tags,
                outcome_label=label,
                post_mortem_summary=pm_summary,
            )

            closed_results.append(
                ClosedPositionResult(
                    signal_id=signal_id,
                    ticker=ticker,
                    triple_barrier_label=label,
                    entry_price=entry_price,
                    exit_price=raw_exit,
                    virtual_lots=lots,
                    net_pnl_idr=pnl.net_pnl_idr,
                    net_pnl_pct=pnl.net_pnl_pct,
                    holding_days=holding_days,
                    closed_date=bar.date,
                )
            )

    return closed_results


def evaluate_shadow_vetoes(
    db_path: Path,
    daily_bars: dict[str, DailyBar],
    max_holding_days: int = 10,
) -> int:
    """Apply identical Triple-Barrier labeling to unlabeled shadow_veto_log rows."""
    normalized_bars = {normalize_ticker(k): v for k, v in daily_bars.items()}
    updated = 0

    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM shadow_veto_log
            WHERE triple_barrier_label IS NULL
              AND virtual_tp IS NOT NULL
              AND virtual_sl IS NOT NULL
            ORDER BY id ASC
            """
        ).fetchall()

        for row in rows:
            ticker = normalize_ticker(str(row["ticker"]))
            bar = normalized_bars.get(ticker)
            if bar is None:
                continue

            _, lock_flag = is_near_ara_or_arb(
                prev_close=bar.prev_close,
                close=bar.close,
                high=bar.high,
                low=bar.low,
            )
            scan_dt = date.fromisoformat(str(row["scan_date"])[:10])
            bar_dt = date.fromisoformat(bar.date[:10])
            if bar_dt <= scan_dt:
                continue
            holding_days = (bar_dt - scan_dt).days

            label, _raw_exit, _deferred = _evaluate_bar_against_barrier(
                tp=float(row["virtual_tp"]),
                sl=float(row["virtual_sl"]),
                holding_days=holding_days,
                bar=bar,
                max_holding_days=max_holding_days,
                lock_flag=lock_flag,
            )
            if label is None:
                continue

            conn.execute(
                "UPDATE shadow_veto_log SET triple_barrier_label = ? WHERE id = ?",
                (label, int(row["id"])),
            )
            updated += 1

    return updated
