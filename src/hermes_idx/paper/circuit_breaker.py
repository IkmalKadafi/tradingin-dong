"""FR-08 Circuit Breaker Auto-Halt evaluator and Telegram alert formatter."""

import html
from datetime import datetime
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel

from hermes_idx.config import AppConfig
from hermes_idx.db.database import (
    CIRCUIT_BREAKER_KEY,
    db_session,
    get_state,
    set_state,
)
from hermes_idx.paper.portfolio import compute_portfolio_snapshot

CIRCUIT_BREAKER_REASON_KEY = "circuit_breaker_reason"
CIRCUIT_BREAKER_TRIGGERED_AT_KEY = "circuit_breaker_triggered_at"
WIB = ZoneInfo("Asia/Jakarta")


class CircuitBreakerResult(BaseModel):
    """Evaluation state of the FR-08 virtual Circuit Breaker."""

    status: Literal["ACTIVE", "HALTED"]
    triggered_now: bool
    reason: str | None = None
    current_drawdown_pct: float
    consecutive_sl: int
    equity_idr: float


def evaluate_circuit_breaker(
    db_path: Path,
    app_config: AppConfig,
    now_wib: datetime | None = None,
) -> CircuitBreakerResult:
    """Evaluate virtual drawdown and consecutive SL streak, halting on breach."""
    dt = now_wib or datetime.now(WIB)
    snapshot = compute_portfolio_snapshot(db_path, app_config)

    with db_session(db_path) as conn:
        prev_status = get_state(conn, CIRCUIT_BREAKER_KEY, default="ACTIVE") or "ACTIVE"
        prev_reason = get_state(conn, CIRCUIT_BREAKER_REASON_KEY, default=None)

        reasons: list[str] = []
        if snapshot.current_drawdown_pct >= app_config.circuit_breaker_max_dd_pct:
            reasons.append(
                f"Virtual drawdown {snapshot.current_drawdown_pct:.2f}% "
                f">= {app_config.circuit_breaker_max_dd_pct:.1f}%"
            )
        if snapshot.consecutive_sl >= app_config.circuit_breaker_consecutive_sl:
            reasons.append(
                f"{snapshot.consecutive_sl} consecutive Stop Loss "
                f">= {app_config.circuit_breaker_consecutive_sl}"
            )

        if reasons:
            combined_reason = "; ".join(reasons)
            set_state(conn, CIRCUIT_BREAKER_KEY, "HALTED", updated_at=dt.isoformat())
            set_state(
                conn,
                CIRCUIT_BREAKER_REASON_KEY,
                combined_reason,
                updated_at=dt.isoformat(),
            )
            if prev_status != "HALTED":
                set_state(
                    conn,
                    CIRCUIT_BREAKER_TRIGGERED_AT_KEY,
                    dt.isoformat(),
                    updated_at=dt.isoformat(),
                )
            return CircuitBreakerResult(
                status="HALTED",
                triggered_now=prev_status != "HALTED",
                reason=combined_reason,
                current_drawdown_pct=snapshot.current_drawdown_pct,
                consecutive_sl=snapshot.consecutive_sl,
                equity_idr=snapshot.equity_idr,
            )

        if prev_status == "HALTED":
            return CircuitBreakerResult(
                status="HALTED",
                triggered_now=False,
                reason=prev_reason or "Previously halted; manual reset required.",
                current_drawdown_pct=snapshot.current_drawdown_pct,
                consecutive_sl=snapshot.consecutive_sl,
                equity_idr=snapshot.equity_idr,
            )

        set_state(conn, CIRCUIT_BREAKER_KEY, "ACTIVE", updated_at=dt.isoformat())
        return CircuitBreakerResult(
            status="ACTIVE",
            triggered_now=False,
            reason=None,
            current_drawdown_pct=snapshot.current_drawdown_pct,
            consecutive_sl=snapshot.consecutive_sl,
            equity_idr=snapshot.equity_idr,
        )


def reset_circuit_breaker(db_path: Path) -> None:
    """Manually restore Circuit Breaker status to ACTIVE after evaluation."""
    now_iso = datetime.now(WIB).isoformat()
    with db_session(db_path) as conn:
        set_state(conn, CIRCUIT_BREAKER_KEY, "ACTIVE", updated_at=now_iso)
        set_state(conn, CIRCUIT_BREAKER_REASON_KEY, "", updated_at=now_iso)
        set_state(conn, CIRCUIT_BREAKER_TRIGGERED_AT_KEY, "", updated_at=now_iso)


def format_circuit_breaker_alert(
    result: CircuitBreakerResult,
    as_of_wib: str,
) -> str:
    """Format a Telegram HTML alert when Circuit Breaker triggers Auto-Halt."""
    esc = html.escape
    reason_text = result.reason or "Batas risiko tercapai."
    return "\n".join(
        [
            "🚨 <b>HERMES-IDX CIRCUIT BREAKER AUTO-HALT</b>",
            f"🕒 {esc(as_of_wib)}",
            "",
            f"• Status: <b>{esc(result.status)}</b>",
            f"• Pemicu: <code>{esc(reason_text)}</code>",
            f"• Ekuitas Virtual: <b>Rp {result.equity_idr:,.0f}</b>",
            f"• Drawdown Saat Ini: <b>{result.current_drawdown_pct:.2f}%</b>",
            f"• Stop Loss Beruntun: <b>{result.consecutive_sl}</b>",
            "",
            "⚠️ Sinyal <code>BUY</code> baru dijeda otomatis (mode observasi). Lakukan evaluasi strategi sebelum reset manual.",
        ]
    )
