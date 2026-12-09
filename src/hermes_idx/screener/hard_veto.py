"""Deterministic Hard Veto rules (Python Stage 1) and shadow_veto_log persistence."""

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from hermes_idx.db.database import db_session
from hermes_idx.market.gatekeeper import GatekeeperVerdict


class HardVetoInput(BaseModel):
    """Input payload evaluated by deterministic Stage 1 Hard Veto rules."""

    ticker: str
    avg_value_idr_20d: float
    gatekeeper: GatekeeperVerdict
    rr_ratio: float
    ara_arb_flag: str | None = None
    spread_pct: float | None = None
    eod_broker_distribution: bool = False


class HardVetoResult(BaseModel):
    """Outcome of deterministic Hard Veto evaluation."""

    passed: bool
    reasons: list[str] = Field(default_factory=list)


def evaluate_hard_veto(
    data: HardVetoInput,
    min_liquidity_idr: float = 10_000_000_000.0,
    min_rr: float = 1.5,
    max_spread_pct: float = 2.0,
) -> HardVetoResult:
    """Apply immutable CORE_RULES Hard Veto checks deterministically (zero LLM tokens)."""
    reasons: list[str] = []

    if data.avg_value_idr_20d < min_liquidity_idr:
        reasons.append("LOW_LIQUIDITY")

    if not data.gatekeeper.allowed:
        for reason in data.gatekeeper.blocked_reasons:
            if reason not in reasons:
                reasons.append(reason)
        if not data.gatekeeper.blocked_reasons:
            reasons.append("GATEKEEPER_BLOCKED")

    if data.rr_ratio < min_rr:
        reasons.append("RR_BELOW_1_5")

    if data.ara_arb_flag:
        reasons.append(data.ara_arb_flag)

    if data.spread_pct is not None and data.spread_pct > max_spread_pct:
        reasons.append("ABNORMAL_SPREAD")

    if data.eod_broker_distribution:
        reasons.append("EOD_BROKER_DISTRIBUTION")

    return HardVetoResult(passed=len(reasons) == 0, reasons=reasons)


def log_shadow_veto(
    db_path: Path,
    ticker: str,
    scan_date: str,
    veto_layer: Literal["HARD_PY", "SOFT_LLM"],
    veto_reason: str,
    price_at_veto: float,
    virtual_tp: float | None,
    virtual_sl: float | None,
    feature_snapshot: dict[str, Any],
) -> None:
    """Persist a rejected candidate into shadow_veto_log (deduped per day & layer)."""
    with db_session(db_path) as conn:
        exists = conn.execute(
            """
            SELECT 1 FROM shadow_veto_log
            WHERE ticker = ? AND scan_date = ? AND veto_layer = ?
            LIMIT 1
            """,
            (ticker, scan_date, veto_layer),
        ).fetchone()
        if exists is not None:
            return
        conn.execute(
            """
            INSERT INTO shadow_veto_log (
                ticker, scan_date, veto_layer, veto_reason,
                price_at_veto, virtual_tp, virtual_sl, feature_snapshot_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticker,
                scan_date,
                veto_layer,
                veto_reason,
                price_at_veto,
                virtual_tp,
                virtual_sl,
                json.dumps(feature_snapshot),
            ),
        )
