"""FR-08 Confluence Engine, Soft-Veto Shadow Logging, and 24-Hour Anti-Spam Cooldown."""

from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from hermes_idx.db.database import (
    db_session,
    get_circuit_breaker_status,
    is_manual_paused,
)
from hermes_idx.learning.playbook_manager import (
    DEFAULT_PLAYBOOK_PATH,
    load_playbook_runtime_params,
)
from hermes_idx.market.gatekeeper import normalize_ticker
from hermes_idx.market.ihsg_regime import IhsgRegimeResult
from hermes_idx.reasoning.schemas import Stage2MultiLensOutput, Stage2Result
from hermes_idx.screener.hard_veto import log_shadow_veto
from hermes_idx.screener.stage1 import Stage1Candidate

WIB = ZoneInfo("Asia/Jakarta")


class SignalDecision(BaseModel):
    """Final BUY/WAIT decision emitted by the Confluence Engine."""

    ticker: str
    action: Literal["BUY", "WAIT"]
    entry_price: int
    tp1: int
    sl: int
    rr_ratio: float
    pillars_agreed: int
    pillar_names: list[str] = Field(default_factory=list)
    soft_risk_veto: str = "N/A"
    blocked_by_reason: str | None = None
    llm_offline: bool = False
    playbook_version_id: str
    model_version: str
    summary_id: str = ""
    analysis: Stage2MultiLensOutput | None = None


def is_in_cooldown(
    db_path: Path,
    ticker: str,
    now_wib: datetime | None = None,
    cooldown_hours: int = 24,
) -> bool:
    """Return True if ticker already received a BUY alert within cooldown_hours."""
    norm = normalize_ticker(ticker)
    dt = now_wib or datetime.now(WIB)
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT last_alert_ts FROM signal_cooldown WHERE ticker = ?",
            (norm,),
        ).fetchone()
    if row is None:
        return False
    last_ts = datetime.fromisoformat(str(row["last_alert_ts"]))
    if last_ts.tzinfo is None:
        last_ts = last_ts.replace(tzinfo=WIB)
    return (dt - last_ts) < timedelta(hours=cooldown_hours)


def record_signal_cooldown(
    db_path: Path,
    ticker: str,
    signal_type: str = "BUY",
    now_wib: datetime | None = None,
) -> None:
    """Upsert ticker cooldown timestamp into signal_cooldown."""
    norm = normalize_ticker(ticker)
    dt = now_wib or datetime.now(WIB)
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO signal_cooldown (ticker, last_alert_ts, last_signal_type)
            VALUES (?, ?, ?)
            ON CONFLICT(ticker) DO UPDATE SET
                last_alert_ts = excluded.last_alert_ts,
                last_signal_type = excluded.last_signal_type
            """,
            (norm, dt.isoformat(), signal_type),
        )


def _wait_decision(
    candidate: Stage1Candidate,
    stage2: Stage2Result,
    reason: str,
    pillars_agreed: int = 0,
    pillar_names: list[str] | None = None,
    soft_risk_veto: str = "N/A",
    llm_offline: bool = False,
    summary_id: str = "",
) -> SignalDecision:
    return SignalDecision(
        ticker=candidate.ticker,
        action="WAIT",
        entry_price=candidate.technicals.suggested_entry,
        tp1=candidate.technicals.suggested_tp1,
        sl=candidate.technicals.suggested_sl,
        rr_ratio=candidate.technicals.rr_ratio,
        pillars_agreed=pillars_agreed,
        pillar_names=pillar_names or [],
        soft_risk_veto=soft_risk_veto,
        blocked_by_reason=reason,
        llm_offline=llm_offline,
        playbook_version_id=stage2.playbook_version_id,
        model_version=stage2.model_version,
        summary_id=summary_id,
        analysis=stage2.analysis,
    )


def evaluate_confluence(
    candidate: Stage1Candidate,
    stage2: Stage2Result,
    ihsg_regime: IhsgRegimeResult,
    db_path: Path,
    now_wib: datetime | None = None,
    record_cooldown_on_buy: bool = True,
    playbook_path: Path = DEFAULT_PLAYBOOK_PATH,
    log_soft_veto: bool = True,
) -> SignalDecision:
    """Combine Stage 1, Stage 2 (4 lenses), regime, and safeguards into BUY or WAIT."""
    dt = now_wib or datetime.now(WIB)
    pb_params = load_playbook_runtime_params(playbook_path)

    if is_manual_paused(db_path):
        return _wait_decision(candidate, stage2, reason="MANUAL_PAUSED")

    if get_circuit_breaker_status(db_path) != "ACTIVE":
        return _wait_decision(candidate, stage2, reason="CIRCUIT_BREAKER_HALT")

    if is_in_cooldown(db_path, candidate.ticker, now_wib=dt):
        return _wait_decision(candidate, stage2, reason="COOLDOWN_24H")

    if stage2.llm_offline or stage2.analysis is None:
        return _wait_decision(
            candidate,
            stage2,
            reason="LLM_OFFLINE_WAIT",
            llm_offline=True,
            summary_id=stage2.offline_note or "[LLM_OFFLINE]",
        )

    analysis = stage2.analysis
    soft_veto = analysis.risk.soft_risk_veto

    if soft_veto == "REJECT":
        if log_soft_veto:
            log_shadow_veto(
                db_path=db_path,
                ticker=candidate.ticker,
                scan_date=dt.strftime("%Y-%m-%d"),
                veto_layer="SOFT_LLM",
                veto_reason="; ".join(analysis.risk.bear_case_reasons) or "SOFT_RISK_REJECT",
                price_at_veto=candidate.technicals.close,
                virtual_tp=float(candidate.technicals.suggested_tp1),
                virtual_sl=float(candidate.technicals.suggested_sl),
                feature_snapshot={
                    "stage1_score": candidate.stage1_score,
                    "equity_score": analysis.equity.equity_score,
                    "quant_score": analysis.quant.quant_score,
                    "regime_ihsg": ihsg_regime.regime,
                },
            )
        return _wait_decision(
            candidate,
            stage2,
            reason="SOFT_RISK_REJECT",
            soft_risk_veto=soft_veto,
            summary_id=analysis.plain_summary_id,
        )

    pillars: list[str] = []
    if (
        analysis.quant.quant_score >= pb_params.min_quant_score
        and candidate.technicals.rr_ratio >= pb_params.min_rr_ratio
    ):
        pillars.append("QUANT")
    if analysis.quant.broker_flow_verdict == "ACCUMULATION" or (
        candidate.eod_broker_net_buy is not None and candidate.eod_broker_net_buy > 0
    ):
        pillars.append("BROKER_FLOW_EOD")
    if (
        analysis.equity.equity_score >= pb_params.min_equity_score
        and analysis.equity.fundamental_bias != "BEARISH"
    ):
        pillars.append("EQUITY_SENTIMENT")

    agreed = len(pillars)

    if (
        ihsg_regime.regime == "BEARISH"
        and not pb_params.allow_bearish_entries
        and agreed < 3
    ):
        return _wait_decision(
            candidate,
            stage2,
            reason="BEARISH_REGIME_DEFENSIVE",
            pillars_agreed=agreed,
            pillar_names=pillars,
            soft_risk_veto=soft_veto,
            summary_id=analysis.plain_summary_id,
        )

    if agreed < 2:
        return _wait_decision(
            candidate,
            stage2,
            reason="INSUFFICIENT_CONFLUENCE",
            pillars_agreed=agreed,
            pillar_names=pillars,
            soft_risk_veto=soft_veto,
            summary_id=analysis.plain_summary_id,
        )

    if record_cooldown_on_buy:
        record_signal_cooldown(db_path, candidate.ticker, signal_type="BUY", now_wib=dt)

    return SignalDecision(
        ticker=candidate.ticker,
        action="BUY",
        entry_price=candidate.technicals.suggested_entry,
        tp1=candidate.technicals.suggested_tp1,
        sl=candidate.technicals.suggested_sl,
        rr_ratio=candidate.technicals.rr_ratio,
        pillars_agreed=agreed,
        pillar_names=pillars,
        soft_risk_veto=soft_veto,
        blocked_by_reason=None,
        llm_offline=False,
        playbook_version_id=stage2.playbook_version_id,
        model_version=stage2.model_version,
        summary_id=analysis.plain_summary_id,
        analysis=analysis,
    )
