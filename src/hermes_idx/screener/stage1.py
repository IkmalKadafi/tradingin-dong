"""Stage 1 Funnel: evaluates stock universe, applies Hard Veto, and keeps top 3-5."""

from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from pydantic import BaseModel

from hermes_idx.market.gatekeeper import (
    BoardSnapshot,
    GatekeeperVerdict,
    evaluate_gatekeeper,
    normalize_ticker,
)
from hermes_idx.screener.hard_veto import (
    HardVetoInput,
    evaluate_hard_veto,
    log_shadow_veto,
)
from hermes_idx.screener.technicals import TechnicalSnapshot, compute_technical_snapshot

WIB = ZoneInfo("Asia/Jakarta")


class Stage1Candidate(BaseModel):
    """Candidate passing all deterministic Stage 1 filters."""

    ticker: str
    technicals: TechnicalSnapshot
    gatekeeper: GatekeeperVerdict
    stage1_score: float
    eod_broker_net_buy: float | None = None


class Stage1ScreenOutput(BaseModel):
    """Summary output of Stage 1 quantitative screening."""

    candidates: list[Stage1Candidate]
    vetoed_count: int
    total_evaluated: int


def run_stage1_screener(
    universe_ohlcv: dict[str, pd.DataFrame],
    board_snapshot: BoardSnapshot,
    db_path: Path,
    max_candidates: int = 5,
    as_of_date: date | None = None,
    broker_distribution_flags: dict[str, bool] | None = None,
    broker_net_buy: dict[str, float] | None = None,
    spread_pct_map: dict[str, float] | None = None,
    min_liquidity_idr: float = 10_000_000_000.0,
    min_rr: float = 1.5,
    log_vetoes: bool = True,
) -> Stage1ScreenOutput:
    """Screen universe deterministically, log Hard Vetoes, and return top candidates."""
    scan_day = as_of_date or datetime.now(WIB).date()
    scan_date_str = scan_day.isoformat()
    dist_flags = {normalize_ticker(k): v for k, v in (broker_distribution_flags or {}).items()}
    net_buy_map = {normalize_ticker(k): v for k, v in (broker_net_buy or {}).items()}
    spread_map = {normalize_ticker(k): v for k, v in (spread_pct_map or {}).items()}

    passing: list[Stage1Candidate] = []
    vetoed_count = 0
    total_evaluated = 0

    for raw_ticker, df in universe_ohlcv.items():
        ticker = normalize_ticker(raw_ticker)
        if len(df.dropna()) < 50:
            continue
        total_evaluated += 1

        tech = compute_technical_snapshot(df)
        gk = evaluate_gatekeeper(ticker, board_snapshot, as_of_date=scan_day)
        veto = evaluate_hard_veto(
            HardVetoInput(
                ticker=ticker,
                avg_value_idr_20d=tech.avg_value_idr_20d,
                gatekeeper=gk,
                rr_ratio=tech.rr_ratio,
                ara_arb_flag=tech.ara_arb_flag,
                spread_pct=spread_map.get(ticker),
                eod_broker_distribution=dist_flags.get(ticker, False),
            ),
            min_liquidity_idr=min_liquidity_idr,
            min_rr=min_rr,
        )

        if not veto.passed:
            vetoed_count += 1
            if log_vetoes:
                log_shadow_veto(
                    db_path=db_path,
                    ticker=ticker,
                    scan_date=scan_date_str,
                    veto_layer="HARD_PY",
                    veto_reason=",".join(veto.reasons),
                    price_at_veto=tech.close,
                    virtual_tp=float(tech.suggested_tp1),
                    virtual_sl=float(tech.suggested_sl),
                    feature_snapshot={
                        "avg_value_idr_20d": tech.avg_value_idr_20d,
                        "rr_ratio": tech.rr_ratio,
                        "quant_score": tech.quant_score,
                        "reasons": veto.reasons,
                    },
                )
            continue

        net_buy = net_buy_map.get(ticker)
        broker_bonus = 5.0 if (net_buy is not None and net_buy > 0) else 0.0
        liquidity_bonus = min(5.0, tech.avg_value_idr_20d / 20_000_000_000.0)
        stage1_score = round(tech.quant_score + broker_bonus + liquidity_bonus, 2)

        passing.append(
            Stage1Candidate(
                ticker=ticker,
                technicals=tech,
                gatekeeper=gk,
                stage1_score=stage1_score,
                eod_broker_net_buy=net_buy,
            )
        )

    passing.sort(key=lambda item: item.stage1_score, reverse=True)
    return Stage1ScreenOutput(
        candidates=passing[:max_candidates],
        vetoed_count=vetoed_count,
        total_evaluated=total_evaluated,
    )
