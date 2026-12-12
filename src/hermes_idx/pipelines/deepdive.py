"""On-demand single-stock deepdive pipeline (/deepdive <KODE>) with Zapi Pluang & Stockbit."""

import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf
from pydantic import BaseModel

from hermes_idx.bot.signal_formatter import format_signal_message
from hermes_idx.clients.idx_edge import IdxEdgeClient
from hermes_idx.clients.orderbook import OrderBookCheck, fetch_pre_signal_orderbook
from hermes_idx.clients.retail_stream import (
    RetailStreamRiskSignal,
    fetch_retail_stream_risk,
)
from hermes_idx.clients.zapi import ZapiClient
from hermes_idx.config import Settings
from hermes_idx.db.database import init_db
from hermes_idx.market.gatekeeper import (
    evaluate_gatekeeper,
    fetch_daily_board_snapshot,
    normalize_ticker,
)
from hermes_idx.market.ihsg_regime import IhsgRegimeResult, fetch_ihsg_regime
from hermes_idx.market.stock_chart import render_stock_chart_subprocess
from hermes_idx.news.emitter_news import EmitterNewsBundle, fetch_emitter_news
from hermes_idx.news.ihsg_sentiment import get_ihsg_sentiment
from hermes_idx.pipelines.eod_scan import fetch_eod_broker_flow, fetch_history_ohlcv
from hermes_idx.reasoning.confluence import SignalDecision, evaluate_confluence
from hermes_idx.reasoning.schemas import Stage2Result
from hermes_idx.reasoning.stage2_engine import (
    load_playbook_version,
    run_stage2_reasoning,
)
from hermes_idx.screener.stage1 import Stage1Candidate
from hermes_idx.screener.technicals import compute_technical_snapshot

WIB = ZoneInfo("Asia/Jakarta")
logger = logging.getLogger(__name__)


class DeepDiveResult(BaseModel):
    """Complete result bundle returned by on-demand single-ticker deepdive."""

    ticker: str
    decision: SignalDecision
    orderbook: OrderBookCheck
    retail_stream: RetailStreamRiskSignal
    message_html: str
    chart_path: Path | None = None


def _load_ticker_ohlcv(
    ticker: str,
    idx_client: IdxEdgeClient | None,
) -> pd.DataFrame:
    if idx_client is not None:
        df_idx = fetch_history_ohlcv(ticker, idx_client)
        if df_idx is not None and len(df_idx) >= 50:
            return df_idx

    try:
        df_yf = yf.Ticker(f"{ticker}.JK").history(period="6mo", interval="1d")
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        logger.warning("yfinance history failed for %s: %s", ticker, exc)
        df_yf = pd.DataFrame()

    if len(df_yf.dropna()) < 50:
        raise ValueError(
            f"Data OHLCV untuk {ticker} tidak mencukupi (butuh >= 50 bar harian)."
        )
    return df_yf


def run_deepdive_for_ticker(
    ticker: str,
    settings: Settings,
    *,
    dry_run: bool = False,
    skip_llm: bool = False,
    no_chart: bool = False,
    idx_client: IdxEdgeClient | None = None,
    zapi_client: ZapiClient | None = None,
    ohlcv_df: pd.DataFrame | None = None,
    ihsg_regime: IhsgRegimeResult | None = None,
    ihsg_sentiment_score: float | None = None,
    news_bundle: EmitterNewsBundle | None = None,
    llm_caller: Callable[[str, str], str] | None = None,
    now_wib: datetime | None = None,
) -> DeepDiveResult:
    """Execute full single-stock analysis: Stage 1, Pluang OB, Stockbit Stream, Stage 2 & chart."""
    norm = normalize_ticker(ticker)
    if not norm or not norm.isalnum() or not (2 <= len(norm) <= 10):
        raise ValueError(f"Kode saham tidak valid: {ticker!r}")

    db_path = settings.env.db_path
    init_db(db_path)
    dt = now_wib or datetime.now(WIB)

    active_idx = idx_client
    if active_idx is None and settings.env.idx_edge_api_key:
        active_idx = IdxEdgeClient(
            api_key=settings.env.idx_edge_api_key,
            db_path=db_path,
            base_url=settings.app.idx_edge_base_url,
            daily_quota=settings.app.idx_edge_daily_quota,
        )

    active_zapi = zapi_client
    if active_zapi is None and settings.env.zapi_api_key:
        active_zapi = ZapiClient(
            api_key=settings.env.zapi_api_key,
            db_path=db_path,
            base_url=settings.app.zapi_base_url,
            daily_cap=settings.app.zapi_daily_hard_cap,
            monthly_quota=settings.app.zapi_monthly_quota,
            idx_max_cost=settings.app.zapi_idx_max_cost,
            pluang_stockbit_max_cost=settings.app.zapi_pluang_stockbit_max_cost,
        )

    df = ohlcv_df if ohlcv_df is not None else _load_ticker_ohlcv(norm, active_idx)
    if len(df.dropna()) < 50:
        raise ValueError(
            f"Data OHLCV untuk {norm} tidak mencukupi (butuh >= 50 bar harian)."
        )

    tech = compute_technical_snapshot(df)
    board = fetch_daily_board_snapshot(db_path=db_path, zapi_client=active_zapi)
    gatekeeper = evaluate_gatekeeper(norm, board, as_of_date=dt.date())

    broker_net_buy: float | None = None
    if active_idx is not None:
        broker_flow = fetch_eod_broker_flow(norm, active_idx)
        broker_net_buy = broker_flow.net_buy_value

    stage1_score = round(
        min(
            100.0,
            max(0.0, tech.quant_score + (10.0 if (broker_net_buy or 0.0) > 0 else 0.0)),
        ),
        2,
    )
    candidate = Stage1Candidate(
        ticker=norm,
        technicals=tech,
        gatekeeper=gatekeeper,
        stage1_score=stage1_score,
        eod_broker_net_buy=broker_net_buy,
    )

    orderbook = fetch_pre_signal_orderbook(norm, active_zapi)
    retail_stream = fetch_retail_stream_risk(norm, active_zapi)

    regime = ihsg_regime or fetch_ihsg_regime(db_path, cache_ttl_seconds=3600)
    sent_score = ihsg_sentiment_score
    if sent_score is None:
        sent_res = get_ihsg_sentiment(
            db_path=db_path,
            api_key="" if skip_llm else settings.env.gemini_api_key,
            cache_ttl_seconds=3600,
            model=settings.app.gemini_model,
            fallback_models=settings.app.gemini_fallback_models,
        )
        sent_score = sent_res.score

    playbook_ver = load_playbook_version()
    if skip_llm:
        stage2 = Stage2Result(
            ticker=norm,
            playbook_version_id=playbook_ver,
            model_version=settings.app.gemini_model,
            analysis=None,
            llm_offline=True,
            offline_note="[LLM_OFFLINE] Mode --skip-llm aktif.",
        )
    else:
        bundle = news_bundle or fetch_emitter_news(norm, db_path=db_path)
        stage2 = run_stage2_reasoning(
            candidate=candidate,
            ihsg_regime=regime,
            ihsg_sentiment_score=sent_score,
            news_bundle=bundle,
            api_key=settings.env.gemini_api_key,
            model=settings.app.gemini_model,
            fallback_models=settings.app.gemini_fallback_models,
            llm_caller=llm_caller,
            orderbook_summary=orderbook.summary_line,
            retail_stream_risk_block=(
                retail_stream.sanitized_snippets_block or retail_stream.summary_line
            ),
            db_path=db_path,
        )

    decision = evaluate_confluence(
        candidate=candidate,
        stage2=stage2,
        ihsg_regime=regime,
        db_path=db_path,
        now_wib=dt,
        record_cooldown_on_buy=False,
        log_soft_veto=not dry_run,
    )

    chart_path: Path | None = None
    if not no_chart:
        chart_path = render_stock_chart_subprocess(
            output_path=Path(f"data/charts/{norm}_deepdive.png"),
            ticker=norm,
            action=decision.action,
            entry_price=decision.entry_price,
            tp1=decision.tp1,
            sl=decision.sl,
            rr_ratio=decision.rr_ratio,
            ihsg_regime=regime.regime,
            pillars_agreed=decision.pillars_agreed,
            playbook_version_id=decision.playbook_version_id,
        )

    message_html = format_signal_message(
        decision=decision,
        ihsg_regime=regime.regime,
        scan_phase="DEEPDIVE",
        as_of_wib=dt.strftime("%Y-%m-%d %H:%M WIB"),
        orderbook_line=orderbook.summary_line,
        retail_risk_line=retail_stream.summary_line,
    )

    return DeepDiveResult(
        ticker=norm,
        decision=decision,
        orderbook=orderbook,
        retail_stream=retail_stream,
        message_html=message_html,
        chart_path=chart_path,
    )
