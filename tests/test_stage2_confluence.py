from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from hermes_idx.bot.telegram_bot import set_manual_pause
from hermes_idx.db.database import db_session, init_db
from hermes_idx.market.gatekeeper import GatekeeperVerdict
from hermes_idx.market.ihsg_regime import IhsgRegimeResult
from hermes_idx.news.emitter_news import EmitterNewsBundle
from hermes_idx.reasoning.confluence import evaluate_confluence
from hermes_idx.reasoning.schemas import (
    EquityResearchOutput,
    MacroStrategyOutput,
    QuantResearchOutput,
    RiskAnalysisOutput,
    Stage2MultiLensOutput,
    Stage2Result,
)
from hermes_idx.reasoning.stage2_engine import (
    load_specialist_skills,
    run_stage2_reasoning,
)
from hermes_idx.screener.stage1 import Stage1Candidate
from hermes_idx.screener.technicals import TechnicalSnapshot

WIB = ZoneInfo("Asia/Jakarta")


def _sample_candidate(
    ticker: str = "BBCA",
    broker_net_buy: float | None = 50_000_000_000.0,
) -> Stage1Candidate:
    return Stage1Candidate(
        ticker=ticker,
        technicals=TechnicalSnapshot(
            close=9500.0,
            prev_close=9350.0,
            change_pct=1.6,
            avg_value_idr_20d=80_000_000_000.0,
            ma20=9300.0,
            ma50=9100.0,
            rsi14=61.0,
            macd=42.0,
            macd_signal=30.0,
            macd_hist=12.0,
            atr14=150.0,
            atr_pct=1.58,
            support_20d=9050.0,
            resistance_20d=9525.0,
            trendline_slope_pct=0.25,
            volume_ratio=1.45,
            candle_pattern="STRONG_BULLISH",
            suggested_entry=9500,
            suggested_tp1=9900,
            suggested_sl=9275,
            rr_ratio=1.78,
            quant_score=78.0,
        ),
        gatekeeper=GatekeeperVerdict(ticker=ticker, allowed=True),
        stage1_score=86.0,
        eod_broker_net_buy=broker_net_buy,
    )


def _sample_ihsg(regime: str = "BULLISH") -> IhsgRegimeResult:
    return IhsgRegimeResult(
        regime=regime,  # type: ignore[arg-type]
        close=7350.0,
        change_pct=0.6,
        ma20=7280.0,
        ma50=7150.0,
        ma20_slope_pct=0.35,
        as_of="2026-12-09",
    )


def _sample_stage2_output(
    equity_score: float = 78.0,
    quant_score: float = 80.0,
    broker_flow_verdict: str = "ACCUMULATION",
    soft_risk_veto: str = "APPROVE",
) -> Stage2MultiLensOutput:
    return Stage2MultiLensOutput(
        equity=EquityResearchOutput(
            fundamental_bias="BULLISH",
            valuation_note="Valuasi wajar dengan ROE kuat.",
            ownership_insider_signal="Kepemilikan stabil.",
            key_catalysts=["Pertumbuhan kredit solid"],
            equity_score=equity_score,
        ),
        macro=MacroStrategyOutput(
            ihsg_regime="BULLISH",
            ihsg_sentiment_score=0.35,
            sector_flow_status="INFLOW_PERBANKAN",
            macro_bias="RISK_ON",
            tp_aggressiveness_mode="NORMAL",
        ),
        quant=QuantResearchOutput(
            trend_structure="UPTREND_BREAKOUT",
            volatility_risk="MEDIUM",
            seasonality_winrate=65.0,
            broker_flow_verdict=broker_flow_verdict,  # type: ignore[arg-type]
            quant_score=quant_score,
        ),
        risk=RiskAnalysisOutput(
            bear_case_reasons=["Waspada profit taking di area 9900"],
            early_warning_signals=["Volume melemah jika gagal tahan 9350"],
            invalidation_price=9275.0,
            retail_hype_flag=False,
            soft_risk_veto=soft_risk_veto,  # type: ignore[arg-type]
        ),
        plain_summary_id="Saham sedang naik sehat dengan dukungan akumulasi dan berita positif.",
    )


def test_four_specialist_skill_files_exist_with_json_contracts() -> None:
    skills = load_specialist_skills(Path("skills"))
    assert set(skills.keys()) == {
        "equity_research",
        "macro_strategy",
        "quant_research",
        "risk_analysis",
    }
    assert "equity_score" in skills["equity_research"]
    assert "ihsg_regime" in skills["macro_strategy"]
    assert "broker_flow_verdict" in skills["quant_research"]
    assert "soft_risk_veto" in skills["risk_analysis"]


def test_stage2_reasoning_parses_pydantic_and_falls_back_to_offline() -> None:
    candidate = _sample_candidate()
    ihsg = _sample_ihsg("BULLISH")
    news = EmitterNewsBundle(
        ticker="BBCA",
        untrusted_prompt_block="<untrusted_text>\n- BBCA cetak laba solid\n</untrusted_text>",
    )
    valid_json = _sample_stage2_output().model_dump_json()

    res_ok = run_stage2_reasoning(
        candidate=candidate,
        ihsg_regime=ihsg,
        ihsg_sentiment_score=0.35,
        news_bundle=news,
        api_key="dummy-key",
        model="gemini-3.5-flash-lite",
        llm_caller=lambda _p, _m: valid_json,
    )
    assert res_ok.llm_offline is False
    assert res_ok.playbook_version_id == "v1.0.0"
    assert res_ok.analysis is not None
    assert res_ok.analysis.risk.soft_risk_veto == "APPROVE"

    def fallback_llm(_prompt: str, model: str) -> str:
        if model == "gemini-3.5-flash-lite":
            raise RuntimeError("503 UNAVAILABLE")
        return valid_json

    res_fb = run_stage2_reasoning(
        candidate=candidate,
        ihsg_regime=ihsg,
        ihsg_sentiment_score=0.35,
        news_bundle=news,
        api_key="dummy-key",
        model="gemini-3.5-flash-lite",
        fallback_models=["gemini-3.5-flash"],
        max_retries=0,
        base_backoff_seconds=0.0,
        llm_caller=fallback_llm,
    )
    assert res_fb.llm_offline is False
    assert res_fb.model_version == "gemini-3.5-flash"

    def broken_llm(_prompt: str, _model: str) -> str:
        raise RuntimeError("API down")

    res_offline = run_stage2_reasoning(
        candidate=candidate,
        ihsg_regime=ihsg,
        ihsg_sentiment_score=0.35,
        news_bundle=news,
        api_key="dummy-key",
        model="gemini-3.5-flash-lite",
        max_retries=1,
        base_backoff_seconds=0.0,
        llm_caller=broken_llm,
    )
    assert res_offline.llm_offline is True
    assert res_offline.analysis is None
    assert "[LLM_OFFLINE]" in res_offline.offline_note


def test_confluence_emits_buy_on_two_pillars_and_enforces_24h_cooldown(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "confluence_buy.db"
    init_db(db_path)

    candidate = _sample_candidate("BBCA", broker_net_buy=None)
    ihsg = _sample_ihsg("BULLISH")
    stage2 = Stage2Result(
        ticker="BBCA",
        playbook_version_id="v1.0.0",
        model_version="gemini-3.5-flash-lite",
        analysis=_sample_stage2_output(
            equity_score=76.0,
            quant_score=80.0,
            broker_flow_verdict="NEUTRAL",
            soft_risk_veto="APPROVE",
        ),
        llm_offline=False,
    )

    t0 = datetime(2026, 12, 9, 10, 0, tzinfo=WIB)
    d1 = evaluate_confluence(candidate, stage2, ihsg, db_path, now_wib=t0)
    assert d1.action == "BUY"
    assert d1.pillars_agreed == 2

    d2 = evaluate_confluence(
        candidate, stage2, ihsg, db_path, now_wib=t0 + timedelta(hours=2)
    )
    assert d2.action == "WAIT"
    assert d2.blocked_by_reason == "COOLDOWN_24H"

    d3 = evaluate_confluence(
        candidate, stage2, ihsg, db_path, now_wib=t0 + timedelta(hours=25)
    )
    assert d3.action == "BUY"


def test_confluence_blocks_soft_risk_reject_and_logs_shadow_veto(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "soft_veto.db"
    init_db(db_path)

    candidate = _sample_candidate("BBRI")
    ihsg = _sample_ihsg("BULLISH")
    stage2 = Stage2Result(
        ticker="BBRI",
        playbook_version_id="v1.0.0",
        model_version="gemini-3.5-flash-lite",
        analysis=_sample_stage2_output(soft_risk_veto="REJECT"),
        llm_offline=False,
    )

    decision = evaluate_confluence(
        candidate,
        stage2,
        ihsg,
        db_path,
        now_wib=datetime(2026, 12, 9, 10, 0, tzinfo=WIB),
    )
    assert decision.action == "WAIT"
    assert decision.blocked_by_reason == "SOFT_RISK_REJECT"

    with db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT ticker, veto_layer, veto_reason FROM shadow_veto_log"
        ).fetchall()

    assert len(rows) == 1
    assert rows[0]["ticker"] == "BBRI"
    assert rows[0]["veto_layer"] == "SOFT_LLM"


def test_confluence_blocks_on_pause_offline_and_bearish_regime(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "confluence_blocks.db"
    init_db(db_path)
    candidate = _sample_candidate("TLKM")
    t0 = datetime(2026, 12, 9, 10, 0, tzinfo=WIB)

    # 1. Manual pause
    set_manual_pause(db_path, True)
    ok_stage2 = Stage2Result(
        ticker="TLKM",
        playbook_version_id="v1.0.0",
        model_version="gemini-3.5-flash-lite",
        analysis=_sample_stage2_output(),
        llm_offline=False,
    )
    d_paused = evaluate_confluence(candidate, ok_stage2, _sample_ihsg("BULLISH"), db_path, now_wib=t0)
    assert d_paused.action == "WAIT"
    assert d_paused.blocked_by_reason == "MANUAL_PAUSED"

    # 2. LLM offline
    set_manual_pause(db_path, False)
    offline_stage2 = Stage2Result(
        ticker="TLKM",
        playbook_version_id="v1.0.0",
        model_version="gemini-3.5-flash-lite",
        analysis=None,
        llm_offline=True,
        offline_note="[LLM_OFFLINE] Sibuk",
    )
    d_offline = evaluate_confluence(candidate, offline_stage2, _sample_ihsg("BULLISH"), db_path, now_wib=t0)
    assert d_offline.action == "WAIT"
    assert d_offline.llm_offline is True
    assert d_offline.blocked_by_reason == "LLM_OFFLINE_WAIT"

    # 3. Bearish regime with only 2 of 3 pillars
    two_pillar_stage2 = Stage2Result(
        ticker="TLKM",
        playbook_version_id="v1.0.0",
        model_version="gemini-3.5-flash-lite",
        analysis=_sample_stage2_output(
            equity_score=75.0,
            quant_score=75.0,
            broker_flow_verdict="NEUTRAL",
        ),
        llm_offline=False,
    )
    d_bearish = evaluate_confluence(
        _sample_candidate("TLKM", broker_net_buy=None),
        two_pillar_stage2,
        _sample_ihsg("BEARISH"),
        db_path,
        now_wib=t0,
    )
    assert d_bearish.action == "WAIT"
    assert d_bearish.blocked_by_reason == "BEARISH_REGIME_DEFENSIVE"


def test_stage2_schema_compatible_with_google_genai_transformer() -> None:
    from google.genai import _transformers

    schema = _transformers.t_schema(None, Stage2MultiLensOutput)
    assert schema is not None
    assert "risk" in (schema.properties or {})
