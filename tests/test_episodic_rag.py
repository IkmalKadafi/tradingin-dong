import json
from pathlib import Path

from hermes_idx.config import AppConfig
from hermes_idx.db.database import db_session, init_db
from hermes_idx.learning.episodic_rag import (
    build_fts5_or_query,
    format_few_shot_rag_block,
    record_trade_post_mortem,
    retrieve_similar_episodes,
)
from hermes_idx.market.gatekeeper import GatekeeperVerdict
from hermes_idx.market.ihsg_regime import IhsgRegimeResult
from hermes_idx.news.emitter_news import EmitterNewsBundle
from hermes_idx.paper.portfolio import (
    DailyBar,
    evaluate_open_positions,
    open_paper_position,
)
from hermes_idx.reasoning.confluence import SignalDecision
from hermes_idx.reasoning.schemas import (
    EquityResearchOutput,
    MacroStrategyOutput,
    QuantResearchOutput,
    RiskAnalysisOutput,
    Stage2MultiLensOutput,
)
from hermes_idx.reasoning.stage2_engine import run_stage2_reasoning
from hermes_idx.screener.stage1 import Stage1Candidate
from hermes_idx.screener.technicals import TechnicalSnapshot


def _app_config() -> AppConfig:
    return AppConfig(
        idx_edge_daily_quota=1000,
        zapi_monthly_quota=600,
        zapi_daily_hard_cap=25,
        zapi_idx_max_cost=2,
        zapi_pluang_stockbit_max_cost=5,
        virtual_capital_idr=100_000_000,
        max_risk_per_trade_pct=1.5,
        max_open_positions=5,
        buy_fee_pct=0.15,
        sell_fee_pct=0.25,
        slippage_pct=0.20,
        circuit_breaker_max_dd_pct=10.0,
        circuit_breaker_consecutive_sl=5,
    )


def _sample_analysis() -> Stage2MultiLensOutput:
    return Stage2MultiLensOutput(
        equity=EquityResearchOutput(
            fundamental_bias="BULLISH",
            valuation_note="Valuasi wajar.",
            ownership_insider_signal="Stabil.",
            key_catalysts=["Ekspansi kredit"],
            equity_score=80.0,
        ),
        macro=MacroStrategyOutput(
            ihsg_regime="BULLISH",
            ihsg_sentiment_score=0.4,
            sector_flow_status="Inflow perbankan",
            macro_bias="RISK_ON",
            tp_aggressiveness_mode="NORMAL",
        ),
        quant=QuantResearchOutput(
            trend_structure="Uptrend",
            volatility_risk="LOW",
            seasonality_winrate=60.0,
            broker_flow_verdict="ACCUMULATION",
            quant_score=82.0,
        ),
        risk=RiskAnalysisOutput(
            bear_case_reasons=["Konsolidasi wajar"],
            early_warning_signals=["Breakdown MA20"],
            invalidation_price=9200.0,
            retail_hype_flag=False,
            soft_risk_veto="APPROVE",
        ),
        plain_summary_id="Struktur teknikal dan akumulasi bandar mendukung.",
    )


def _sample_candidate(ticker: str = "BBCA") -> Stage1Candidate:
    return Stage1Candidate(
        ticker=ticker,
        technicals=TechnicalSnapshot(
            close=9500.0,
            prev_close=9350.0,
            change_pct=1.6,
            avg_value_idr_20d=80_000_000_000.0,
            ma20=9300.0,
            ma50=9100.0,
            rsi14=60.0,
            macd=40.0,
            macd_signal=28.0,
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
            quant_score=80.0,
        ),
        gatekeeper=GatekeeperVerdict(ticker=ticker, allowed=True),
        stage1_score=85.0,
        eod_broker_net_buy=30_000_000_000.0,
    )


def test_record_post_mortem_idempotent_and_bm25_ranks_most_similar_first(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "rag.db"
    init_db(db_path)

    seeds = [
        ("ep_1", "BBCA", "BANKING", "BULLISH", "STRONG_BULLISH", "TP1_HIT", 4.5),
        ("ep_2", "BMRI", "BANKING", "BULLISH", "STRONG_BULLISH", "SL_HIT", -3.2),
        ("ep_3", "BBRI", "BANKING", "SIDEWAYS", "DOJI", "SL_HIT", -4.0),
        ("ep_4", "ANTM", "MINING", "BEARISH", "HAMMER", "TIME_EXPIRED", 0.5),
    ]
    for ep_id, ticker, sector, regime, tags, outcome, pnl in seeds:
        record_trade_post_mortem(
            db_path,
            episode_id=ep_id,
            ticker=ticker,
            sector=sector,
            regime_ihsg=regime,
            outcome_label=outcome,
            entry_price=9000.0,
            exit_price=9400.0 if pnl > 0 else 8700.0,
            net_pnl_pct=pnl,
            holding_days=4,
            pattern_tags=tags,
        )

    # Re-record ep_1 to verify idempotency (no duplicate rows)
    record_trade_post_mortem(
        db_path,
        episode_id="ep_1",
        ticker="BBCA.JK",
        sector="BANKING",
        regime_ihsg="BULLISH",
        outcome_label="TP1_HIT",
        entry_price=9000.0,
        exit_price=9450.0,
        net_pnl_pct=4.8,
        holding_days=4,
        pattern_tags="STRONG_BULLISH",
    )

    with db_session(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM episodic_memory").fetchone()[0]
    assert count == 4

    results = retrieve_similar_episodes(
        db_path,
        ticker="BBCA",
        regime_ihsg="BULLISH",
        pattern_tags="STRONG_BULLISH",
        sector="BANKING",
        limit=3,
    )
    assert len(results) == 3
    assert results[0].ticker == "BBCA"
    assert results[1].ticker == "BMRI"
    assert results[2].ticker == "BBRI"

    block = format_few_shot_rag_block(results, max_chars=400)
    assert len(block) <= 400
    assert "[TP1_HIT] BBCA" in block


def test_fts5_query_builder_handles_special_chars_and_reserved_operators(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "rag_safe.db"
    init_db(db_path)

    query = build_fts5_or_query(["BBCA.JK", "AND", "NOT", "OR", "NEAR", "BEARISH-CRASH:2026", ""])
    assert '"AND"' not in query
    assert '"NOT"' not in query
    assert '"BBCA"' in query
    assert '"BEARISH"' in query

    # Punctuation-only query must safely return [] without SQLite syntax errors
    assert build_fts5_or_query(["---", "!!!"]) == ""
    assert (
        retrieve_similar_episodes(
            db_path,
            ticker="@@@",
            regime_ihsg="AND",
            pattern_tags="OR/NOT",
        )
        == []
    )


def test_closing_paper_position_auto_writes_episodic_memory(tmp_path: Path) -> None:
    db_path = tmp_path / "auto_pm.db"
    init_db(db_path)
    cfg = _app_config()

    decision = SignalDecision(
        ticker="BBCA",
        action="BUY",
        entry_price=9500,
        tp1=9900,
        sl=9275,
        rr_ratio=1.78,
        pillars_agreed=3,
        pillar_names=["QUANT", "BROKER_FLOW_EOD", "EQUITY_SENTIMENT"],
        soft_risk_veto="APPROVE",
        playbook_version_id="v1.0.0",
        model_version="gemini-3.5-flash-lite",
        summary_id="Setup valid.",
        analysis=_sample_analysis(),
    )
    open_res = open_paper_position(
        db_path=db_path,
        decision=decision,
        app_config=cfg,
        scan_phase="EOD",
        ihsg_regime="BULLISH",
        signal_date="2026-12-01",
        feature_snapshot={"sector": "BANKING", "candle_pattern": "BULLISH_ENGULFING"},
    )
    assert open_res.opened is True
    assert open_res.signal_id is not None

    closed = evaluate_open_positions(
        db_path,
        {
            "BBCA": DailyBar(
                date="2026-12-04",
                open=9600,
                high=9950,
                low=9550,
                close=9900,
                prev_close=9550,
            )
        },
        cfg,
    )
    assert len(closed) == 1
    assert closed[0].triple_barrier_label == "TP1_HIT"

    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT id, ticker, sector, outcome_label, pattern_tags FROM episodic_memory"
        ).fetchone()
    assert row is not None
    assert row["id"] == f"signal_{open_res.signal_id}"
    assert row["ticker"] == "BBCA"
    assert row["sector"] == "BANKING"
    assert row["outcome_label"] == "TP1_HIT"
    assert "BULLISH_ENGULFING" in row["pattern_tags"]

    retrieved = retrieve_similar_episodes(
        db_path,
        ticker="BBCA",
        regime_ihsg="BULLISH",
        pattern_tags="BULLISH_ENGULFING",
        sector="BANKING",
    )
    assert len(retrieved) == 1
    assert retrieved[0].id == f"signal_{open_res.signal_id}"


def test_stage2_engine_auto_injects_dynamic_few_shot_rag_block_into_prompt(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "stage2_rag.db"
    init_db(db_path)

    record_trade_post_mortem(
        db_path,
        episode_id="hist_1",
        ticker="BBCA",
        sector="BANKING",
        regime_ihsg="BULLISH",
        outcome_label="SL_HIT",
        entry_price=9400.0,
        exit_price=9150.0,
        net_pnl_pct=-3.4,
        holding_days=3,
        pattern_tags="STRONG_BULLISH",
        custom_summary="Fakeout saat volume melemah di resistance 9500.",
    )

    candidate = _sample_candidate("BBCA")
    ihsg = IhsgRegimeResult(
        regime="BULLISH",
        close=7350.0,
        change_pct=0.6,
        ma20=7280.0,
        ma50=7150.0,
        ma20_slope_pct=0.35,
        as_of="2026-12-12",
    )
    bundle = EmitterNewsBundle(
        ticker="BBCA",
        headlines=[],
        untrusted_prompt_block="<untrusted_text></untrusted_text>",
    )
    fake_payload = json.dumps(_sample_analysis().model_dump())

    captured_with_db: list[str] = []
    res_with = run_stage2_reasoning(
        candidate=candidate,
        ihsg_regime=ihsg,
        ihsg_sentiment_score=0.3,
        news_bundle=bundle,
        api_key="test_key",
        db_path=db_path,
        sector="BANKING",
        llm_caller=lambda prompt, _m: captured_with_db.append(prompt) or fake_payload,
    )
    assert res_with.llm_offline is False
    assert "### Memori Episodik Historis (Dynamic Few-Shot RAG — FR-10)" in captured_with_db[0]
    assert "Fakeout saat volume melemah di resistance 9500." in captured_with_db[0]

    captured_no_db: list[str] = []
    run_stage2_reasoning(
        candidate=candidate,
        ihsg_regime=ihsg,
        ihsg_sentiment_score=0.3,
        news_bundle=bundle,
        api_key="test_key",
        llm_caller=lambda prompt, _m: captured_no_db.append(prompt) or fake_payload,
    )
    assert "### Memori Episodik Historis" not in captured_no_db[0]
