from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from hermes_idx.bot.telegram_bot import get_circuit_breaker_status
from hermes_idx.config import AppConfig
from hermes_idx.db.database import db_session, init_db
from hermes_idx.market.gatekeeper import GatekeeperVerdict
from hermes_idx.market.ihsg_regime import IhsgRegimeResult
from hermes_idx.paper.circuit_breaker import (
    evaluate_circuit_breaker,
    format_circuit_breaker_alert,
    reset_circuit_breaker,
)
from hermes_idx.paper.portfolio import (
    DailyBar,
    calculate_net_pnl,
    calculate_position_size,
    compute_portfolio_snapshot,
    evaluate_open_positions,
    evaluate_shadow_vetoes,
    open_paper_position,
)
from hermes_idx.reasoning.confluence import SignalDecision, evaluate_confluence
from hermes_idx.reasoning.schemas import (
    EquityResearchOutput,
    MacroStrategyOutput,
    QuantResearchOutput,
    RiskAnalysisOutput,
    Stage2MultiLensOutput,
    Stage2Result,
)
from hermes_idx.screener.stage1 import Stage1Candidate
from hermes_idx.screener.technicals import TechnicalSnapshot

WIB = ZoneInfo("Asia/Jakarta")


def _app_config(**overrides: object) -> AppConfig:
    base: dict[str, object] = {
        "idx_edge_daily_quota": 1000,
        "zapi_monthly_quota": 600,
        "zapi_daily_hard_cap": 25,
        "zapi_idx_max_cost": 2,
        "zapi_pluang_stockbit_max_cost": 5,
        "virtual_capital_idr": 100_000_000,
        "max_risk_per_trade_pct": 1.5,
        "max_open_positions": 5,
        "buy_fee_pct": 0.15,
        "sell_fee_pct": 0.25,
        "slippage_pct": 0.20,
        "circuit_breaker_max_dd_pct": 10.0,
        "circuit_breaker_consecutive_sl": 5,
    }
    base.update(overrides)
    return AppConfig.model_validate(base)


def _sample_analysis() -> Stage2MultiLensOutput:
    return Stage2MultiLensOutput(
        equity=EquityResearchOutput(
            fundamental_bias="BULLISH",
            valuation_note="Valuasi solid dengan ROE tinggi.",
            ownership_insider_signal="Kepemilikan stabil.",
            key_catalysts=["Ekspansi margin bunga"],
            equity_score=80.0,
        ),
        macro=MacroStrategyOutput(
            ihsg_regime="BULLISH",
            ihsg_sentiment_score=0.45,
            sector_flow_status="Inflow perbankan",
            macro_bias="RISK_ON",
            tp_aggressiveness_mode="NORMAL",
        ),
        quant=QuantResearchOutput(
            trend_structure="Uptrend rapi di atas MA20 & MA50",
            volatility_risk="LOW",
            seasonality_winrate=62.5,
            broker_flow_verdict="ACCUMULATION",
            quant_score=82.0,
        ),
        risk=RiskAnalysisOutput(
            bear_case_reasons=["Rawan profit taking jangka pendek"],
            early_warning_signals=["Breakdown MA20"],
            invalidation_price=9200.0,
            retail_hype_flag=False,
            soft_risk_veto="APPROVE",
        ),
        plain_summary_id="Struktur tren dan akumulasi bandar mendukung entry bertahap.",
    )


def _sample_buy_decision(
    ticker: str = "BBCA",
    entry: int = 9500,
    tp1: int = 9900,
    sl: int = 9275,
    action: str = "BUY",
) -> SignalDecision:
    rr = round((tp1 - entry) / max(1, entry - sl), 2)
    return SignalDecision(
        ticker=ticker,
        action=action,  # type: ignore[arg-type]
        entry_price=entry,
        tp1=tp1,
        sl=sl,
        rr_ratio=rr,
        pillars_agreed=3,
        pillar_names=["QUANT", "BROKER_FLOW_EOD", "EQUITY_SENTIMENT"],
        soft_risk_veto="APPROVE",
        playbook_version_id="v1.0.0",
        model_version="gemini-3.5-flash-lite",
        summary_id="Sinyal konfluensi penuh 3 pilar.",
        analysis=_sample_analysis(),
    )


def test_position_sizing_respects_1_5_pct_risk_bei_friction_and_lot_rounding() -> None:
    sizing = calculate_position_size(
        equity_idr=100_000_000.0,
        entry_price=2000.0,
        sl_price=1900.0,
        max_risk_per_trade_pct=1.5,
        buy_fee_pct=0.15,
        sell_fee_pct=0.25,
        slippage_pct=0.20,
    )
    assert sizing.lots > 0
    assert sizing.shares == sizing.lots * 100
    assert sizing.risk_idr <= 1_500_000.0
    assert sizing.notional_idr <= 25_000_000.0
    assert sizing.reason is None

    # Actual worst-case SL realization using calculate_net_pnl must stay <= 1.5% equity
    worst_case = calculate_net_pnl(
        entry_price=2000.0,
        exit_price=1900.0,
        lots=sizing.lots,
        buy_fee_pct=0.15,
        sell_fee_pct=0.25,
        slippage_pct=0.20,
    )
    assert worst_case.net_pnl_idr < 0
    assert abs(worst_case.net_pnl_idr) <= 1_500_000.0

    invalid = calculate_position_size(
        equity_idr=100_000_000.0,
        entry_price=2000.0,
        sl_price=2050.0,
    )
    assert invalid.lots == 0
    assert invalid.reason == "INVALID_PRICE_OR_EQUITY"


def test_net_pnl_applies_bei_buy_sell_fees_and_slippage() -> None:
    flat_exit = calculate_net_pnl(
        entry_price=10_000.0,
        exit_price=10_000.0,
        lots=10,
        buy_fee_pct=0.15,
        sell_fee_pct=0.25,
        slippage_pct=0.20,
    )
    # Effective entry 10020 (+0.15% buy fee = 10,035,030), exit 9980 (-0.25% sell fee = 9,955,050)
    assert flat_exit.effective_entry_price == 10020.0
    assert flat_exit.effective_exit_price == 9980.0
    assert flat_exit.net_pnl_idr < 0
    assert -0.85 < flat_exit.net_pnl_pct < -0.75

    tp_exit = calculate_net_pnl(
        entry_price=10_000.0,
        exit_price=11_000.0,
        lots=10,
        buy_fee_pct=0.15,
        sell_fee_pct=0.25,
        slippage_pct=0.20,
    )
    assert tp_exit.net_pnl_idr > 0
    assert 9.0 < tp_exit.net_pnl_pct < 9.5


def test_open_paper_position_enforces_max_5_positions_dedup_ara_lock_and_writes_attribution(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "paper.db"
    init_db(db_path)
    cfg = _app_config()

    # Non-BUY decision must be rejected
    wait_res = open_paper_position(
        db_path=db_path,
        decision=_sample_buy_decision("BBCA", action="WAIT"),
        app_config=cfg,
        scan_phase="EOD",
        ihsg_regime="BULLISH",
    )
    assert wait_res.opened is False
    assert wait_res.reason == "NOT_BUY_SIGNAL"

    # ARA/ARB locked signal must be rejected
    ara_res = open_paper_position(
        db_path=db_path,
        decision=_sample_buy_decision("BREN"),
        app_config=cfg,
        scan_phase="EOD",
        ihsg_regime="BULLISH",
        ara_arb_flag="ARA_LOCKED",
    )
    assert ara_res.opened is False
    assert ara_res.reason == "ARA_ARB_LOCKED"

    # Open 5 distinct positions
    for idx, ticker in enumerate(["BBCA.JK", "BBRI", "BMRI", "TLKM", "ASII"]):
        res = open_paper_position(
            db_path=db_path,
            decision=_sample_buy_decision(ticker),
            app_config=cfg,
            scan_phase="EOD",
            ihsg_regime="BULLISH",
            ihsg_sentiment_score=0.4,
            signal_date=f"2026-12-0{idx + 1}",
        )
        assert res.opened is True
        assert res.signal_id is not None
        assert res.virtual_lots > 0

    # Duplicate open ticker must be rejected (testing with lower max check? Dedup check hits after max if 5 full, so close 1 or test with max_open_positions=6)
    cfg_6 = _app_config(max_open_positions=6)
    dup_res = open_paper_position(
        db_path=db_path,
        decision=_sample_buy_decision("BBCA"),
        app_config=cfg_6,
        scan_phase="EOD",
        ihsg_regime="BULLISH",
    )
    assert dup_res.opened is False
    assert dup_res.reason == "ALREADY_OPEN_TICKER"

    # 6th distinct ticker blocked when max_open_positions=5
    sixth_res = open_paper_position(
        db_path=db_path,
        decision=_sample_buy_decision("ADRO"),
        app_config=cfg,
        scan_phase="EOD",
        ihsg_regime="BULLISH",
    )
    assert sixth_res.opened is False
    assert sixth_res.reason == "MAX_OPEN_POSITIONS_REACHED"

    with db_session(db_path) as conn:
        ledger_rows = conn.execute(
            "SELECT playbook_version_id, model_version, status FROM signals_ledger"
        ).fetchall()
        train_rows = conn.execute(
            "SELECT signal_id, playbook_version_id, model_version, actual_outcome FROM training_dataset"
        ).fetchall()

    assert len(ledger_rows) == 5
    assert len(train_rows) == 5
    assert all(r["playbook_version_id"] == "v1.0.0" for r in ledger_rows)
    assert all(r["model_version"] == "gemini-3.5-flash-lite" for r in ledger_rows)
    assert all(r["playbook_version_id"] == "v1.0.0" for r in train_rows)
    assert all(r["actual_outcome"] is None for r in train_rows)


def test_triple_barrier_tp1_sl_time_expired_and_arb_lock_deferral(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "triple_barrier.db"
    init_db(db_path)
    cfg = _app_config()

    for ticker in ["BBCA", "BBRI", "BMRI", "TLKM"]:
        res = open_paper_position(
            db_path=db_path,
            decision=_sample_buy_decision(ticker, entry=9500, tp1=9900, sl=9275),
            app_config=cfg,
            scan_phase="EOD",
            ihsg_regime="BULLISH",
            signal_date="2026-12-01",
        )
        assert res.opened is True

    # Day 1 bars:
    # BBCA hits TP1 cleanly
    # BBRI hits both TP1 and SL on same bar -> conservative SL_HIT priority
    # BMRI touches SL while ARB_LOCKED (prev_close=10800 -> arb=9180, close=9180=low) -> deferred!
    # TLKM stays inside barriers on day 2 (no exit yet)
    day1_bars = {
        "BBCA": DailyBar(
            date="2026-12-03",
            open=9600,
            high=9950,
            low=9550,
            close=9900,
            prev_close=9550,
        ),
        "BBRI": DailyBar(
            date="2026-12-03",
            open=9500,
            high=9950,
            low=9200,
            close=9850,
            prev_close=9500,
        ),
        "BMRI": DailyBar(
            date="2026-12-03",
            open=9180,
            high=9200,
            low=9180,
            close=9180,
            prev_close=10800,
        ),
        "TLKM": DailyBar(
            date="2026-12-03",
            open=9500,
            high=9700,
            low=9400,
            close=9600,
            prev_close=9500,
        ),
    }

    closed_day1 = evaluate_open_positions(db_path, day1_bars, cfg, max_holding_days=10)
    by_ticker = {c.ticker: c for c in closed_day1}
    assert set(by_ticker.keys()) == {"BBCA", "BBRI"}
    assert by_ticker["BBCA"].triple_barrier_label == "TP1_HIT"
    assert by_ticker["BBCA"].net_pnl_idr > 0
    assert by_ticker["BBRI"].triple_barrier_label == "SL_HIT"
    assert by_ticker["BBRI"].net_pnl_idr < 0

    # Day 11: BMRI opens unlocked and exits SL_HIT; TLKM reaches max_holding_days -> TIME_EXPIRED
    day11_bars = {
        "BMRI": DailyBar(
            date="2026-12-12",
            open=9000,
            high=9150,
            low=8950,
            close=9050,
            prev_close=9180,
        ),
        "TLKM": DailyBar(
            date="2026-12-12",
            open=9600,
            high=9750,
            low=9550,
            close=9700,
            prev_close=9600,
        ),
    }
    closed_day11 = evaluate_open_positions(db_path, day11_bars, cfg, max_holding_days=10)
    by_ticker_11 = {c.ticker: c for c in closed_day11}
    assert by_ticker_11["BMRI"].triple_barrier_label == "SL_HIT"
    assert by_ticker_11["BMRI"].exit_price == 9000.0
    assert by_ticker_11["TLKM"].triple_barrier_label == "TIME_EXPIRED"
    assert by_ticker_11["TLKM"].holding_days == 11

    with db_session(db_path) as conn:
        outcomes = dict(
            conn.execute(
                """
                SELECT s.ticker, t.actual_outcome
                FROM signals_ledger s
                JOIN training_dataset t ON t.signal_id = s.id
                """
            ).fetchall()
        )
    assert outcomes == {
        "BBCA": "TP1_HIT",
        "BBRI": "SL_HIT",
        "BMRI": "SL_HIT",
        "TLKM": "TIME_EXPIRED",
    }

    # Verify evaluate_shadow_vetoes applies identical Triple-Barrier logic
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO shadow_veto_log (
                ticker, scan_date, veto_layer, veto_reason, price_at_veto, virtual_tp, virtual_sl
            )
            VALUES ('ASII', '2026-12-01', 'HARD_PY', 'RR_BELOW_1_5', 5000.0, 5300.0, 4800.0)
            """
        )
    updated_vetoes = evaluate_shadow_vetoes(
        db_path,
        {
            "ASII": DailyBar(
                date="2026-12-04",
                open=5050,
                high=5350,
                low=5000,
                close=5300,
                prev_close=5000,
            )
        },
    )
    assert updated_vetoes == 1
    with db_session(db_path) as conn:
        label = conn.execute(
            "SELECT triple_barrier_label FROM shadow_veto_log WHERE ticker = 'ASII'"
        ).fetchone()["triple_barrier_label"]
    assert label == "TP1_HIT"


def test_circuit_breaker_halts_on_10pct_drawdown_or_5_consecutive_sl_and_blocks_new_buys(
    tmp_path: Path,
) -> None:
    # Case A: 5 consecutive SL_HIT trades trigger Auto-Halt
    db_sl = tmp_path / "cb_sl.db"
    init_db(db_sl)
    cfg = _app_config()

    for idx in range(5):
        res = open_paper_position(
            db_path=db_sl,
            decision=_sample_buy_decision(f"SL{idx}", entry=1000, tp1=1200, sl=940),
            app_config=cfg,
            scan_phase="EOD",
            ihsg_regime="BULLISH",
            signal_date="2026-12-01",
        )
        assert res.opened is True
        evaluate_open_positions(
            db_sl,
            {
                f"SL{idx}": DailyBar(
                    date="2026-12-02",
                    open=935,
                    high=960,
                    low=930,
                    close=935,
                    prev_close=1000,
                )
            },
            cfg,
        )

    cb1 = evaluate_circuit_breaker(
        db_sl, cfg, now_wib=datetime(2026, 12, 3, 18, 0, tzinfo=WIB)
    )
    assert cb1.status == "HALTED"
    assert cb1.triggered_now is True
    assert cb1.consecutive_sl == 5
    assert get_circuit_breaker_status(db_sl) == "HALTED"

    # Re-evaluating while already HALTED does not double-trigger alert
    cb2 = evaluate_circuit_breaker(db_sl, cfg)
    assert cb2.status == "HALTED"
    assert cb2.triggered_now is False

    # Both open_paper_position and evaluate_confluence block new BUY signals
    blocked_paper = open_paper_position(
        db_path=db_sl,
        decision=_sample_buy_decision("BBCA"),
        app_config=cfg,
        scan_phase="EOD",
        ihsg_regime="BULLISH",
    )
    assert blocked_paper.opened is False
    assert blocked_paper.reason == "CIRCUIT_BREAKER_HALT"

    candidate = Stage1Candidate(
        ticker="BBCA",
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
            volume_ratio=1.5,
            candle_pattern="STRONG_BULLISH",
            suggested_entry=9500,
            suggested_tp1=9900,
            suggested_sl=9275,
            rr_ratio=1.78,
            quant_score=80.0,
        ),
        gatekeeper=GatekeeperVerdict(ticker="BBCA", allowed=True),
        stage1_score=85.0,
        eod_broker_net_buy=50_000_000_000.0,
    )
    stage2 = Stage2Result(
        ticker="BBCA",
        playbook_version_id="v1.0.0",
        model_version="gemini-3.5-flash-lite",
        analysis=_sample_analysis(),
    )
    ihsg = IhsgRegimeResult(
        regime="BULLISH",
        close=7350.0,
        change_pct=0.5,
        ma20=7280.0,
        ma50=7150.0,
        ma20_slope_pct=0.3,
        as_of="2026-12-03",
    )
    conf_decision = evaluate_confluence(candidate, stage2, ihsg, db_sl)
    assert conf_decision.action == "WAIT"
    assert conf_decision.blocked_by_reason == "CIRCUIT_BREAKER_HALT"

    # Case B: Drawdown >= 10% triggers HALTED even with < 5 consecutive SLs
    db_dd = tmp_path / "cb_dd.db"
    init_db(db_dd)
    with db_session(db_dd) as conn:
        conn.execute(
            """
            INSERT INTO signals_ledger (
                ticker, scan_phase, signal_date, playbook_version_id, model_version,
                regime_ihsg, entry_price, tp1, sl, virtual_lots, status,
                triple_barrier_label, net_pnl_pct, feature_snapshot_json
            )
            VALUES (
                'MEGA', 'EOD', '2026-12-01', 'v1.0.0', 'gemini-3.5-flash-lite',
                'BULLISH', 2500.0, 2900.0, 2300.0, 100, 'CLOSED',
                'SL_HIT', -44.0, '{"net_pnl_idr": -11000000.0}'
            )
            """
        )

    snap_dd = compute_portfolio_snapshot(db_dd, cfg)
    assert snap_dd.current_drawdown_pct >= 10.0
    cb_dd = evaluate_circuit_breaker(db_dd, cfg)
    assert cb_dd.status == "HALTED"
    assert cb_dd.triggered_now is True
    assert cb_dd.consecutive_sl == 1

    alert_html = format_circuit_breaker_alert(cb_dd, as_of_wib="2026-12-03 18:00 WIB")
    assert "CIRCUIT BREAKER AUTO-HALT" in alert_html
    assert "89,000,000" in alert_html
    assert "11.00%" in alert_html

    reset_circuit_breaker(db_dd)
    assert get_circuit_breaker_status(db_dd) == "ACTIVE"


def test_same_day_bar_does_not_trigger_lookahead_close_or_veto_label(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "same_day.db"
    init_db(db_path)
    cfg = _app_config()

    opened = open_paper_position(
        db_path=db_path,
        decision=_sample_buy_decision("BBCA", entry=9500, tp1=9900, sl=9275),
        app_config=cfg,
        scan_phase="EOD",
        ihsg_regime="BULLISH",
        signal_date="2026-12-10",
    )
    assert opened.opened is True

    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO shadow_veto_log (
                ticker, scan_date, veto_layer, veto_reason,
                price_at_veto, virtual_tp, virtual_sl
            )
            VALUES ('ASII', '2026-12-10', 'HARD_PY', 'RR_BELOW_1_5', 5000.0, 5300.0, 4800.0)
            """
        )

    same_day_bars = {
        "BBCA": DailyBar(
            date="2026-12-10",
            open=9500,
            high=10000,
            low=9100,
            close=9950,
            prev_close=9400,
        ),
        "ASII": DailyBar(
            date="2026-12-10",
            open=5000,
            high=5400,
            low=4950,
            close=5350,
            prev_close=4950,
        ),
    }

    closed_same = evaluate_open_positions(db_path, same_day_bars, cfg)
    labeled_same = evaluate_shadow_vetoes(db_path, same_day_bars)
    assert closed_same == []
    assert labeled_same == 0

    next_day_bars = {
        "BBCA": DailyBar(
            date="2026-12-11",
            open=9600,
            high=9950,
            low=9550,
            close=9900,
            prev_close=9550,
        ),
        "ASII": DailyBar(
            date="2026-12-11",
            open=5050,
            high=5350,
            low=5000,
            close=5320,
            prev_close=5000,
        ),
    }
    closed_next = evaluate_open_positions(db_path, next_day_bars, cfg)
    labeled_next = evaluate_shadow_vetoes(db_path, next_day_bars)
    assert len(closed_next) == 1
    assert closed_next[0].triple_barrier_label == "TP1_HIT"
    assert labeled_next == 1
