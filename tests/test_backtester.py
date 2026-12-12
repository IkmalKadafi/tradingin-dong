from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from hermes_idx.config import AppConfig
from hermes_idx.db.database import db_session, init_db
from hermes_idx.learning.backtester import (
    BacktestParams,
    compare_backtest_runs,
    propose_calibrated_playbook,
    replay_ledger_backtest,
    run_backtest_subprocess,
    run_ohlcv_walkforward_backtest,
)
from hermes_idx.learning.playbook_manager import approve_playbook_version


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


def _sample_uptrend_df(days: int = 90) -> pd.DataFrame:
    dates = [datetime(2026, 7, 1) + timedelta(days=i) for i in range(days)]
    i = np.arange(days, dtype=float)
    wave = 90.0 * np.sin(i / 2.8)
    close = 4000.0 + 11.0 * i + wave
    vol = 10_000_000.0 + 4_000_000.0 * np.maximum(0.0, np.cos(i / 2.8))
    return pd.DataFrame(
        {
            "Open": close - 20.0,
            "High": close + 65.0,
            "Low": close - 50.0,
            "Close": close,
            "Volume": vol,
        },
        index=pd.DatetimeIndex(dates),
    )


def test_replay_ledger_backtest_filters_and_computes_delta(tmp_path: Path) -> None:
    db_path = tmp_path / "bt_ledger.db"
    init_db(db_path)
    cfg = _app_config()

    with db_session(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO signals_ledger (
                ticker, scan_phase, signal_date, playbook_version_id, model_version,
                regime_ihsg, equity_score, quant_score, entry_price, tp1, sl,
                virtual_lots, status, triple_barrier_label, net_pnl_pct, feature_snapshot_json
            )
            VALUES (?, 'EOD', '2026-12-01', 'v1.0.0', 'gemini-3.5-flash-lite',
                    ?, ?, ?, ?, ?, ?, 10, 'CLOSED', ?, ?, ?)
            """,
            [
                # Strong winner kept by stricter filter
                (
                    "BBCA",
                    "BULLISH",
                    80.0,
                    82.0,
                    10000.0,
                    11000.0,
                    9500.0,
                    "TP1_HIT",
                    6.0,
                    '{"net_pnl_idr": 600000.0}',
                ),
                # Weak quant score loser filtered out when min_quant_score >= 70
                (
                    "BBRI",
                    "BULLISH",
                    72.0,
                    66.0,
                    5000.0,
                    5500.0,
                    4750.0,
                    "SL_HIT",
                    -5.0,
                    '{"net_pnl_idr": -500000.0}',
                ),
                # Bearish loser excluded automatically when allow_bearish_entries=False
                (
                    "ANTM",
                    "BEARISH",
                    75.0,
                    75.0,
                    2000.0,
                    2200.0,
                    1900.0,
                    "SL_HIT",
                    -4.0,
                    '{"net_pnl_idr": -300000.0}',
                ),
            ],
        )

    base_params = BacktestParams(allow_bearish_entries=True)
    cand_params = BacktestParams(
        min_quant_score=70.0,
        min_equity_score=70.0,
        min_rr_ratio=1.6,
        allow_bearish_entries=False,
    )

    base_metrics = replay_ledger_backtest(db_path, base_params, cfg)
    cand_metrics = replay_ledger_backtest(db_path, cand_params, cfg)
    assert base_metrics.total_trades == 3
    assert cand_metrics.total_trades == 1
    assert cand_metrics.win_rate_pct == 100.0

    delta = compare_backtest_runs("ledger", base_metrics, cand_metrics, base_params, cand_params)
    assert delta.win_rate_delta_pct > 0
    assert delta.total_return_delta_pct > 0
    assert delta.is_improvement is True


def test_ohlcv_walkforward_backtest_applies_bei_friction_and_enforces_core_rules_bounds() -> None:
    cfg = _app_config()
    params = BacktestParams(
        min_quant_score=50.0,
        min_rr_ratio=1.5,
        tp_atr_multiplier=2.5,
        sl_atr_multiplier=1.5,
        max_holding_days=10,
    )
    metrics = run_ohlcv_walkforward_backtest(
        {"BBCA": _sample_uptrend_df()},
        params,
        cfg,
        step_bars=5,
    )
    assert metrics.total_trades >= 1
    assert metrics.final_equity_idr > 0

    # CORE_RULES.md bounds cannot be bypassed in BacktestParams
    with pytest.raises(ValidationError):
        BacktestParams(min_rr_ratio=1.2)
    with pytest.raises(ValidationError):
        BacktestParams(max_risk_per_trade_pct=2.5)


def test_ephemeral_subprocess_backtest_and_playbook_proposal_workflow(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "bt_sub.db"
    init_db(db_path)
    cfg = _app_config()
    pb_path = tmp_path / "STRATEGY_PLAYBOOK.md"
    v1_text = "`playbook_version_id: v1.0.0`\n\n## 1. Rules\n- Standard setup\n"
    pb_path.write_text(v1_text, encoding="utf-8")

    with db_session(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO signals_ledger (
                ticker, scan_phase, signal_date, playbook_version_id, model_version,
                regime_ihsg, equity_score, quant_score, entry_price, tp1, sl,
                virtual_lots, status, triple_barrier_label, net_pnl_pct, feature_snapshot_json
            )
            VALUES (?, 'EOD', '2026-12-01', 'v1.0.0', 'gemini-3.5-flash-lite',
                    'BULLISH', 80.0, ?, 10000.0, 11000.0, 9500.0, 10, 'CLOSED', ?, ?, ?)
            """,
            [
                ("BBCA", 85.0, "TP1_HIT", 5.5, '{"net_pnl_idr": 550000.0}'),
                ("BMRI", 66.0, "SL_HIT", -4.5, '{"net_pnl_idr": -450000.0}'),
            ],
        )

    delta = run_backtest_subprocess(
        db_path=db_path,
        app_config=cfg,
        baseline_params=BacktestParams(min_quant_score=65.0),
        candidate_params=BacktestParams(min_quant_score=75.0),
    )
    assert delta.baseline.total_trades == 2
    assert delta.candidate.total_trades == 1
    assert delta.is_improvement is True

    draft = propose_calibrated_playbook(
        db_path,
        target_version_id="v1.1.0",
        delta=delta,
        playbook_path=pb_path,
    )
    assert draft.version_id == "v1.1.0"
    assert draft.approved_by_user is False
    # Active STRATEGY_PLAYBOOK.md remains untouched until /approve
    assert pb_path.read_text(encoding="utf-8") == v1_text

    approved = approve_playbook_version(db_path, "v1.1.0", playbook_path=pb_path)
    assert approved.approved_by_user is True
    active_text = pb_path.read_text(encoding="utf-8")
    assert "playbook_version_id: v1.1.0" in active_text
    assert "## 4. Kalibrasi Parameter" in active_text
    assert "`min_quant_score`: 75.0" in active_text
