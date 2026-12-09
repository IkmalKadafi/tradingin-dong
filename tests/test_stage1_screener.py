from datetime import date
from pathlib import Path

import pandas as pd

from hermes_idx.db.database import db_session, init_db
from hermes_idx.market.gatekeeper import BoardSnapshot, GatekeeperVerdict
from hermes_idx.screener.hard_veto import HardVetoInput, evaluate_hard_veto
from hermes_idx.screener.stage1 import run_stage1_screener
from hermes_idx.screener.technicals import (
    compute_technical_snapshot,
    get_idx_tick_size,
    is_near_ara_or_arb,
    round_to_idx_tick,
)


def _make_rising_df(
    base_price: float = 4000.0,
    step: float = 20.0,
    volume: float = 5_000_000.0,
    bars: int = 60,
) -> pd.DataFrame:
    dates = pd.date_range("2026-09-01", periods=bars, freq="B")
    closes = [base_price + i * step for i in range(bars)]
    opens = [c - step * 0.4 for c in closes]
    highs = [c + step * 0.5 for c in closes]
    lows = [o - step * 0.5 for o in opens]
    vols = [volume * (1.5 if i == bars - 1 else 1.0) for i in range(bars)]
    return pd.DataFrame(
        {
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": closes,
            "Volume": vols,
        },
        index=dates,
    )


def test_idx_tick_size_and_rounding() -> None:
    assert get_idx_tick_size(150) == 1
    assert get_idx_tick_size(350) == 2
    assert get_idx_tick_size(1200) == 5
    assert get_idx_tick_size(3500) == 10
    assert get_idx_tick_size(9800) == 25

    assert round_to_idx_tick(9813, "nearest") == 9825
    assert round_to_idx_tick(9813, "down") == 9800
    assert round_to_idx_tick(1203, "up") == 1205


def test_is_near_ara_or_arb_detects_locks() -> None:
    assert is_near_ara_or_arb(prev_close=6000, close=7200, high=7200, low=6100) == (
        True,
        "ARA_LOCKED",
    )
    assert is_near_ara_or_arb(prev_close=1000, close=850, high=980, low=850) == (
        True,
        "ARB_LOCKED",
    )
    assert is_near_ara_or_arb(prev_close=1000, close=1025, high=1040, low=995) == (
        False,
        None,
    )


def test_compute_technical_snapshot_returns_valid_indicators() -> None:
    df = _make_rising_df(base_price=4000.0, step=20.0, volume=5_000_000.0, bars=60)
    snap = compute_technical_snapshot(df)

    assert snap.ma20 > snap.ma50
    assert snap.trendline_slope_pct > 0
    assert 0.0 <= snap.rsi14 <= 100.0
    assert snap.atr14 > 0
    assert snap.avg_value_idr_20d > 10_000_000_000
    assert snap.suggested_sl < snap.suggested_entry < snap.suggested_tp1
    assert snap.rr_ratio >= 1.5
    assert 0.0 <= snap.quant_score <= 100.0


def test_hard_veto_rejects_every_core_rule() -> None:
    ok_gatekeeper = GatekeeperVerdict(ticker="BBCA", allowed=True)
    blocked_gatekeeper = GatekeeperVerdict(
        ticker="BREN",
        allowed=False,
        blocked_reasons=["FCA_BOARD"],
    )

    r_liq = evaluate_hard_veto(
        HardVetoInput(
            ticker="LOWL",
            avg_value_idr_20d=5_000_000_000.0,
            gatekeeper=ok_gatekeeper,
            rr_ratio=2.0,
        )
    )
    assert r_liq.passed is False
    assert "LOW_LIQUIDITY" in r_liq.reasons

    r_fca = evaluate_hard_veto(
        HardVetoInput(
            ticker="BREN",
            avg_value_idr_20d=25_000_000_000.0,
            gatekeeper=blocked_gatekeeper,
            rr_ratio=2.0,
        )
    )
    assert r_fca.passed is False
    assert "FCA_BOARD" in r_fca.reasons

    r_rr = evaluate_hard_veto(
        HardVetoInput(
            ticker="BBCA",
            avg_value_idr_20d=25_000_000_000.0,
            gatekeeper=ok_gatekeeper,
            rr_ratio=1.2,
        )
    )
    assert r_rr.passed is False
    assert "RR_BELOW_1_5" in r_rr.reasons

    r_ara = evaluate_hard_veto(
        HardVetoInput(
            ticker="BBCA",
            avg_value_idr_20d=25_000_000_000.0,
            gatekeeper=ok_gatekeeper,
            rr_ratio=2.0,
            ara_arb_flag="ARA_LOCKED",
        )
    )
    assert r_ara.passed is False
    assert "ARA_LOCKED" in r_ara.reasons

    r_spread = evaluate_hard_veto(
        HardVetoInput(
            ticker="BBCA",
            avg_value_idr_20d=25_000_000_000.0,
            gatekeeper=ok_gatekeeper,
            rr_ratio=2.0,
            spread_pct=3.5,
        )
    )
    assert r_spread.passed is False
    assert "ABNORMAL_SPREAD" in r_spread.reasons

    r_dist = evaluate_hard_veto(
        HardVetoInput(
            ticker="BBCA",
            avg_value_idr_20d=25_000_000_000.0,
            gatekeeper=ok_gatekeeper,
            rr_ratio=2.0,
            eod_broker_distribution=True,
        )
    )
    assert r_dist.passed is False
    assert "EOD_BROKER_DISTRIBUTION" in r_dist.reasons

    r_clean = evaluate_hard_veto(
        HardVetoInput(
            ticker="BBCA",
            avg_value_idr_20d=50_000_000_000.0,
            gatekeeper=ok_gatekeeper,
            rr_ratio=2.2,
        )
    )
    assert r_clean.passed is True
    assert r_clean.reasons == []


def test_run_stage1_screener_caps_top_5_and_logs_shadow_veto(tmp_path: Path) -> None:
    db_path = tmp_path / "stage1.db"
    init_db(db_path)

    universe = {
        "BBRI": _make_rising_df(base_price=4000.0, step=20.0, volume=8_000_000.0),
        "BBCA": _make_rising_df(base_price=8000.0, step=35.0, volume=6_000_000.0),
        "BMRI": _make_rising_df(base_price=5000.0, step=22.0, volume=7_000_000.0),
        "TLKM": _make_rising_df(base_price=3000.0, step=14.0, volume=9_000_000.0),
        "ASII": _make_rising_df(base_price=4500.0, step=18.0, volume=6_500_000.0),
        "ICBP": _make_rising_df(base_price=9000.0, step=28.0, volume=4_000_000.0),
        "ILLQ": _make_rising_df(base_price=1000.0, step=5.0, volume=200_000.0),
        "BREN": _make_rising_df(base_price=5000.0, step=25.0, volume=5_000_000.0),
    }

    board = BoardSnapshot(fca={"BREN"})
    output = run_stage1_screener(
        universe_ohlcv=universe,
        board_snapshot=board,
        db_path=db_path,
        max_candidates=5,
        as_of_date=date(2026, 12, 9),
        broker_net_buy={"BBCA": 120_000_000_000.0, "BBRI": 80_000_000_000.0},
    )

    assert output.total_evaluated == 8
    assert output.vetoed_count == 2
    assert len(output.candidates) == 5

    scores = [c.stage1_score for c in output.candidates]
    assert scores == sorted(scores, reverse=True)

    with db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT ticker, veto_layer, veto_reason FROM shadow_veto_log ORDER BY ticker"
        ).fetchall()

    assert len(rows) == 2
    assert all(r["veto_layer"] == "HARD_PY" for r in rows)
    assert {r["ticker"] for r in rows} == {"BREN", "ILLQ"}

    # Re-running same day deduplicates shadow_veto_log; log_vetoes=False also writes 0 rows
    run_stage1_screener(
        universe_ohlcv=universe,
        board_snapshot=board,
        db_path=db_path,
        max_candidates=5,
        as_of_date=date(2026, 12, 9),
        log_vetoes=True,
    )
    run_stage1_screener(
        universe_ohlcv=universe,
        board_snapshot=board,
        db_path=db_path,
        max_candidates=5,
        as_of_date=date(2026, 12, 10),
        log_vetoes=False,
    )
    with db_session(db_path) as conn:
        total_rows = conn.execute("SELECT COUNT(*) FROM shadow_veto_log").fetchone()[0]
    assert total_rows == 2
