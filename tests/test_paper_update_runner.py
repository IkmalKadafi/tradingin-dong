from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from hermes_idx.bot.telegram_bot import get_circuit_breaker_status
from hermes_idx.config import AppConfig
from hermes_idx.db.database import db_session, init_db
from hermes_idx.paper.portfolio import DailyBar, open_paper_position
from hermes_idx.paper.updater import run_daily_paper_update
from hermes_idx.reasoning.confluence import SignalDecision

WIB = ZoneInfo("Asia/Jakarta")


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


def _buy_decision(
    ticker: str = "BBCA",
    entry: int = 1000,
    tp1: int = 1200,
    sl: int = 940,
) -> SignalDecision:
    return SignalDecision(
        ticker=ticker,
        action="BUY",
        entry_price=entry,
        tp1=tp1,
        sl=sl,
        rr_ratio=round((tp1 - entry) / max(1, entry - sl), 2),
        pillars_agreed=3,
        pillar_names=["QUANT", "BROKER_FLOW_EOD", "EQUITY_SENTIMENT"],
        soft_risk_veto="APPROVE",
        playbook_version_id="v1.0.0",
        model_version="gemini-3.5-flash-lite",
        summary_id="Setup uji update harian.",
    )


def test_daily_paper_update_skips_non_trading_day_unless_forced(tmp_path: Path) -> None:
    db_path = tmp_path / "skip.db"
    init_db(db_path)
    cfg = _app_config()

    # Saturday 2026-12-12 is a non-trading day
    saturday = datetime(2026, 12, 12, 18, 15, tzinfo=WIB)
    res_skip = run_daily_paper_update(
        db_path,
        cfg,
        bars_fetcher=lambda _t: {},
        now_wib=saturday,
        force=False,
    )
    assert res_skip.skipped is True
    assert res_skip.skip_reason == "NON_TRADING_DAY"

    res_forced = run_daily_paper_update(
        db_path,
        cfg,
        bars_fetcher=lambda _t: {},
        now_wib=saturday,
        force=True,
    )
    assert res_forced.skipped is False


def test_daily_paper_update_dry_run_simulates_without_mutating_real_db(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "dry.db"
    init_db(db_path)
    cfg = _app_config()

    opened = open_paper_position(
        db_path=db_path,
        decision=_buy_decision("BBCA"),
        app_config=cfg,
        scan_phase="EOD",
        ihsg_regime="BULLISH",
        signal_date="2026-12-09",
    )
    assert opened.opened is True

    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO shadow_veto_log (
                ticker, scan_date, veto_layer, veto_reason,
                price_at_veto, virtual_tp, virtual_sl
            )
            VALUES ('ASII', '2026-12-09', 'HARD_PY', 'RR_BELOW_1_5', 5000.0, 5300.0, 4800.0)
            """
        )

    fake_bars = {
        "BBCA": DailyBar(
            date="2026-12-10",
            open=1050,
            high=1250,
            low=1020,
            close=1220,
            prev_close=1000,
        ),
        "ASII": DailyBar(
            date="2026-12-10",
            open=5100,
            high=5350,
            low=5050,
            close=5320,
            prev_close=5000,
        ),
    }

    res = run_daily_paper_update(
        db_path=db_path,
        app_config=cfg,
        bars_fetcher=lambda _t: fake_bars,
        now_wib=datetime(2026, 12, 10, 18, 15, tzinfo=WIB),
        dry_run=True,
    )
    assert res.dry_run is True
    assert len(res.closed_positions) == 1
    assert res.closed_positions[0].triple_barrier_label == "TP1_HIT"
    assert res.shadow_vetoes_labeled == 1

    # Real DB must remain 100% untouched after --dry-run
    with db_session(db_path) as conn:
        sig_status = conn.execute(
            "SELECT status FROM signals_ledger WHERE ticker = 'BBCA'"
        ).fetchone()["status"]
        veto_label = conn.execute(
            "SELECT triple_barrier_label FROM shadow_veto_log WHERE ticker = 'ASII'"
        ).fetchone()["triple_barrier_label"]
    assert sig_status == "OPEN"
    assert veto_label is None


def test_daily_paper_update_live_closes_positions_labels_vetoes_and_triggers_circuit_breaker_alert(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "live_cb.db"
    init_db(db_path)
    cfg = _app_config()

    # Seed 4 prior SL_HIT losses + 1 OPEN position that hits SL on 2026-12-10 -> 5th consecutive SL!
    with db_session(db_path) as conn:
        for idx in range(4):
            conn.execute(
                """
                INSERT INTO signals_ledger (
                    ticker, scan_phase, signal_date, playbook_version_id, model_version,
                    regime_ihsg, entry_price, tp1, sl, virtual_lots, status,
                    triple_barrier_label, net_pnl_pct, feature_snapshot_json
                )
                VALUES (?, 'EOD', '2026-12-08', 'v1.0.0', 'gemini-3.5-flash-lite',
                        'BULLISH', 1000.0, 1200.0, 940.0, 10, 'CLOSED', 'SL_HIT', -6.0,
                        '{"net_pnl_idr": -60000.0}')
                """,
                (f"OLD{idx}",),
            )
        conn.execute(
            """
            INSERT INTO shadow_veto_log (
                ticker, scan_date, veto_layer, veto_reason,
                price_at_veto, virtual_tp, virtual_sl
            )
            VALUES ('TLKM', '2026-12-09', 'SOFT_LLM', 'BEAR_CASE', 3000.0, 3300.0, 2850.0)
            """
        )

    open_paper_position(
        db_path=db_path,
        decision=_buy_decision("BBRI"),
        app_config=cfg,
        scan_phase="EOD",
        ihsg_regime="BULLISH",
        signal_date="2026-12-09",
    )

    bars = {
        "BBRI": DailyBar(
            date="2026-12-10",
            open=935,
            high=960,
            low=925,
            close=935,
            prev_close=1000,
        ),
        "TLKM": DailyBar(
            date="2026-12-10",
            open=2950,
            high=3000,
            low=2820,
            close=2840,
            prev_close=3000,
        ),
    }

    res = run_daily_paper_update(
        db_path=db_path,
        app_config=cfg,
        bars_fetcher=lambda _t: bars,
        now_wib=datetime(2026, 12, 10, 18, 15, tzinfo=WIB),
        dry_run=False,
    )
    assert res.skipped is False
    assert len(res.closed_positions) == 1
    assert res.closed_positions[0].triple_barrier_label == "SL_HIT"
    assert res.shadow_vetoes_labeled == 1
    assert res.circuit_breaker is not None
    assert res.circuit_breaker.status == "HALTED"
    assert res.circuit_breaker.triggered_now is True
    assert res.circuit_breaker.consecutive_sl == 5
    assert get_circuit_breaker_status(db_path) == "HALTED"
    assert res.alert_html is not None and "CIRCUIT BREAKER AUTO-HALT" in res.alert_html
    assert "UPDATE PAPER TRADING HARIAN" in res.summary_html
