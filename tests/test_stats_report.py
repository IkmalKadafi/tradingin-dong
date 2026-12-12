from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from hermes_idx.bot.telegram_bot import handle_bot_command
from hermes_idx.config import AppConfig
from hermes_idx.db.database import db_session, init_db
from hermes_idx.learning.stats_report import (
    build_stats_report,
    format_stats_report_message,
    update_blogger_trust_outcome,
)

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


def test_build_stats_report_computes_kpi_attribution_and_version_breakdown(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "stats.db"
    init_db(db_path)
    cfg = _app_config()
    now_wib = datetime(2026, 12, 12, 20, 0, tzinfo=WIB)

    with db_session(db_path) as conn:
        # 2 closed wins, 1 closed loss, 1 open signal across 2 playbook versions
        conn.executemany(
            """
            INSERT INTO signals_ledger (
                ticker, scan_phase, signal_date, playbook_version_id, model_version,
                regime_ihsg, entry_price, tp1, sl, virtual_lots, status,
                triple_barrier_label, net_pnl_pct, feature_snapshot_json
            )
            VALUES (?, 'EOD', '2026-12-10', ?, ?, 'BULLISH', ?, ?, ?, 10, ?, ?, ?, ?)
            """,
            [
                (
                    "BBCA",
                    "v1.0.0",
                    "gemini-3.5-flash-lite",
                    10000.0,
                    11000.0,
                    9500.0,
                    "CLOSED",
                    "TP1_HIT",
                    6.0,
                    '{"net_pnl_idr": 600000.0}',
                ),
                (
                    "BBRI",
                    "v1.0.0",
                    "gemini-3.5-flash-lite",
                    5000.0,
                    5500.0,
                    4750.0,
                    "CLOSED",
                    "SL_HIT",
                    -4.0,
                    '{"net_pnl_idr": -200000.0}',
                ),
                (
                    "BMRI",
                    "v1.1.0",
                    "gemini-3.5-flash",
                    6000.0,
                    6600.0,
                    5700.0,
                    "CLOSED",
                    "TP1_HIT",
                    5.0,
                    '{"net_pnl_idr": 300000.0}',
                ),
                (
                    "TLKM",
                    "v1.1.0",
                    "gemini-3.5-flash",
                    3000.0,
                    3300.0,
                    2850.0,
                    "OPEN",
                    None,
                    None,
                    "{}",
                ),
            ],
        )
        conn.execute(
            """
            INSERT INTO real_executions_log (
                signal_id, ticker, action, fill_price, lots, broker_fee_pct,
                slippage_vs_plan_pct, executed_at
            )
            VALUES (1, 'BBCA', 'BUY', 10050.0, 5, 0.15, 0.50, '2026-12-11T09:30:00+07:00')
            """
        )
        conn.execute(
            """
            INSERT INTO zap_usage_log (called_at, source_group, endpoint, zap_cost, cache_hit, http_status)
            VALUES ('2026-12-12T10:00:00+07:00', 'IDX', '/v1/finance:idx/suspension', 5, 0, 200)
            """
        )

    report = build_stats_report(db_path, cfg, now_wib=now_wib)
    assert report.total_signals == 4
    assert report.open_signals == 1
    assert report.closed_signals == 3
    assert report.attribution_coverage_pct == 100.0
    assert report.realized_pnl_idr == 700000.0
    assert report.gross_profit_idr == 900000.0
    assert report.gross_loss_idr == 200000.0
    assert report.profit_factor == 4.5
    assert report.net_win_rate_pct == round(2 / 3 * 100.0, 2)
    assert report.avg_planned_rr == 2.0
    assert report.avg_realized_rr == round(5.5 / 4.0, 2)
    assert report.real_total_buys == 1
    assert report.real_avg_slippage_pct == 0.5
    assert report.quota.zapi_monthly_used == 5
    assert report.quota.zapi_within_kpi is True
    assert report.quota.idx_edge_within_kpi is True
    assert len(report.by_version) == 2

    text = format_stats_report_message(report)
    assert "LAPORAN KPI & AKUNTABILITAS HERMES-IDX" in text
    assert "Profit Factor: 4.50" in text
    assert "v1.0.0 | gemini-3.5-flash-lite" in text


def test_update_blogger_trust_outcome_adjusts_weight_within_bounds(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "blogger.db"
    init_db(db_path)

    m1 = update_blogger_trust_outcome(
        db_path,
        "AnalisSahamID",
        is_win=True,
        horizon_type="SWING_TECH",
    )
    assert m1.total_mentions == 1
    assert m1.win_count == 1
    assert m1.loss_count == 0
    assert m1.trust_weight > 1.0

    for _ in range(15):
        m_high = update_blogger_trust_outcome(db_path, "AnalisSahamID", is_win=True)
    assert 0.25 <= m_high.trust_weight <= 1.75

    for _ in range(20):
        m_low = update_blogger_trust_outcome(
            db_path,
            "PompomBlog",
            is_win=False,
            horizon_type="FUNDAMENTAL_VALUE",
        )
    assert 0.25 <= m_low.trust_weight < 1.0


def test_telegram_stats_command_and_authorization(tmp_path: Path) -> None:
    db_path = tmp_path / "tg_stats.db"
    init_db(db_path)
    cfg = _app_config()

    ok_unauth, msg_unauth = handle_bot_command(
        "/stats", "99999", "12345", db_path, app_config=cfg
    )
    assert ok_unauth is False
    assert "Unauthorized" in msg_unauth

    ok_stats, msg_stats = handle_bot_command(
        "/stats@hermes_bot", "12345", "12345", db_path, app_config=cfg
    )
    assert ok_stats is True
    assert "LAPORAN KPI & AKUNTABILITAS HERMES-IDX" in msg_stats
    assert "COLLECTING_DATA (0/30)" in msg_stats
