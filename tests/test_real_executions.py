from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from hermes_idx.bot.telegram_bot import handle_bot_command
from hermes_idx.config import AppConfig
from hermes_idx.db.database import db_session, init_db
from hermes_idx.paper.real_executions import (
    get_real_portfolio_summary,
    record_real_close,
    record_real_fill,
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


def _seed_open_signal(db_path: Path, ticker: str = "BBCA") -> int:
    with db_session(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO signals_ledger (
                ticker, scan_phase, signal_date, playbook_version_id, model_version,
                regime_ihsg, entry_price, tp1, sl, virtual_lots, status
            )
            VALUES (?, 'EOD', '2026-12-10', 'v1.0.0', 'gemini-3.5-flash-lite',
                    'BULLISH', 9500.0, 9950.0, 9250.0, 10, 'OPEN')
            """,
            (ticker,),
        )
        assert cursor.lastrowid is not None
        return int(cursor.lastrowid)


def test_record_real_fill_and_close_computes_slippage_and_realized_pnl(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "real.db"
    init_db(db_path)
    signal_id = _seed_open_signal(db_path, "BBCA")

    fill = record_real_fill(
        db_path=db_path,
        ticker="BBCA.JK",
        fill_price=9550.0,
        lots=10,
        buy_fee_pct=0.15,
        executed_at=datetime(2026, 12, 11, 9, 30, tzinfo=WIB),
    )
    assert fill.signal_id == signal_id
    assert fill.ticker == "BBCA"
    assert fill.planned_price == 9500.0
    assert fill.slippage_vs_plan_pct == round((9550.0 - 9500.0) / 9500.0 * 100.0, 4)
    assert fill.remaining_lots == 10

    # Partial close 4 lots at 9900
    close1 = record_real_close(
        db_path=db_path,
        ticker="BBCA",
        sell_price=9900.0,
        lots=4,
        sell_fee_pct=0.25,
        executed_at=datetime(2026, 12, 12, 10, 0, tzinfo=WIB),
    )
    assert close1.signal_id == signal_id
    assert close1.planned_price == 9950.0
    assert close1.slippage_vs_plan_pct == round((9950.0 - 9900.0) / 9950.0 * 100.0, 4)
    assert close1.remaining_lots == 6
    assert close1.realized_pnl_idr is not None and close1.realized_pnl_idr > 0

    summary_mid = get_real_portfolio_summary(db_path)
    assert len(summary_mid.holdings) == 1
    assert summary_mid.holdings[0].open_lots == 6

    # Oversell > 6 lots must raise ValueError
    with pytest.raises(ValueError, match="tidak cukup"):
        record_real_close(
            db_path=db_path,
            ticker="BBCA",
            sell_price=9850.0,
            lots=7,
        )

    # Close remaining 6 lots at 9850
    close2 = record_real_close(
        db_path=db_path,
        ticker="BBCA",
        sell_price=9850.0,
        lots=6,
        sell_fee_pct=0.25,
        executed_at=datetime(2026, 12, 12, 14, 0, tzinfo=WIB),
    )
    assert close2.remaining_lots == 0
    assert close2.realized_pnl_idr is not None and close2.realized_pnl_idr > 0

    summary_end = get_real_portfolio_summary(db_path)
    assert summary_end.holdings == []
    assert summary_end.total_invested_idr == 0.0
    assert summary_end.total_buys == 1
    assert summary_end.total_sells == 2
    assert summary_end.realized_pnl_idr == round(
        close1.realized_pnl_idr + close2.realized_pnl_idr, 2
    )


def test_real_fill_without_prior_signal_records_null_signal_id_and_slippage(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "manual_only.db"
    init_db(db_path)

    fill = record_real_fill(
        db_path=db_path,
        ticker="ANTM",
        fill_price=1500.0,
        lots=20,
    )
    assert fill.signal_id is None
    assert fill.planned_price is None
    assert fill.slippage_vs_plan_pct is None
    assert fill.remaining_lots == 20

    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT signal_id, slippage_vs_plan_pct FROM real_executions_log WHERE id = ?",
            (fill.execution_id,),
        ).fetchone()
    assert row["signal_id"] is None
    assert row["slippage_vs_plan_pct"] is None


def test_telegram_fill_close_portfolio_commands_and_validation(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "tg_exec.db"
    init_db(db_path)
    _seed_open_signal(db_path, "BBRI")
    cfg = _app_config()

    ok_fill, msg_fill = handle_bot_command(
        "/fill@hermes_bot BBRI.JK 4,550 5",
        "12345",
        "12345",
        db_path,
        app_config=cfg,
    )
    assert ok_fill is True
    assert "BELI RIIL TERCATAT: BBRI" in msg_fill
    assert "5 lot" in msg_fill

    ok_port, msg_port = handle_bot_command(
        "/portfolio",
        "12345",
        "12345",
        db_path,
        app_config=cfg,
    )
    assert ok_port is True
    assert "PORTOFOLIO HERMES-IDX" in msg_port
    assert "1. Paper Trading (Virtual)" in msg_port
    assert "2. Eksekusi Riil (/fill & /close)" in msg_port
    assert "BBRI: 5 lot" in msg_port

    ok_close, msg_close = handle_bot_command(
        "/close BBRI 4800 5",
        "12345",
        "12345",
        db_path,
        app_config=cfg,
    )
    assert ok_close is True
    assert "JUAL RIIL TERCATAT: BBRI" in msg_close
    assert "Sisa Posisi: 0 lot" in msg_close

    # Invalid arguments must fail cleanly without corrupting DB
    bad_commands = [
        "/fill BBCA",
        "/fill BBCA abc 5",
        "/fill BBCA 0 5",
        "/fill BBCA nan 5",
        "/fill BBCA 9500 2.5",
        "/fill BBCA 9500 0",
        "/close UNHELD 1000 1",
    ]
    for cmd in bad_commands:
        ok_bad, _ = handle_bot_command(cmd, "12345", "12345", db_path, app_config=cfg)
        assert ok_bad is False

    with db_session(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM real_executions_log").fetchone()[0]
    assert count == 2


def test_telegram_fill_close_portfolio_rejects_unauthorized_chat(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "tg_unauth.db"
    init_db(db_path)
    cfg = _app_config()

    for cmd in ["/fill BBCA 9500 5", "/close BBCA 9900 5", "/portfolio"]:
        ok, msg = handle_bot_command(cmd, "99999", "12345", db_path, app_config=cfg)
        assert ok is False
        assert "Unauthorized" in msg

    with db_session(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM real_executions_log").fetchone()[0]
    assert count == 0
