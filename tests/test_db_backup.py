from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

from hermes_idx.db.backup import (
    create_compressed_sqlite_backup,
    restore_sqlite_backup,
    run_weekly_backup_and_deliver,
)
from hermes_idx.db.database import (
    db_session,
    get_state,
    init_db,
    search_episodic_memory,
    set_state,
)
from hermes_idx.learning.episodic_rag import record_trade_post_mortem

WIB = ZoneInfo("Asia/Jakarta")


def test_create_compressed_backup_wal_safe_and_restore_roundtrip(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "source.db"
    init_db(db_path)

    with db_session(db_path) as conn:
        set_state(conn, "manual_paused", "true")
        conn.execute(
            """
            INSERT INTO signals_ledger (
                ticker, scan_phase, signal_date, playbook_version_id, model_version,
                regime_ihsg, entry_price, tp1, sl, virtual_lots, status
            )
            VALUES ('BBCA', 'EOD', '2026-12-12', 'v1.0.0', 'gemini-3.5-flash-lite',
                    'BULLISH', 9500.0, 9950.0, 9250.0, 10, 'OPEN')
            """
        )

    record_trade_post_mortem(
        db_path,
        episode_id="signal_1",
        ticker="BBCA",
        sector="BANKING",
        regime_ihsg="BULLISH",
        outcome_label="TP1_HIT",
        entry_price=9500.0,
        exit_price=9950.0,
        net_pnl_pct=4.1,
        holding_days=3,
        pattern_tags="STRONG_BULLISH",
    )

    out_dir = tmp_path / "backups"
    backup = create_compressed_sqlite_backup(
        db_path,
        output_dir=out_dir,
        now_wib=datetime(2026, 12, 13, 20, 0, tzinfo=WIB),
    )
    assert backup.integrity_ok is True
    assert backup.zip_path.is_file()
    assert backup.db_size_bytes > 0
    assert backup.zip_size_bytes > 0
    # Intermediate .tmp_*.db snapshot must already be deleted
    assert list(out_dir.glob("*.db")) == []

    restored_path = tmp_path / "restored" / "hermes_idx.db"
    assert restore_sqlite_backup(backup.zip_path, restored_path) is True
    assert restored_path.is_file()

    with db_session(restored_path) as r_conn:
        assert get_state(r_conn, "manual_paused") == "true"
        sig_count = r_conn.execute("SELECT COUNT(*) FROM signals_ledger").fetchone()[0]
        assert sig_count == 1
        hits = search_episodic_memory(r_conn, '"BBCA"', limit=5)
        assert len(hits) == 1
        assert hits[0]["outcome_label"] == "TP1_HIT"


def test_weekly_backup_send_document_and_cleanup_rules(tmp_path: Path) -> None:
    db_path = tmp_path / "live.db"
    init_db(db_path)
    out_dir = tmp_path / "out_ok"

    seen_endpoints: list[str] = []

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        seen_endpoints.append(request.url.path)
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

    ok_res = run_weekly_backup_and_deliver(
        db_path,
        bot_token="123:abc",
        chat_id="99999",
        output_dir=out_dir,
        dry_run=False,
        keep_local=False,
        transport=httpx.MockTransport(_ok_handler),
    )
    assert seen_endpoints == ["/bot123:abc/sendDocument"]
    assert ok_res.sent_to_telegram is True
    assert ok_res.cleaned_up is True
    assert not ok_res.zip_path.exists()

    # On Telegram failure, zip file MUST be preserved locally so data isn't lost
    out_fail = tmp_path / "out_fail"
    fail_res = run_weekly_backup_and_deliver(
        db_path,
        bot_token="123:abc",
        chat_id="99999",
        output_dir=out_fail,
        dry_run=False,
        keep_local=False,
        transport=httpx.MockTransport(lambda _r: httpx.Response(500, text="err")),
    )
    assert fail_res.sent_to_telegram is False
    assert fail_res.cleaned_up is False
    assert fail_res.zip_path.is_file()


def test_weekly_backup_dry_run_cleans_up_without_network(tmp_path: Path) -> None:
    db_path = tmp_path / "dry.db"
    init_db(db_path)
    out_dir = tmp_path / "out_dry"
    called = False

    def _never_called(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"ok": True})

    res = run_weekly_backup_and_deliver(
        db_path,
        bot_token="123:abc",
        chat_id="99999",
        output_dir=out_dir,
        dry_run=True,
        keep_local=False,
        transport=httpx.MockTransport(_never_called),
    )
    assert called is False
    assert res.integrity_ok is True
    assert res.sent_to_telegram is False
    assert res.cleaned_up is True
    assert not res.zip_path.exists()
