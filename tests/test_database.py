import sqlite3
from pathlib import Path

import pytest

from hermes_idx.db.database import (
    db_session,
    get_state,
    init_db,
    search_episodic_memory,
    set_state,
)


def test_init_db_enables_wal_and_busy_timeout(tmp_path: Path) -> None:
    db_path = tmp_path / "wal_test.db"
    init_db(db_path)

    with db_session(db_path) as conn:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        busy_timeout = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        foreign_keys = conn.execute("PRAGMA foreign_keys;").fetchone()[0]

    assert str(journal_mode).lower() == "wal"
    assert busy_timeout == 5000
    assert foreign_keys == 1


def test_init_db_creates_all_prd_tables_idempotently(tmp_path: Path) -> None:
    db_path = tmp_path / "schema_test.db"
    init_db(db_path)
    init_db(db_path)

    expected_tables = {
        "signals_ledger",
        "real_executions_log",
        "shadow_veto_log",
        "zap_usage_log",
        "training_dataset",
        "episodic_memory",
        "data_cache",
        "blogger_trust",
        "signal_cooldown",
        "playbook_versions",
        "system_state",
    }

    with db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table';"
        ).fetchall()
        table_names = {row[0] for row in rows}

    assert expected_tables.issubset(table_names)


def test_episodic_memory_fts5_match_query(tmp_path: Path) -> None:
    db_path = tmp_path / "fts5_test.db"
    init_db(db_path)

    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO episodic_memory (
                id, ticker, sector, regime_ihsg, pattern_tags,
                post_mortem_summary, outcome_label
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "1",
                "BBCA",
                "BANKING",
                "SIDEWAYS",
                "breakout bull_trap",
                "False breakout above resistance on weak foreign inflow",
                "SL_HIT",
            ),
        )
        conn.execute(
            """
            INSERT INTO episodic_memory (
                id, ticker, sector, regime_ihsg, pattern_tags,
                post_mortem_summary, outcome_label
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "2",
                "TLKM",
                "TELCO",
                "BULLISH",
                "pullback ma20",
                "Clean pullback bounce off MA20 with rising volume",
                "TP1_HIT",
            ),
        )

    with db_session(db_path) as conn:
        results = search_episodic_memory(conn, "breakout", limit=5)

    assert len(results) == 1
    assert results[0]["ticker"] == "BBCA"
    assert results[0]["outcome_label"] == "SL_HIT"


def test_system_state_set_and_get_upsert(tmp_path: Path) -> None:
    db_path = tmp_path / "state_test.db"
    init_db(db_path)

    with db_session(db_path) as conn:
        assert get_state(conn, "paused", default="false") == "false"
        set_state(conn, "paused", "true")
        assert get_state(conn, "paused") == "true"
        set_state(conn, "paused", "false")
        assert get_state(conn, "paused") == "false"


def test_zap_usage_log_check_constraint(tmp_path: Path) -> None:
    db_path = tmp_path / "constraint_test.db"
    init_db(db_path)

    with pytest.raises(sqlite3.IntegrityError), db_session(db_path) as conn:
        conn.execute(
            """
                INSERT INTO zap_usage_log (
                    called_at, source_group, endpoint, zap_cost, cache_hit, http_status
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
            ("2026-12-08T14:00:00Z", "INVALID", "/idx/test", 1, 0, 200),
        )
