"""SQLite database initialization, WAL session helper, and state/FTS5 utilities."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection configured with WAL mode, busy_timeout, and foreign keys."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


@contextmanager
def db_session(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Provide a transactional SQLite connection that always closes on exit."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path) -> None:
    """Apply idempotent DDL from schema.sql to initialize or migrate the database."""
    ddl = SCHEMA_PATH.read_text(encoding="utf-8")
    with db_session(db_path) as conn:
        conn.executescript(ddl)


def set_state(
    conn: sqlite3.Connection,
    key: str,
    value: str,
    updated_at: str | None = None,
) -> None:
    """Upsert a key-value entry in system_state."""
    ts = updated_at or datetime.now(UTC).isoformat()
    conn.execute(
        """
        INSERT INTO system_state (key, value, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET
            value = excluded.value,
            updated_at = excluded.updated_at
        """,
        (key, value, ts),
    )


def get_state(
    conn: sqlite3.Connection,
    key: str,
    default: str | None = None,
) -> str | None:
    """Fetch a value from system_state or return default if absent."""
    row = conn.execute(
        "SELECT value FROM system_state WHERE key = ?",
        (key,),
    ).fetchone()
    if row is None:
        return default
    return str(row["value"])


def search_episodic_memory(
    conn: sqlite3.Connection,
    query: str,
    limit: int = 5,
) -> list[dict[str, str]]:
    """Query FTS5 episodic_memory ordered by BM25 relevance."""
    rows = conn.execute(
        """
        SELECT id, ticker, sector, regime_ihsg, pattern_tags,
               post_mortem_summary, outcome_label
        FROM episodic_memory
        WHERE episodic_memory MATCH ?
        ORDER BY bm25(episodic_memory)
        LIMIT ?
        """,
        (query, limit),
    ).fetchall()
    return [dict(row) for row in rows]


MANUAL_PAUSE_KEY = "manual_paused"
CIRCUIT_BREAKER_KEY = "circuit_breaker_status"


def set_manual_pause(db_path: Path, paused: bool) -> None:
    """Persist manual pause state ('true' or 'false') into system_state."""
    with db_session(db_path) as conn:
        set_state(conn, MANUAL_PAUSE_KEY, "true" if paused else "false")


def is_manual_paused(db_path: Path) -> bool:
    """Return True if the bot is manually paused via /pause."""
    with db_session(db_path) as conn:
        val = get_state(conn, MANUAL_PAUSE_KEY, default="false")
    return val == "true"


def get_circuit_breaker_status(db_path: Path) -> str:
    """Return current Circuit Breaker status from system_state (default ACTIVE)."""
    with db_session(db_path) as conn:
        return get_state(conn, CIRCUIT_BREAKER_KEY, default="ACTIVE") or "ACTIVE"
