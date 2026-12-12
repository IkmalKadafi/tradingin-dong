"""STRATEGY_PLAYBOOK.md versioning, /approve, /rollback, and CORE_RULES.md guard."""

import difflib
import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from hermes_idx.db.database import db_session, set_state

DEFAULT_PLAYBOOK_PATH = Path("STRATEGY_PLAYBOOK.md")
ACTIVE_PLAYBOOK_VERSION_KEY = "active_playbook_version"
WIB = ZoneInfo("Asia/Jakarta")
_VERSION_ID_RE = re.compile(r"^v\d+\.\d+\.\d+(?:-[A-Za-z0-9._-]+)?$")
_PLAYBOOK_LINE_RE = re.compile(r"(playbook_version_id:\s*)([A-Za-z0-9._-]+)")


class PlaybookVersionRecord(BaseModel):
    """Audited snapshot and metadata for a STRATEGY_PLAYBOOK.md revision."""

    version_id: str
    created_at: str
    backtest_delta: dict[str, Any] = Field(default_factory=dict)
    diff_summary: str
    approved_by_user: bool
    file_snapshot: str


class PlaybookRuntimeParams(BaseModel):
    """Runtime tunable thresholds parsed from active STRATEGY_PLAYBOOK.md."""

    min_quant_score: float = Field(default=65.0, ge=0.0, le=100.0)
    min_equity_score: float = Field(default=65.0, ge=0.0, le=100.0)
    min_rr_ratio: float = Field(default=1.5, ge=1.5, le=10.0)
    max_risk_per_trade_pct: float = Field(default=1.5, gt=0.0, le=1.5)
    max_holding_days: int = Field(default=10, ge=1, le=60)
    allow_bearish_entries: bool = False


_KV_FLOAT_RE = re.compile(
    r"`?(min_quant_score|min_equity_score|min_rr_ratio|max_risk_per_trade_pct|max_holding_days)`?\s*:\s*([0-9]+(?:\.[0-9]+)?)"
)
_KV_BOOL_RE = re.compile(
    r"`?(allow_bearish_entries)`?\s*:\s*(true|false)",
    re.IGNORECASE,
)


def load_playbook_runtime_params(
    playbook_path: Path = DEFAULT_PLAYBOOK_PATH,
) -> PlaybookRuntimeParams:
    """Parse calibrated parameters from STRATEGY_PLAYBOOK.md enforcing CORE_RULES floors."""
    if not playbook_path.is_file():
        return PlaybookRuntimeParams()

    content = playbook_path.read_text(encoding="utf-8")
    parsed: dict[str, Any] = {}
    for key, val in _KV_FLOAT_RE.findall(content):
        num = float(val)
        if key == "min_rr_ratio":
            parsed[key] = max(1.5, min(10.0, num))
        elif key == "max_risk_per_trade_pct":
            parsed[key] = min(1.5, max(0.1, num))
        elif key == "max_holding_days":
            parsed[key] = max(1, min(60, round(num)))
        else:
            parsed[key] = min(100.0, max(0.0, num))

    for key, val in _KV_BOOL_RE.findall(content):
        parsed[key] = val.lower() == "true"

    return PlaybookRuntimeParams.model_validate(parsed)


def _assert_not_core_rules(target_path: Path) -> None:
    if (
        target_path.name.upper() == "CORE_RULES.MD"
        or target_path.resolve() == Path("CORE_RULES.md").resolve()
    ):
        raise PermissionError(
            "CORE_RULES.md bersifat IMMUTABLE dan dilarang dimodifikasi."
        )


def _validate_version_id(version_id: str) -> str:
    cleaned = version_id.strip()
    if not _VERSION_ID_RE.match(cleaned):
        raise ValueError(
            f"Format versi playbook tidak valid: {version_id!r} (gunakan format v1.1.0)"
        )
    return cleaned


def extract_playbook_version(content: str) -> str:
    """Extract playbook_version_id from Markdown content (default v1.0.0)."""
    match = _PLAYBOOK_LINE_RE.search(content)
    return match.group(2) if match else "v1.0.0"


def _sync_version_header(content: str, version_id: str) -> str:
    if _PLAYBOOK_LINE_RE.search(content):
        return _PLAYBOOK_LINE_RE.sub(rf"\g<1>{version_id}", content, count=1)
    return f"`playbook_version_id: {version_id}`\n\n{content}"


def compute_unified_diff(
    old_text: str,
    new_text: str,
    from_label: str,
    to_label: str,
) -> str:
    """Return unified diff between two playbook snapshots."""
    return "\n".join(
        difflib.unified_diff(
            old_text.splitlines(),
            new_text.splitlines(),
            fromfile=from_label,
            tofile=to_label,
            lineterm="",
        )
    )


def _row_to_record(row: sqlite3.Row) -> PlaybookVersionRecord:
    raw_delta = row["backtest_delta_json"]
    parsed_delta: dict[str, Any] = {}
    if isinstance(raw_delta, str) and raw_delta.strip():
        try:
            loaded = json.loads(raw_delta)
            if isinstance(loaded, dict):
                parsed_delta = loaded
        except json.JSONDecodeError:
            parsed_delta = {}

    return PlaybookVersionRecord(
        version_id=str(row["version_id"]),
        created_at=str(row["created_at"]),
        backtest_delta=parsed_delta,
        diff_summary=str(row["diff_summary"]),
        approved_by_user=bool(int(row["approved_by_user"])),
        file_snapshot=str(row["file_snapshot"]),
    )


def ensure_baseline_version(
    db_path: Path,
    playbook_path: Path = DEFAULT_PLAYBOOK_PATH,
) -> PlaybookVersionRecord | None:
    """Ensure the currently active playbook file is recorded as an approved baseline."""
    _assert_not_core_rules(playbook_path)
    if not playbook_path.is_file():
        return None

    current_text = playbook_path.read_text(encoding="utf-8")
    ver = extract_playbook_version(current_text)

    with db_session(db_path) as conn:
        existing = conn.execute(
            "SELECT * FROM playbook_versions WHERE version_id = ?",
            (ver,),
        ).fetchone()
        if existing is not None:
            return _row_to_record(existing)

        now_iso = datetime.now(WIB).isoformat()
        conn.execute(
            """
            INSERT INTO playbook_versions (
                version_id, created_at, backtest_delta_json,
                diff_summary, approved_by_user, file_snapshot
            )
            VALUES (?, ?, '{}', 'Baseline active playbook snapshot', 1, ?)
            """,
            (ver, now_iso, current_text),
        )
        set_state(conn, ACTIVE_PLAYBOOK_VERSION_KEY, ver, updated_at=now_iso)
        return PlaybookVersionRecord(
            version_id=ver,
            created_at=now_iso,
            backtest_delta={},
            diff_summary="Baseline active playbook snapshot",
            approved_by_user=True,
            file_snapshot=current_text,
        )


def propose_playbook_revision(
    db_path: Path,
    *,
    version_id: str,
    new_content: str,
    diff_summary: str = "",
    backtest_delta: dict[str, Any] | None = None,
    playbook_path: Path = DEFAULT_PLAYBOOK_PATH,
    created_at: datetime | None = None,
) -> PlaybookVersionRecord:
    """Store a proposed playbook revision in SQLite without editing the active file yet."""
    _assert_not_core_rules(playbook_path)
    ver = _validate_version_id(version_id)
    if not new_content.strip():
        raise ValueError("Isi usulan playbook tidak boleh kosong.")

    ensure_baseline_version(db_path, playbook_path=playbook_path)

    old_text = (
        playbook_path.read_text(encoding="utf-8") if playbook_path.is_file() else ""
    )
    old_ver = extract_playbook_version(old_text)
    synced_content = _sync_version_header(new_content, ver)
    summary = (
        diff_summary.strip()
        or compute_unified_diff(old_text, synced_content, old_ver, ver)
        or "Revisi parameter playbook."
    )
    delta_payload = backtest_delta or {}
    delta_json = json.dumps(delta_payload, ensure_ascii=False)
    ts = (created_at or datetime.now(WIB)).isoformat()

    with db_session(db_path) as conn:
        exists = conn.execute(
            "SELECT 1 FROM playbook_versions WHERE version_id = ?",
            (ver,),
        ).fetchone()
        if exists is not None:
            raise ValueError(f"Versi playbook {ver} sudah ada.")

        conn.execute(
            """
            INSERT INTO playbook_versions (
                version_id, created_at, backtest_delta_json,
                diff_summary, approved_by_user, file_snapshot
            )
            VALUES (?, ?, ?, ?, 0, ?)
            """,
            (ver, ts, delta_json, summary, synced_content),
        )

    return PlaybookVersionRecord(
        version_id=ver,
        created_at=ts,
        backtest_delta=delta_payload,
        diff_summary=summary,
        approved_by_user=False,
        file_snapshot=synced_content,
    )


def approve_playbook_version(
    db_path: Path,
    version_id: str,
    *,
    playbook_path: Path = DEFAULT_PLAYBOOK_PATH,
) -> PlaybookVersionRecord:
    """Approve a proposed revision, activate its file snapshot, and mark approved."""
    _assert_not_core_rules(playbook_path)
    ver = _validate_version_id(version_id)
    ensure_baseline_version(db_path, playbook_path=playbook_path)

    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM playbook_versions WHERE version_id = ?",
            (ver,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Versi playbook {ver} tidak ditemukan.")

        playbook_path.write_text(str(row["file_snapshot"]), encoding="utf-8")
        conn.execute(
            "UPDATE playbook_versions SET approved_by_user = 1 WHERE version_id = ?",
            (ver,),
        )
        set_state(conn, ACTIVE_PLAYBOOK_VERSION_KEY, ver)
        updated = conn.execute(
            "SELECT * FROM playbook_versions WHERE version_id = ?",
            (ver,),
        ).fetchone()
        assert updated is not None
        return _row_to_record(updated)


def rollback_playbook_version(
    db_path: Path,
    version_id: str,
    *,
    playbook_path: Path = DEFAULT_PLAYBOOK_PATH,
) -> PlaybookVersionRecord:
    """Restore STRATEGY_PLAYBOOK.md verbatim to an earlier user-approved snapshot."""
    _assert_not_core_rules(playbook_path)
    ver = _validate_version_id(version_id)

    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM playbook_versions WHERE version_id = ?",
            (ver,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Versi playbook {ver} tidak ditemukan.")
        if int(row["approved_by_user"]) != 1:
            raise ValueError(
                f"Versi {ver} belum pernah disetujui; "
                "rollback hanya ke versi terverifikasi."
            )

        playbook_path.write_text(str(row["file_snapshot"]), encoding="utf-8")
        set_state(conn, ACTIVE_PLAYBOOK_VERSION_KEY, ver)
        return _row_to_record(row)


def list_playbook_versions(
    db_path: Path,
    limit: int = 10,
) -> list[PlaybookVersionRecord]:
    """Return recent playbook versions ordered newest first."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM playbook_versions ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_row_to_record(row) for row in rows]
