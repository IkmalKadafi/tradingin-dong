from pathlib import Path

import pytest

from hermes_idx.bot.telegram_bot import handle_bot_command
from hermes_idx.db.database import db_session, get_state, init_db
from hermes_idx.learning.playbook_manager import (
    ACTIVE_PLAYBOOK_VERSION_KEY,
    approve_playbook_version,
    list_playbook_versions,
    propose_playbook_revision,
    rollback_playbook_version,
)


def test_propose_approve_and_rollback_restores_exact_content(tmp_path: Path) -> None:
    db_path = tmp_path / "pb.db"
    init_db(db_path)
    pb_path = tmp_path / "STRATEGY_PLAYBOOK.md"

    v1_text = (
        "# STRATEGY_PLAYBOOK.md (TUNABLE)\n\n"
        "`playbook_version_id: v1.0.0`\n\n"
        "## Parameter\n- Risiko maksimal: 1.5%\n"
    )
    pb_path.write_text(v1_text, encoding="utf-8")

    v1_1_proposed = (
        "# STRATEGY_PLAYBOOK.md (TUNABLE)\n\n"
        "`playbook_version_id: v1.0.0`\n\n"
        "## Parameter\n- Risiko maksimal: 1.0%\n- Min R:R: 1.8\n"
    )
    proposed = propose_playbook_revision(
        db_path,
        version_id="v1.1.0",
        new_content=v1_1_proposed,
        backtest_delta={"win_rate_delta": 3.5, "profit_factor_delta": 0.18},
        playbook_path=pb_path,
    )
    assert proposed.version_id == "v1.1.0"
    assert proposed.approved_by_user is False
    assert "playbook_version_id: v1.1.0" in proposed.file_snapshot
    # Proposing must NOT overwrite active playbook file yet
    assert pb_path.read_text(encoding="utf-8") == v1_text

    # Unapproved version cannot be rolled back to
    with pytest.raises(ValueError, match="belum pernah disetujui"):
        rollback_playbook_version(db_path, "v1.1.0", playbook_path=pb_path)

    approved = approve_playbook_version(db_path, "v1.1.0", playbook_path=pb_path)
    assert approved.approved_by_user is True
    assert pb_path.read_text(encoding="utf-8") == proposed.file_snapshot
    assert "playbook_version_id: v1.1.0" in pb_path.read_text(encoding="utf-8")

    with db_session(db_path) as conn:
        assert get_state(conn, ACTIVE_PLAYBOOK_VERSION_KEY) == "v1.1.0"

    rolled = rollback_playbook_version(db_path, "v1.0.0", playbook_path=pb_path)
    assert rolled.version_id == "v1.0.0"
    assert pb_path.read_text(encoding="utf-8") == v1_text

    with db_session(db_path) as conn:
        assert get_state(conn, ACTIVE_PLAYBOOK_VERSION_KEY) == "v1.0.0"

    versions = list_playbook_versions(db_path)
    assert {v.version_id for v in versions} == {"v1.0.0", "v1.1.0"}


def test_core_rules_is_strictly_immutable_against_propose_approve_and_rollback(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "core_guard.db"
    init_db(db_path)
    fake_core = tmp_path / "CORE_RULES.md"
    fake_core.write_text("# IMMUTABLE", encoding="utf-8")

    for target in (fake_core, Path("CORE_RULES.md")):
        with pytest.raises(PermissionError, match="IMMUTABLE"):
            propose_playbook_revision(
                db_path,
                version_id="v9.9.9",
                new_content="hack",
                playbook_path=target,
            )
        with pytest.raises(PermissionError, match="IMMUTABLE"):
            approve_playbook_version(db_path, "v9.9.9", playbook_path=target)
        with pytest.raises(PermissionError, match="IMMUTABLE"):
            rollback_playbook_version(db_path, "v1.0.0", playbook_path=target)

    assert fake_core.read_text(encoding="utf-8") == "# IMMUTABLE"


def test_telegram_approve_and_rollback_commands_and_authorization(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "tg_pb.db"
    init_db(db_path)
    pb_path = tmp_path / "STRATEGY_PLAYBOOK.md"
    v1_text = "`playbook_version_id: v1.0.0`\n# Initial\n"
    pb_path.write_text(v1_text, encoding="utf-8")

    propose_playbook_revision(
        db_path,
        version_id="v1.2.0",
        new_content="`playbook_version_id: v1.2.0`\n# Tighter risk\n",
        diff_summary="Tighten stop and raise R:R",
        playbook_path=pb_path,
    )

    # Unauthorized chat rejected cleanly
    ok_unauth, msg_unauth = handle_bot_command(
        "/approve v1.2.0",
        "99999",
        "12345",
        db_path,
        playbook_path=pb_path,
    )
    assert ok_unauth is False
    assert "Unauthorized" in msg_unauth
    assert pb_path.read_text(encoding="utf-8") == v1_text

    # Missing argument or unknown version fails cleanly
    ok_usage, _ = handle_bot_command(
        "/approve", "12345", "12345", db_path, playbook_path=pb_path
    )
    assert ok_usage is False
    ok_missing, _ = handle_bot_command(
        "/approve v9.9.9", "12345", "12345", db_path, playbook_path=pb_path
    )
    assert ok_missing is False

    # Authorized approve succeeds
    ok_app, msg_app = handle_bot_command(
        "/approve@hermes_bot v1.2.0",
        "12345",
        "12345",
        db_path,
        playbook_path=pb_path,
    )
    assert ok_app is True
    assert "PLAYBOOK DISETUJUI & AKTIF: v1.2.0" in msg_app
    assert "# Tighter risk" in pb_path.read_text(encoding="utf-8")

    # Authorized rollback restores v1.0.0 byte-for-byte
    ok_rb, msg_rb = handle_bot_command(
        "/rollback v1.0.0",
        "12345",
        "12345",
        db_path,
        playbook_path=pb_path,
    )
    assert ok_rb is True
    assert "PLAYBOOK ROLLBACK BERHASIL: v1.0.0" in msg_rb
    assert pb_path.read_text(encoding="utf-8") == v1_text
