from pathlib import Path

import pytest

from hermes_idx.bot.telegram_bot import get_circuit_breaker_status, handle_bot_command
from hermes_idx.db.database import (
    CIRCUIT_BREAKER_KEY,
    db_session,
    get_state,
    init_db,
    set_state,
)
from hermes_idx.learning.playbook_manager import (
    ACTIVE_PLAYBOOK_VERSION_KEY,
    approve_playbook_version,
    list_playbook_versions,
    load_playbook_runtime_params,
    propose_playbook_revision,
    rollback_playbook_version,
)
from hermes_idx.market.gatekeeper import GatekeeperVerdict
from hermes_idx.market.ihsg_regime import IhsgRegimeResult
from hermes_idx.reasoning.confluence import evaluate_confluence
from hermes_idx.reasoning.schemas import (
    EquityResearchOutput,
    MacroStrategyOutput,
    QuantResearchOutput,
    RiskAnalysisOutput,
    Stage2MultiLensOutput,
    Stage2Result,
)
from hermes_idx.screener.stage1 import Stage1Candidate
from hermes_idx.screener.technicals import TechnicalSnapshot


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


def test_calibrated_playbook_runtime_params_applied_in_confluence_and_reset_cb_command(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "pb_runtime.db"
    init_db(db_path)
    pb_path = tmp_path / "STRATEGY_PLAYBOOK.md"
    pb_path.write_text(
        (
            "`playbook_version_id: v1.1.0`\n\n"
            "## 4. Kalibrasi Parameter\n"
            "- `min_quant_score`: 85.0\n"
            "- `min_equity_score`: 70.0\n"
            "- `min_rr_ratio`: 1.20\n"
            "- `allow_bearish_entries`: false\n"
        ),
        encoding="utf-8",
    )

    runtime_params = load_playbook_runtime_params(pb_path)
    assert runtime_params.min_quant_score == 85.0
    # CORE_RULES floor >= 1.5 enforced even if file contains lower value
    assert runtime_params.min_rr_ratio == 1.5

    candidate = Stage1Candidate(
        ticker="BBCA",
        technicals=TechnicalSnapshot(
            close=9500.0,
            prev_close=9350.0,
            change_pct=1.6,
            avg_value_idr_20d=80_000_000_000.0,
            ma20=9300.0,
            ma50=9100.0,
            rsi14=60.0,
            macd=40.0,
            macd_signal=28.0,
            macd_hist=12.0,
            atr14=150.0,
            atr_pct=1.58,
            support_20d=9050.0,
            resistance_20d=9525.0,
            trendline_slope_pct=0.25,
            volume_ratio=1.45,
            candle_pattern="STRONG_BULLISH",
            suggested_entry=9500,
            suggested_tp1=9900,
            suggested_sl=9275,
            rr_ratio=1.78,
            quant_score=78.0,
        ),
        gatekeeper=GatekeeperVerdict(ticker="BBCA", allowed=True),
        stage1_score=85.0,
        eod_broker_net_buy=None,
    )
    stage2 = Stage2Result(
        ticker="BBCA",
        playbook_version_id="v1.1.0",
        model_version="gemini-3.5-flash-lite",
        analysis=Stage2MultiLensOutput(
            equity=EquityResearchOutput(
                fundamental_bias="BULLISH",
                valuation_note="Wajar.",
                ownership_insider_signal="Stabil.",
                key_catalysts=["Kredit tumbuh"],
                equity_score=80.0,
            ),
            macro=MacroStrategyOutput(
                ihsg_regime="BULLISH",
                ihsg_sentiment_score=0.4,
                sector_flow_status="Positif",
                macro_bias="RISK_ON",
                tp_aggressiveness_mode="NORMAL",
            ),
            quant=QuantResearchOutput(
                trend_structure="Uptrend",
                volatility_risk="LOW",
                seasonality_winrate=60.0,
                broker_flow_verdict="NEUTRAL",
                quant_score=78.0,
            ),
            risk=RiskAnalysisOutput(
                bear_case_reasons=["Konsolidasi"],
                early_warning_signals=["Volume turun"],
                invalidation_price=9200.0,
                retail_hype_flag=False,
                soft_risk_veto="APPROVE",
            ),
            plain_summary_id="Setup cukup baik namun skor quant di bawah ambang v1.1.0.",
        ),
    )
    ihsg = IhsgRegimeResult(
        regime="BULLISH",
        close=7350.0,
        change_pct=0.6,
        ma20=7280.0,
        ma50=7150.0,
        ma20_slope_pct=0.35,
        as_of="2026-12-12",
    )

    dec = evaluate_confluence(candidate, stage2, ihsg, db_path, playbook_path=pb_path)
    # Only 1 pillar (EQUITY_SENTIMENT) passes because quant_score=78 < min_quant_score=85
    assert dec.action == "WAIT"
    assert dec.blocked_by_reason == "INSUFFICIENT_CONFLUENCE"

    with db_session(db_path) as conn:
        set_state(conn, CIRCUIT_BREAKER_KEY, "HALTED")
    assert get_circuit_breaker_status(db_path) == "HALTED"

    ok_unauth, _ = handle_bot_command("/reset_cb", "99999", "12345", db_path)
    assert ok_unauth is False
    assert get_circuit_breaker_status(db_path) == "HALTED"

    ok_reset, msg_reset = handle_bot_command("/reset_cb", "12345", "12345", db_path)
    assert ok_reset is True
    assert "ACTIVE" in msg_reset
    assert get_circuit_breaker_status(db_path) == "ACTIVE"
