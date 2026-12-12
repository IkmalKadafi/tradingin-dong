from pathlib import Path

from hermes_idx.db.database import db_session, init_db
from hermes_idx.learning.veto_audit import (
    build_veto_audit_report,
    format_veto_audit_message,
)


def _insert_vetoes(
    db_path: Path,
    rows: list[tuple[str, str, str | None]],
) -> None:
    with db_session(db_path) as conn:
        for idx, (layer, reason, label) in enumerate(rows, start=1):
            conn.execute(
                """
                INSERT INTO shadow_veto_log (
                    ticker, scan_date, veto_layer, veto_reason,
                    price_at_veto, virtual_tp, virtual_sl, triple_barrier_label
                )
                VALUES (?, '2026-12-10', ?, ?, 5000.0, 5300.0, 4800.0, ?)
                """,
                (f"T{idx:03d}", layer, reason, label),
            )


def test_veto_audit_computes_false_negative_and_saved_loss_by_layer_and_reason(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "veto.db"
    init_db(db_path)

    rows: list[tuple[str, str, str | None]] = [
        # HARD_PY preventing losses cleanly (4 SL_HIT, 1 TP1_HIT -> 80% saved loss)
        ("HARD_PY", "RR_BELOW_1_5", "SL_HIT"),
        ("HARD_PY", "RR_BELOW_1_5", "SL_HIT"),
        ("HARD_PY", "RR_BELOW_1_5", "SL_HIT"),
        ("HARD_PY", "RR_BELOW_1_5", "SL_HIT"),
        ("HARD_PY", "RR_BELOW_1_5", "TP1_HIT"),
        # SOFT_LLM overly conservative (4 TP1_HIT, 1 SL_HIT -> 80% false negative)
        ("SOFT_LLM", "OVERBOUGHT_CAUTION", "TP1_HIT"),
        ("SOFT_LLM", "OVERBOUGHT_CAUTION", "TP1_HIT"),
        ("SOFT_LLM", "OVERBOUGHT_CAUTION", "TP1_HIT"),
        ("SOFT_LLM", "OVERBOUGHT_CAUTION", "TP1_HIT"),
        ("SOFT_LLM", "OVERBOUGHT_CAUTION", "SL_HIT"),
        # Pending unlabeled veto
        ("SOFT_LLM", "PENDING_CASE", None),
    ]
    _insert_vetoes(db_path, rows)

    report = build_veto_audit_report(db_path, min_samples_per_reason=5)
    assert report.total_vetoes == 11
    assert report.evaluated_vetoes == 10
    assert report.pending_vetoes == 1
    assert report.overall_false_negative_rate_pct == 50.0
    assert report.overall_saved_loss_rate_pct == 50.0

    by_layer = {layer.veto_layer: layer for layer in report.by_layer}
    assert by_layer["HARD_PY"].saved_loss_rate_pct == 80.0
    assert by_layer["HARD_PY"].false_negative_rate_pct == 20.0
    assert by_layer["SOFT_LLM"].false_negative_rate_pct == 80.0
    assert by_layer["SOFT_LLM"].saved_loss_rate_pct == 20.0

    by_reason = {item.veto_reason: item for item in report.by_reason}
    assert by_reason["RR_BELOW_1_5"].is_immutable_core_rule is True
    assert by_reason["OVERBOUGHT_CAUTION"].is_immutable_core_rule is False

    recs_by_reason = {rec.veto_reason: rec for rec in report.recommendations}
    assert recs_by_reason["OVERBOUGHT_CAUTION"].severity == "REVIEW_TUNABLE"
    assert recs_by_reason["OVERBOUGHT_CAUTION"].tunable_allowed is True
    assert recs_by_reason["RR_BELOW_1_5"].severity == "KEEP_STRICT"
    assert recs_by_reason["RR_BELOW_1_5"].tunable_allowed is False

    text = format_veto_audit_message(report)
    assert "AUDIT SHADOW VETO (FR-09)" in text
    assert "[HARD_PY | IMMUTABLE] RR_BELOW_1_5" in text
    assert "[SOFT_LLM | TUNABLE] OVERBOUGHT_CAUTION" in text


def test_hard_py_high_false_negative_never_recommends_weakening_core_rules(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "hard_fn.db"
    init_db(db_path)

    _insert_vetoes(
        db_path,
        [("HARD_PY", "LOW_LIQUIDITY", "TP1_HIT") for _ in range(5)],
    )

    report = build_veto_audit_report(db_path, min_samples_per_reason=5)
    assert report.overall_false_negative_rate_pct == 100.0
    assert len(report.recommendations) == 1
    rec = report.recommendations[0]
    assert rec.target_layer == "HARD_PY"
    assert rec.severity == "INFO"
    assert rec.tunable_allowed is False
    assert "IMMUTABLE" in rec.message


def test_empty_or_unlabeled_shadow_veto_log_returns_safe_info_recommendation(
    tmp_path: Path,
) -> None:
    db_empty = tmp_path / "empty.db"
    init_db(db_empty)

    rep_empty = build_veto_audit_report(db_empty)
    assert rep_empty.total_vetoes == 0
    assert rep_empty.evaluated_vetoes == 0
    assert rep_empty.overall_false_negative_rate_pct == 0.0
    assert len(rep_empty.recommendations) == 1
    assert rep_empty.recommendations[0].severity == "INFO"

    _insert_vetoes(db_empty, [("HARD_PY", "UNLABELED_ONLY", None)])
    rep_pending = build_veto_audit_report(db_empty)
    assert rep_pending.total_vetoes == 1
    assert rep_pending.pending_vetoes == 1
    assert rep_pending.evaluated_vetoes == 0
    assert rep_pending.recommendations[0].severity == "INFO"
