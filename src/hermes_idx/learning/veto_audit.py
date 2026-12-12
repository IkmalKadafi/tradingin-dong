"""FR-09 Shadow Veto Audit & Calibration Analyzer (HARD_PY immutable vs SOFT_LLM tunable)."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from hermes_idx.db.database import db_session

_EVALUATED_LABELS = frozenset({"TP1_HIT", "SL_HIT", "TIME_EXPIRED"})


class VetoReasonBreakdown(BaseModel):
    """Triple-Barrier audit statistics for one (veto_layer, veto_reason) bucket."""

    veto_layer: Literal["HARD_PY", "SOFT_LLM"]
    veto_reason: str
    total_count: int
    evaluated_count: int
    tp1_hit_count: int
    sl_hit_count: int
    time_expired_count: int
    false_negative_rate_pct: float
    saved_loss_rate_pct: float
    is_immutable_core_rule: bool


class VetoLayerSummary(BaseModel):
    """Aggregated Triple-Barrier audit statistics for HARD_PY or SOFT_LLM."""

    veto_layer: Literal["HARD_PY", "SOFT_LLM"]
    total_count: int
    evaluated_count: int
    tp1_hit_count: int
    sl_hit_count: int
    time_expired_count: int
    false_negative_rate_pct: float
    saved_loss_rate_pct: float


class CalibrationRecommendation(BaseModel):
    """Calibration guidance respecting CORE_RULES.md immutability."""

    target_layer: Literal["HARD_PY", "SOFT_LLM", "PLAYBOOK"]
    severity: Literal["INFO", "REVIEW_TUNABLE", "KEEP_STRICT"]
    veto_reason: str
    message: str
    tunable_allowed: bool


class VetoAuditReport(BaseModel):
    """Complete shadow_veto_log effectiveness and calibration audit."""

    total_vetoes: int
    evaluated_vetoes: int
    pending_vetoes: int
    overall_false_negative_rate_pct: float
    overall_saved_loss_rate_pct: float
    by_layer: list[VetoLayerSummary] = Field(default_factory=list)
    by_reason: list[VetoReasonBreakdown] = Field(default_factory=list)
    recommendations: list[CalibrationRecommendation] = Field(default_factory=list)


def _new_bucket() -> dict[str, int]:
    return {
        "total": 0,
        "evaluated": 0,
        "tp1": 0,
        "sl": 0,
        "time": 0,
    }


def _bump_bucket(bucket: dict[str, int], label: str | None) -> None:
    bucket["total"] += 1
    if label in _EVALUATED_LABELS:
        bucket["evaluated"] += 1
        if label == "TP1_HIT":
            bucket["tp1"] += 1
        elif label == "SL_HIT":
            bucket["sl"] += 1
        elif label == "TIME_EXPIRED":
            bucket["time"] += 1


def _rates(bucket: dict[str, int]) -> tuple[float, float]:
    ev = bucket["evaluated"]
    if ev <= 0:
        return 0.0, 0.0
    return (
        round(bucket["tp1"] / ev * 100.0, 2),
        round(bucket["sl"] / ev * 100.0, 2),
    )


def build_veto_audit_report(
    db_path: Path,
    *,
    min_samples_per_reason: int = 5,
) -> VetoAuditReport:
    """Audit shadow_veto_log effectiveness and produce safe calibration guidance."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT veto_layer, veto_reason, triple_barrier_label "
            "FROM shadow_veto_log ORDER BY id ASC"
        ).fetchall()

    overall = _new_bucket()
    layer_buckets: dict[Literal["HARD_PY", "SOFT_LLM"], dict[str, int]] = {
        "HARD_PY": _new_bucket(),
        "SOFT_LLM": _new_bucket(),
    }
    reason_buckets: dict[tuple[Literal["HARD_PY", "SOFT_LLM"], str], dict[str, int]] = {}

    for row in rows:
        raw_layer = str(row["veto_layer"] or "HARD_PY")
        layer: Literal["HARD_PY", "SOFT_LLM"] = (
            "SOFT_LLM" if raw_layer == "SOFT_LLM" else "HARD_PY"
        )
        reason_key = str(row["veto_reason"] or "UNKNOWN").strip()[:80]
        label = (
            str(row["triple_barrier_label"])
            if row["triple_barrier_label"] is not None
            else None
        )

        _bump_bucket(overall, label)
        _bump_bucket(layer_buckets[layer], label)
        rb = reason_buckets.setdefault((layer, reason_key), _new_bucket())
        _bump_bucket(rb, label)

    overall_fnr, overall_slr = _rates(overall)

    by_layer: list[VetoLayerSummary] = []
    for layer in ("HARD_PY", "SOFT_LLM"):
        b = layer_buckets[layer]
        if b["total"] <= 0:
            continue
        fnr, slr = _rates(b)
        by_layer.append(
            VetoLayerSummary(
                veto_layer=layer,
                total_count=b["total"],
                evaluated_count=b["evaluated"],
                tp1_hit_count=b["tp1"],
                sl_hit_count=b["sl"],
                time_expired_count=b["time"],
                false_negative_rate_pct=fnr,
                saved_loss_rate_pct=slr,
            )
        )

    by_reason: list[VetoReasonBreakdown] = []
    for (layer, reason), b in sorted(
        reason_buckets.items(),
        key=lambda item: (-item[1]["total"], item[0][0], item[0][1]),
    ):
        fnr, slr = _rates(b)
        by_reason.append(
            VetoReasonBreakdown(
                veto_layer=layer,
                veto_reason=reason,
                total_count=b["total"],
                evaluated_count=b["evaluated"],
                tp1_hit_count=b["tp1"],
                sl_hit_count=b["sl"],
                time_expired_count=b["time"],
                false_negative_rate_pct=fnr,
                saved_loss_rate_pct=slr,
                is_immutable_core_rule=(layer == "HARD_PY"),
            )
        )

    recommendations: list[CalibrationRecommendation] = []
    if overall["evaluated"] == 0:
        recommendations.append(
            CalibrationRecommendation(
                target_layer="PLAYBOOK",
                severity="INFO",
                veto_reason="NONE",
                message=(
                    "Belum ada baris shadow_veto_log yang berlabel Triple-Barrier; "
                    "jalankan evaluasi posisi harian lebih dulu."
                ),
                tunable_allowed=False,
            )
        )
    else:
        for item in by_reason:
            if item.evaluated_count < min_samples_per_reason:
                continue
            if item.veto_layer == "SOFT_LLM" and item.false_negative_rate_pct >= 55.0:
                recommendations.append(
                    CalibrationRecommendation(
                        target_layer="SOFT_LLM",
                        severity="REVIEW_TUNABLE",
                        veto_reason=item.veto_reason,
                        message=(
                            f"Soft veto '{item.veto_reason}' memiliki peluang terlewat "
                            f"{item.false_negative_rate_pct:.1f}% ({item.tp1_hit_count}/{item.evaluated_count} TP1_HIT); "
                            "tinjau ulang sensitivitas di STRATEGY_PLAYBOOK.md via /approve."
                        ),
                        tunable_allowed=True,
                    )
                )
            elif item.veto_layer == "HARD_PY" and item.false_negative_rate_pct >= 55.0:
                recommendations.append(
                    CalibrationRecommendation(
                        target_layer="HARD_PY",
                        severity="INFO",
                        veto_reason=item.veto_reason,
                        message=(
                            f"Hard veto '{item.veto_reason}' memiliki {item.false_negative_rate_pct:.1f}% TP1_HIT, "
                            "namun aturan ini bersifat IMMUTABLE di CORE_RULES.md dan tidak boleh dilonggarkan."
                        ),
                        tunable_allowed=False,
                    )
                )
            elif item.saved_loss_rate_pct >= 55.0:
                recommendations.append(
                    CalibrationRecommendation(
                        target_layer=item.veto_layer,
                        severity="KEEP_STRICT",
                        veto_reason=item.veto_reason,
                        message=(
                            f"Filter '{item.veto_reason}' efektif menahan risiko "
                            f"({item.saved_loss_rate_pct:.1f}% SL_HIT dicegah); pertahankan ketat."
                        ),
                        tunable_allowed=False,
                    )
                )

        if not recommendations:
            recommendations.append(
                CalibrationRecommendation(
                    target_layer="PLAYBOOK",
                    severity="INFO",
                    veto_reason="BALANCED",
                    message=(
                        "Efektivitas veto seimbang atau jumlah sampel per alasan "
                        f"masih di bawah {min_samples_per_reason}."
                    ),
                    tunable_allowed=False,
                )
            )

    return VetoAuditReport(
        total_vetoes=overall["total"],
        evaluated_vetoes=overall["evaluated"],
        pending_vetoes=max(0, overall["total"] - overall["evaluated"]),
        overall_false_negative_rate_pct=overall_fnr,
        overall_saved_loss_rate_pct=overall_slr,
        by_layer=by_layer,
        by_reason=by_reason,
        recommendations=recommendations,
    )


def format_veto_audit_message(report: VetoAuditReport) -> str:
    """Format VetoAuditReport into a clear plain-text digest."""
    lines = [
        "AUDIT SHADOW VETO (FR-09)",
        (
            f"- Total Veto: {report.total_vetoes} "
            f"(Evaluated: {report.evaluated_vetoes} | Pending: {report.pending_vetoes})"
        ),
        (
            f"- Missed Opportunity (TP1_HIT): {report.overall_false_negative_rate_pct:.1f}% | "
            f"Saved Loss (SL_HIT): {report.overall_saved_loss_rate_pct:.1f}%"
        ),
    ]

    if report.by_layer:
        lines.append("")
        lines.append("Ringkasan per Lapisan:")
        for layer in report.by_layer:
            lines.append(
                f"- {layer.veto_layer}: {layer.evaluated_count}/{layer.total_count} eval | "
                f"TP1 {layer.false_negative_rate_pct:.1f}% | SL {layer.saved_loss_rate_pct:.1f}%"
            )

    if report.by_reason:
        lines.append("")
        lines.append("Rincian Alasan (Top 8):")
        for item in report.by_reason[:8]:
            tag = "IMMUTABLE" if item.is_immutable_core_rule else "TUNABLE"
            lines.append(
                f"- [{item.veto_layer} | {tag}] {item.veto_reason}: "
                f"{item.evaluated_count}/{item.total_count} eval "
                f"(TP1 {item.tp1_hit_count}, SL {item.sl_hit_count})"
            )

    if report.recommendations:
        lines.append("")
        lines.append("Rekomendasi Kalibrasi:")
        for rec in report.recommendations:
            lines.append(f"- [{rec.severity}] {rec.message}")

    return "\n".join(lines)
