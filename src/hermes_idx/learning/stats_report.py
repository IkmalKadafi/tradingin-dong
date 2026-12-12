"""Bab 6 Statistical KPI, version attribution, quota efficiency, and blogger trust report."""

import json
from datetime import datetime
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from hermes_idx.clients.idx_edge import get_idx_edge_remaining_quota
from hermes_idx.clients.zapi import get_zapi_usage_summary
from hermes_idx.config import AppConfig
from hermes_idx.db.database import db_session
from hermes_idx.paper.portfolio import SHARES_PER_LOT, compute_portfolio_snapshot
from hermes_idx.paper.real_executions import get_real_portfolio_summary

WIB = ZoneInfo("Asia/Jakarta")
IDX_EDGE_KPI_MAX_PCT = 35.0
ZAPI_MONTHLY_KPI_MAX_PCT = 85.0
CALIBRATION_MIN_TRADES = 30


class VersionPerformance(BaseModel):
    """Per-(playbook_version_id, model_version) paper trading KPI breakdown."""

    playbook_version_id: str
    model_version: str
    total_signals: int
    closed_signals: int
    win_count: int
    loss_count: int
    win_rate_pct: float
    profit_factor: float | None = None


class BloggerTrustMetric(BaseModel):
    """Tracked blogger source accuracy and smoothed trust weight."""

    source_name: str
    horizon_type: str
    total_mentions: int
    win_count: int
    loss_count: int
    win_rate_pct: float
    trust_weight: float


class QuotaEfficiency(BaseModel):
    """IDX Edge and Zapi quota consumption vs Bab 6 reliability targets."""

    idx_edge_used: int
    idx_edge_daily_quota: int
    idx_edge_usage_pct: float
    idx_edge_within_kpi: bool
    zapi_daily_used: int
    zapi_daily_cap: int
    zapi_monthly_used: int
    zapi_monthly_quota: int
    zapi_monthly_usage_pct: float
    zapi_within_kpi: bool


class StatsReport(BaseModel):
    """Complete Bab 6 statistical KPI & accountability snapshot."""

    generated_at_wib: str
    total_signals: int
    open_signals: int
    closed_signals: int
    attribution_coverage_pct: float
    equity_idr: float
    realized_pnl_idr: float
    net_win_rate_pct: float
    avg_planned_rr: float
    avg_realized_rr: float | None = None
    profit_factor: float | None = None
    gross_profit_idr: float
    gross_loss_idr: float
    max_drawdown_pct: float
    current_drawdown_pct: float
    consecutive_sl: int
    by_version: list[VersionPerformance] = Field(default_factory=list)
    real_total_buys: int
    real_total_sells: int
    real_realized_pnl_idr: float
    real_avg_slippage_pct: float | None = None
    quota: QuotaEfficiency
    bloggers: list[BloggerTrustMetric] = Field(default_factory=list)
    kpi_month1_status: str


def _parse_json_dict(raw: str | None) -> dict[str, object]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _is_number(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def update_blogger_trust_outcome(
    db_path: Path,
    source_name: str,
    *,
    is_win: bool,
    horizon_type: Literal["SWING_TECH", "FUNDAMENTAL_VALUE"] = "SWING_TECH",
) -> BloggerTrustMetric:
    """Update a blogger source's win/loss counts and Bayesian-smoothed trust weight."""
    name = source_name.strip()
    if not name:
        raise ValueError("Nama sumber blogger tidak boleh kosong.")

    with db_session(db_path) as conn:
        existing = conn.execute(
            """
            SELECT total_mentions, win_count, loss_count, horizon_type
            FROM blogger_trust
            WHERE source_name = ?
            """,
            (name,),
        ).fetchone()

        if existing is not None:
            total_mentions = int(existing["total_mentions"]) + 1
            win_count = int(existing["win_count"]) + (1 if is_win else 0)
            loss_count = int(existing["loss_count"]) + (0 if is_win else 1)
            active_horizon = str(existing["horizon_type"])
        else:
            total_mentions = 1
            win_count = 1 if is_win else 0
            loss_count = 0 if is_win else 1
            active_horizon = horizon_type

        denom = win_count + loss_count + 4.0
        raw_weight = ((win_count + 2.0) / denom) * 2.0
        trust_weight = round(min(1.75, max(0.25, raw_weight)), 4)

        conn.execute(
            """
            INSERT INTO blogger_trust (
                source_name, horizon_type, total_mentions,
                win_count, loss_count, trust_weight
            )
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_name) DO UPDATE SET
                horizon_type = excluded.horizon_type,
                total_mentions = excluded.total_mentions,
                win_count = excluded.win_count,
                loss_count = excluded.loss_count,
                trust_weight = excluded.trust_weight
            """,
            (name, active_horizon, total_mentions, win_count, loss_count, trust_weight),
        )

    evaluated = win_count + loss_count
    win_rate_pct = round(win_count / evaluated * 100.0, 2) if evaluated > 0 else 0.0
    return BloggerTrustMetric(
        source_name=name,
        horizon_type=active_horizon,
        total_mentions=total_mentions,
        win_count=win_count,
        loss_count=loss_count,
        win_rate_pct=win_rate_pct,
        trust_weight=trust_weight,
    )


def build_stats_report(
    db_path: Path,
    app_config: AppConfig,
    now_wib: datetime | None = None,
) -> StatsReport:
    """Aggregate paper KPI, attribution, real executions, API quotas, and blogger trust."""
    dt = now_wib or datetime.now(WIB)
    paper = compute_portfolio_snapshot(db_path, app_config)
    real = get_real_portfolio_summary(db_path)

    idx_remaining = get_idx_edge_remaining_quota(
        db_path,
        daily_quota=app_config.idx_edge_daily_quota,
        now_wib=dt,
    )
    idx_used = max(0, app_config.idx_edge_daily_quota - idx_remaining)
    idx_pct = round(idx_used / app_config.idx_edge_daily_quota * 100.0, 2)

    zapi_sum = get_zapi_usage_summary(
        db_path,
        daily_cap=app_config.zapi_daily_hard_cap,
        monthly_quota=app_config.zapi_monthly_quota,
        now_wib=dt,
    )
    zapi_month_pct = round(
        zapi_sum.monthly_used / app_config.zapi_monthly_quota * 100.0, 2
    )

    quota = QuotaEfficiency(
        idx_edge_used=idx_used,
        idx_edge_daily_quota=app_config.idx_edge_daily_quota,
        idx_edge_usage_pct=idx_pct,
        idx_edge_within_kpi=idx_pct < IDX_EDGE_KPI_MAX_PCT,
        zapi_daily_used=zapi_sum.daily_used,
        zapi_daily_cap=app_config.zapi_daily_hard_cap,
        zapi_monthly_used=zapi_sum.monthly_used,
        zapi_monthly_quota=app_config.zapi_monthly_quota,
        zapi_monthly_usage_pct=zapi_month_pct,
        zapi_within_kpi=zapi_month_pct < ZAPI_MONTHLY_KPI_MAX_PCT,
    )

    with db_session(db_path) as conn:
        signal_rows = conn.execute(
            "SELECT * FROM signals_ledger ORDER BY id ASC"
        ).fetchall()
        blogger_rows = conn.execute(
            "SELECT * FROM blogger_trust ORDER BY trust_weight DESC, total_mentions DESC"
        ).fetchall()

    total_signals = len(signal_rows)
    open_signals = 0
    closed_signals = 0
    attributed_count = 0
    planned_rrs: list[float] = []
    win_pcts: list[float] = []
    loss_pcts: list[float] = []
    gross_profit_idr = 0.0
    gross_loss_idr = 0.0
    version_buckets: dict[tuple[str, str], dict[str, float]] = {}

    for row in signal_rows:
        pb_ver = str(row["playbook_version_id"] or "").strip()
        mdl_ver = str(row["model_version"] or "").strip()
        if pb_ver and mdl_ver:
            attributed_count += 1

        bucket = version_buckets.setdefault(
            (pb_ver or "unknown", mdl_ver or "unknown"),
            {
                "total": 0.0,
                "closed": 0.0,
                "win": 0.0,
                "loss": 0.0,
                "gp": 0.0,
                "gl": 0.0,
            },
        )
        bucket["total"] += 1.0

        entry = float(row["entry_price"])
        tp1 = float(row["tp1"])
        sl = float(row["sl"])
        if entry > sl > 0:
            planned_rrs.append((tp1 - entry) / (entry - sl))

        status = str(row["status"])
        if status == "OPEN":
            open_signals += 1
        elif status == "CLOSED":
            closed_signals += 1
            bucket["closed"] += 1.0
            lots = int(row["virtual_lots"])
            buy_outflow = (
                entry
                * (1.0 + app_config.slippage_pct / 100.0)
                * (1.0 + app_config.buy_fee_pct / 100.0)
                * lots
                * SHARES_PER_LOT
            )
            snap = _parse_json_dict(row["feature_snapshot_json"])
            raw_pnl_idr = snap.get("net_pnl_idr")
            pnl_pct = (
                float(row["net_pnl_pct"]) if row["net_pnl_pct"] is not None else 0.0
            )
            if _is_number(raw_pnl_idr):
                pnl_idr = float(raw_pnl_idr)  # type: ignore[arg-type]
            else:
                pnl_idr = buy_outflow * (pnl_pct / 100.0)

            if pnl_idr > 0:
                gross_profit_idr += pnl_idr
                bucket["gp"] += pnl_idr
            elif pnl_idr < 0:
                gross_loss_idr += abs(pnl_idr)
                bucket["gl"] += abs(pnl_idr)

            if pnl_pct > 0:
                win_pcts.append(pnl_pct)
                bucket["win"] += 1.0
            else:
                loss_pcts.append(pnl_pct)
                bucket["loss"] += 1.0

    attribution_coverage_pct = (
        round(attributed_count / total_signals * 100.0, 2)
        if total_signals > 0
        else 100.0
    )
    avg_planned_rr = (
        round(sum(planned_rrs) / len(planned_rrs), 2) if planned_rrs else 0.0
    )
    avg_realized_rr: float | None = None
    if win_pcts and loss_pcts:
        mean_win = sum(win_pcts) / len(win_pcts)
        mean_loss = abs(sum(loss_pcts) / len(loss_pcts))
        if mean_loss > 0:
            avg_realized_rr = round(mean_win / mean_loss, 2)

    profit_factor = (
        round(gross_profit_idr / gross_loss_idr, 2) if gross_loss_idr > 0 else None
    )

    by_version: list[VersionPerformance] = []
    for (pb_ver, mdl_ver), b in sorted(version_buckets.items()):
        v_closed = int(b["closed"])
        v_win = int(b["win"])
        v_loss = int(b["loss"])
        v_wr = round(v_win / v_closed * 100.0, 2) if v_closed > 0 else 0.0
        v_pf = round(b["gp"] / b["gl"], 2) if b["gl"] > 0 else None
        by_version.append(
            VersionPerformance(
                playbook_version_id=pb_ver,
                model_version=mdl_ver,
                total_signals=int(b["total"]),
                closed_signals=v_closed,
                win_count=v_win,
                loss_count=v_loss,
                win_rate_pct=v_wr,
                profit_factor=v_pf,
            )
        )

    bloggers: list[BloggerTrustMetric] = []
    for row in blogger_rows:
        w = int(row["win_count"])
        losses = int(row["loss_count"])
        eval_count = w + losses
        bloggers.append(
            BloggerTrustMetric(
                source_name=str(row["source_name"]),
                horizon_type=str(row["horizon_type"]),
                total_mentions=int(row["total_mentions"]),
                win_count=w,
                loss_count=losses,
                win_rate_pct=round(w / eval_count * 100.0, 2) if eval_count > 0 else 0.0,
                trust_weight=float(row["trust_weight"]),
            )
        )

    kpi_month1_status = (
        f"READY_FOR_CALIBRATION ({closed_signals} closed)"
        if closed_signals >= CALIBRATION_MIN_TRADES
        else f"COLLECTING_DATA ({closed_signals}/{CALIBRATION_MIN_TRADES})"
    )

    return StatsReport(
        generated_at_wib=dt.strftime("%Y-%m-%d %H:%M WIB"),
        total_signals=total_signals,
        open_signals=open_signals,
        closed_signals=closed_signals,
        attribution_coverage_pct=attribution_coverage_pct,
        equity_idr=paper.equity_idr,
        realized_pnl_idr=paper.realized_pnl_idr,
        net_win_rate_pct=paper.win_rate_pct,
        avg_planned_rr=avg_planned_rr,
        avg_realized_rr=avg_realized_rr,
        profit_factor=profit_factor,
        gross_profit_idr=round(gross_profit_idr, 2),
        gross_loss_idr=round(gross_loss_idr, 2),
        max_drawdown_pct=paper.max_drawdown_pct,
        current_drawdown_pct=paper.current_drawdown_pct,
        consecutive_sl=paper.consecutive_sl,
        by_version=by_version,
        real_total_buys=real.total_buys,
        real_total_sells=real.total_sells,
        real_realized_pnl_idr=real.realized_pnl_idr,
        real_avg_slippage_pct=real.avg_slippage_pct,
        quota=quota,
        bloggers=bloggers,
        kpi_month1_status=kpi_month1_status,
    )


def format_stats_report_message(report: StatsReport) -> str:
    """Format StatsReport into a concise Bab 6 accountability digest."""
    if report.profit_factor is not None:
        pf_label = f"{report.profit_factor:.2f}"
    elif report.gross_profit_idr > 0:
        pf_label = "inf (0 loss)"
    else:
        pf_label = "N/A"

    rr_real_label = (
        f"1:{report.avg_realized_rr:.2f}" if report.avg_realized_rr is not None else "N/A"
    )
    slip_label = (
        f"{report.real_avg_slippage_pct:+.2f}%"
        if report.real_avg_slippage_pct is not None
        else "N/A"
    )
    idx_flag = "OK <35%" if report.quota.idx_edge_within_kpi else "OVER >=35%"
    zapi_flag = "OK <85%" if report.quota.zapi_within_kpi else "OVER >=85%"

    lines = [
        "LAPORAN KPI & AKUNTABILITAS HERMES-IDX",
        f"Waktu: {report.generated_at_wib} | Status: {report.kpi_month1_status}",
        "",
        "1. Performa Paper Trading (Bab 6)",
        f"- Ekuitas Virtual: Rp {report.equity_idr:,.0f} (P&L Rp {report.realized_pnl_idr:+,.0f})",
        f"- Sinyal: Total {report.total_signals} (Open {report.open_signals} / Closed {report.closed_signals})",
        f"- Net Win Rate: {report.net_win_rate_pct:.1f}% | Profit Factor: {pf_label}",
        f"- Avg R:R Plan: 1:{report.avg_planned_rr:.2f} | Avg R:R Realized: {rr_real_label}",
        (
            f"- Drawdown: {report.current_drawdown_pct:.2f}% "
            f"(Max {report.max_drawdown_pct:.2f}% | Consec SL {report.consecutive_sl})"
        ),
        "",
        f"2. Atribusi Versi (Coverage {report.attribution_coverage_pct:.1f}%)",
    ]

    if report.by_version:
        for v in report.by_version:
            v_pf = f"{v.profit_factor:.2f}" if v.profit_factor is not None else "N/A"
            lines.append(
                f"- {v.playbook_version_id} | {v.model_version}: "
                f"{v.closed_signals}/{v.total_signals} closed, "
                f"WR {v.win_rate_pct:.1f}%, PF {v_pf}"
            )
    else:
        lines.append("- Belum ada sinyal tercatat.")

    lines.extend(
        [
            "",
            "3. Eksekusi Riil (/fill & /close)",
            (
                f"- Transaksi: {report.real_total_buys} Beli / {report.real_total_sells} Jual | "
                f"P&L Riil: Rp {report.real_realized_pnl_idr:+,.0f}"
            ),
            f"- Rata-rata Slippage vs Plan: {slip_label}",
            "",
            "4. Efisiensi Kuota API",
            (
                f"- IDX Edge Harian: {report.quota.idx_edge_used}/{report.quota.idx_edge_daily_quota} "
                f"({report.quota.idx_edge_usage_pct:.1f}%) [{idx_flag}]"
            ),
            (
                f"- Zapi Bulanan: {report.quota.zapi_monthly_used}/{report.quota.zapi_monthly_quota} "
                f"({report.quota.zapi_monthly_usage_pct:.1f}%) [{zapi_flag}]"
            ),
        ]
    )

    if report.bloggers:
        lines.extend(["", "5. Akurasi Blogger (Top 5)"])
        for b in report.bloggers[:5]:
            lines.append(
                f"- {b.source_name} [{b.horizon_type}]: "
                f"WR {b.win_rate_pct:.1f}% ({b.win_count}W/{b.loss_count}L), "
                f"Weight {b.trust_weight:.2f}"
            )

    return "\n".join(lines)
