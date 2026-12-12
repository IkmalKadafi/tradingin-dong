"""Telegram control bot (/pause, /resume, /status, /fill, /close, /portfolio, /deepdive, /approve, /rollback)."""

import asyncio
import math
from collections.abc import Callable
from pathlib import Path

from telegram import Update
from telegram.ext import Application, ApplicationBuilder, CommandHandler, ContextTypes

from hermes_idx.bot.signal_formatter import deliver_signal_to_telegram
from hermes_idx.config import AppConfig, Settings, load_settings
from hermes_idx.db.database import (
    CIRCUIT_BREAKER_KEY,
    MANUAL_PAUSE_KEY,
    get_circuit_breaker_status,
    is_manual_paused,
    set_manual_pause,
)
from hermes_idx.learning.playbook_manager import (
    DEFAULT_PLAYBOOK_PATH,
    approve_playbook_version,
    rollback_playbook_version,
)
from hermes_idx.learning.stats_report import (
    build_stats_report,
    format_stats_report_message,
)
from hermes_idx.market.gatekeeper import normalize_ticker
from hermes_idx.paper.circuit_breaker import reset_circuit_breaker
from hermes_idx.paper.portfolio import compute_portfolio_snapshot
from hermes_idx.paper.real_executions import (
    format_portfolio_message,
    get_real_portfolio_summary,
    record_real_close,
    record_real_fill,
)
from hermes_idx.pipelines.deepdive import run_deepdive_for_ticker

__all__ = [
    "CIRCUIT_BREAKER_KEY",
    "MANUAL_PAUSE_KEY",
    "build_telegram_application",
    "get_circuit_breaker_status",
    "handle_bot_command",
    "is_manual_paused",
    "set_manual_pause",
]

FILL_USAGE = "Format: /fill <KODE> <HARGA> <LOT> (contoh: /fill BBCA 9550 5)"
CLOSE_USAGE = "Format: /close <KODE> <HARGA> <LOT> (contoh: /close BBCA 9950 5)"
DEEPDIVE_USAGE = "Format: /deepdive <KODE> (contoh: /deepdive BBCA)"
APPROVE_USAGE = "Format: /approve <VERSION> (contoh: /approve v1.1.0)"
ROLLBACK_USAGE = "Format: /rollback <VERSION> (contoh: /rollback v1.0.0)"


def _default_app_config() -> AppConfig:
    cfg_path = Path("config/config.json")
    if cfg_path.is_file():
        return load_settings(config_path=cfg_path, env_file=None).app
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


def _parse_trade_args(parts: list[str], usage: str) -> tuple[str, float, int]:
    if len(parts) != 4:
        raise ValueError(usage)

    ticker = parts[1].strip()
    raw_price = parts[2].strip().replace(",", "").replace("_", "")
    raw_lots = parts[3].strip().replace(",", "").replace("_", "")

    if not raw_lots or "." in raw_lots:
        raise ValueError(f"Jumlah lot harus bilangan bulat positif.\n{usage}")

    try:
        price = float(raw_price)
        lots = int(raw_lots)
    except ValueError as exc:
        raise ValueError(f"Harga atau lot harus berupa angka.\n{usage}") from exc

    if not math.isfinite(price) or price <= 0 or lots <= 0:
        raise ValueError(f"Harga dan lot harus > 0.\n{usage}")

    return ticker, price, lots


def _format_fill_reply(rec_slip: float | None, rec_plan: float | None) -> str:
    if rec_slip is None or rec_plan is None:
        return "Slippage vs Plan: N/A (belum ada sinyal BUY acuan)"
    return f"Slippage vs Plan: {rec_slip:+.2f}% (Plan Rp {rec_plan:,.0f})"


def handle_bot_command(
    command: str,
    chat_id: str,
    allowed_chat_id: str,
    db_path: Path,
    app_config: AppConfig | None = None,
    deepdive_runner: Callable[[str], str] | None = None,
    playbook_path: Path = DEFAULT_PLAYBOOK_PATH,
) -> tuple[bool, str]:
    """Process bot commands strictly from the authorized chat_id."""
    if not allowed_chat_id or str(chat_id) != str(allowed_chat_id):
        return False, "Unauthorized chat."

    parts = command.strip().split()
    cmd = parts[0].split("@")[0].lower() if parts else ""

    if cmd == "/pause":
        set_manual_pause(db_path, True)
        return True, "Hermes-IDX PAUSED. Sinyal BUY baru dijeda."
    if cmd == "/resume":
        set_manual_pause(db_path, False)
        return True, "Hermes-IDX RESUMED (ACTIVE). Pemantauan sinyal dilanjutkan."
    if cmd == "/status":
        paused = is_manual_paused(db_path)
        cb_status = get_circuit_breaker_status(db_path)
        state_label = "PAUSED" if paused else "ACTIVE"
        return True, f"Status: {state_label} | Circuit Breaker: {cb_status}"

    cfg = app_config or _default_app_config()

    if cmd == "/fill":
        try:
            ticker, price, lots = _parse_trade_args(parts, FILL_USAGE)
            rec = record_real_fill(
                db_path=db_path,
                ticker=ticker,
                fill_price=price,
                lots=lots,
                buy_fee_pct=cfg.buy_fee_pct,
            )
        except ValueError as exc:
            return False, str(exc)

        slip_line = _format_fill_reply(rec.slippage_vs_plan_pct, rec.planned_price)
        return (
            True,
            "\n".join(
                [
                    f"BELI RIIL TERCATAT: {rec.ticker}",
                    f"- Harga: Rp {rec.fill_price:,.0f} x {rec.lots} lot (Fee Rp {rec.fee_idr:,.0f})",
                    f"- {slip_line}",
                    f"- Total Posisi Terbuka: {rec.remaining_lots} lot",
                ]
            ),
        )

    if cmd == "/close":
        try:
            ticker, price, lots = _parse_trade_args(parts, CLOSE_USAGE)
            rec = record_real_close(
                db_path=db_path,
                ticker=ticker,
                sell_price=price,
                lots=lots,
                sell_fee_pct=cfg.sell_fee_pct,
            )
        except ValueError as exc:
            return False, str(exc)

        slip_line = _format_fill_reply(rec.slippage_vs_plan_pct, rec.planned_price)
        pnl_idr = rec.realized_pnl_idr if rec.realized_pnl_idr is not None else 0.0
        pnl_pct = rec.realized_pnl_pct if rec.realized_pnl_pct is not None else 0.0
        return (
            True,
            "\n".join(
                [
                    f"JUAL RIIL TERCATAT: {rec.ticker}",
                    f"- Harga: Rp {rec.fill_price:,.0f} x {rec.lots} lot (Fee Rp {rec.fee_idr:,.0f})",
                    f"- Realized P&L: Rp {pnl_idr:+,.0f} ({pnl_pct:+.2f}%)",
                    f"- {slip_line}",
                    f"- Sisa Posisi: {rec.remaining_lots} lot",
                ]
            ),
        )

    if cmd == "/portfolio":
        paper = compute_portfolio_snapshot(db_path, cfg)
        real = get_real_portfolio_summary(db_path)
        cb_status = get_circuit_breaker_status(db_path)
        return (
            True,
            format_portfolio_message(
                paper=paper,
                real=real,
                cb_status=cb_status,
                max_open_positions=cfg.max_open_positions,
            ),
        )

    if cmd == "/deepdive":
        if len(parts) != 2:
            return False, DEEPDIVE_USAGE
        norm = normalize_ticker(parts[1])
        if not norm or not norm.isalnum() or not (2 <= len(norm) <= 10):
            return False, DEEPDIVE_USAGE
        if deepdive_runner is not None:
            return True, deepdive_runner(norm)
        return (
            True,
            (
                f"Jalankan deepdive untuk {norm} lewat bot Telegram aktif atau CLI: "
                f"scripts/run_deepdive.py {norm}"
            ),
        )

    if cmd == "/approve":
        if len(parts) != 2:
            return False, APPROVE_USAGE
        try:
            rec = approve_playbook_version(
                db_path, parts[1], playbook_path=playbook_path
            )
        except (ValueError, PermissionError) as exc:
            return False, str(exc)
        return (
            True,
            (
                f"PLAYBOOK DISETUJUI & AKTIF: {rec.version_id}\n"
                f"- Ringkasan: {rec.diff_summary[:240]}"
            ),
        )

    if cmd == "/rollback":
        if len(parts) != 2:
            return False, ROLLBACK_USAGE
        try:
            rec = rollback_playbook_version(
                db_path, parts[1], playbook_path=playbook_path
            )
        except (ValueError, PermissionError) as exc:
            return False, str(exc)
        return (
            True,
            (
                f"PLAYBOOK ROLLBACK BERHASIL: {rec.version_id}\n"
                f"- STRATEGY_PLAYBOOK.md dikembalikan ke snapshot {rec.version_id}."
            ),
        )

    if cmd == "/stats":
        report = build_stats_report(db_path, cfg)
        return True, format_stats_report_message(report)

    if cmd == "/reset_cb":
        reset_circuit_breaker(db_path)
        return (
            True,
            (
                "Circuit Breaker direset ke ACTIVE. "
                "Sinyal BUY kembali diizinkan pasca evaluasi."
            ),
        )

    return (
        False,
        (
            "Perintah tidak dikenali. Gunakan /pause, /resume, /status, "
            "/fill, /close, /portfolio, /deepdive, /approve, /rollback, /stats, atau /reset_cb."
        ),
    )


def build_telegram_application(settings: Settings) -> Application:
    """Create python-telegram-bot Application wired to all control and execution commands."""
    app = ApplicationBuilder().token(settings.env.telegram_bot_token).build()

    async def _dispatch(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
        if update.effective_chat is None or update.message is None:
            return
        text = update.message.text or ""
        _ok, reply = handle_bot_command(
            command=text,
            chat_id=str(update.effective_chat.id),
            allowed_chat_id=settings.env.telegram_chat_id,
            db_path=settings.env.db_path,
            app_config=settings.app,
        )
        await update.message.reply_text(reply)

    async def _handle_deepdive(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
        if update.effective_chat is None or update.message is None:
            return
        chat_id = str(update.effective_chat.id)
        if not settings.env.telegram_chat_id or chat_id != str(settings.env.telegram_chat_id):
            await update.message.reply_text("Unauthorized chat.")
            return
        parts = (update.message.text or "").strip().split()
        if len(parts) != 2:
            await update.message.reply_text(DEEPDIVE_USAGE)
            return
        norm = normalize_ticker(parts[1])
        if not norm or not norm.isalnum() or not (2 <= len(norm) <= 10):
            await update.message.reply_text(DEEPDIVE_USAGE)
            return

        await update.message.reply_text(f"Memproses analisa deepdive {norm}...")
        try:
            res = await asyncio.to_thread(run_deepdive_for_ticker, norm, settings)
        except ValueError as exc:
            await update.message.reply_text(f"Gagal deepdive {norm}: {exc}")
            return
        except (OSError, RuntimeError, TimeoutError) as exc:
            await update.message.reply_text(f"Error deepdive {norm}: {exc}")
            return

        sent = await asyncio.to_thread(
            deliver_signal_to_telegram,
            bot_token=settings.env.telegram_bot_token,
            chat_id=chat_id,
            message=res.message_html,
            chart_path=res.chart_path,
            ticker=res.ticker,
            action=res.decision.action,
        )
        if not sent:
            await update.message.reply_text(res.message_html, parse_mode="HTML")

    for cmd_name in (
        "pause",
        "resume",
        "status",
        "fill",
        "close",
        "portfolio",
        "approve",
        "rollback",
        "stats",
        "reset_cb",
    ):
        app.add_handler(CommandHandler(cmd_name, _dispatch))
    app.add_handler(CommandHandler("deepdive", _handle_deepdive))

    return app
