"""CLI runner for Bab 6 Statistical KPI, Accountability & Shadow Veto Audit Report."""

import argparse
import json

from hermes_idx.bot.heartbeat import send_telegram_message
from hermes_idx.config import load_settings
from hermes_idx.db.database import init_db
from hermes_idx.learning.stats_report import (
    build_stats_report,
    format_stats_report_message,
)
from hermes_idx.learning.veto_audit import (
    build_veto_audit_report,
    format_veto_audit_message,
)


def main() -> int:
    """Build and print (or send to Telegram) the Bab 6 KPI and veto audit report."""
    parser = argparse.ArgumentParser(
        description="Generate Hermes-IDX Statistical KPI & Accountability Report."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Cetak laporan lokal tanpa mengirim ke Telegram.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Cetak output terstruktur dalam format JSON.",
    )
    parser.add_argument(
        "--send-telegram",
        action="store_true",
        help="Kirim ringkasan laporan ke Telegram chat terdaftar.",
    )
    parser.add_argument(
        "--veto-audit",
        action="store_true",
        help="Sertakan audit efektivitas shadow_veto_log (FR-09).",
    )
    args = parser.parse_args()

    settings = load_settings()
    init_db(settings.env.db_path)
    report = build_stats_report(settings.env.db_path, settings.app)
    veto_report = (
        build_veto_audit_report(settings.env.db_path) if args.veto_audit else None
    )

    text_output = format_stats_report_message(report)
    if veto_report is not None:
        text_output = f"{text_output}\n\n{format_veto_audit_message(veto_report)}"

    if args.json:
        if veto_report is not None:
            print(
                json.dumps(
                    {
                        "stats": report.model_dump(),
                        "veto_audit": veto_report.model_dump(),
                    },
                    indent=2,
                )
            )
        else:
            print(report.model_dump_json(indent=2))
    else:
        print(text_output)

    if args.send_telegram and not args.dry_run:
        ok = send_telegram_message(
            bot_token=settings.env.telegram_bot_token,
            chat_id=settings.env.telegram_chat_id,
            text=text_output,
            parse_mode=None,
        )
        print(f"[STATS_SENT] ok={ok}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
