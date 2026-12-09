"""CLI runner for Daily Heartbeat (08.20 WIB on active IDX trading days)."""

import argparse
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from hermes_idx.bot.heartbeat import (
    collect_heartbeat_report,
    format_heartbeat_message,
    send_telegram_message,
    send_telegram_photo,
)
from hermes_idx.config import load_settings
from hermes_idx.market.holidays import is_idx_trading_day
from hermes_idx.market.ihsg_chart import render_ihsg_chart_subprocess

WIB = ZoneInfo("Asia/Jakarta")
DEFAULT_CHART_PATH = Path("data/charts/ihsg_heartbeat.png")


def main() -> int:
    """Collect, render chart, and deliver Daily Heartbeat to Telegram."""
    parser = argparse.ArgumentParser(description="Run Hermes-IDX Daily Heartbeat.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print formatted Heartbeat without sending to Telegram.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Run even if today is not an active IDX trading day.",
    )
    parser.add_argument(
        "--no-chart",
        action="store_true",
        help="Skip rendering the ^JKSE candlestick PNG chart.",
    )
    args = parser.parse_args()

    now_wib = datetime.now(WIB)
    if not args.force and not is_idx_trading_day(now_wib):
        print(f"[SKIPPED_NON_TRADING_DAY] {now_wib.strftime('%Y-%m-%d')}")
        return 0

    settings = load_settings()
    report = collect_heartbeat_report(settings, now_wib=now_wib)
    message = format_heartbeat_message(report)

    chart_path: Path | None = None
    if not args.no_chart:
        chart_path = render_ihsg_chart_subprocess(
            output_path=DEFAULT_CHART_PATH,
            regime=report.ihsg_regime,
            close=report.ihsg_close,
            change_pct=report.ihsg_change_pct,
            sentiment_score=report.ihsg_sentiment_score,
            action_stance=report.ihsg_action_stance,
        )

    if args.dry_run:
        print("[DRY_RUN_HEARTBEAT]")
        if chart_path is not None:
            print(f"[CHART_RENDERED] {chart_path}")
        print(message)
        return 0

    token = settings.env.telegram_bot_token
    chat_id = settings.env.telegram_chat_id
    if not token or not chat_id:
        print("[SKIPPED_NO_TELEGRAM_CONFIG]")
        print(message)
        return 0

    if chart_path is not None:
        if len(message) <= 1024:
            ok = send_telegram_photo(
                bot_token=token,
                chat_id=chat_id,
                photo_path=chart_path,
                caption=message,
                parse_mode="HTML",
            )
        else:
            short_caption = (
                f"📊 <b>IHSG (^JKSE) — {report.ihsg_regime}</b>\n"
                f"🕒 {report.timestamp_wib}"
            )
            photo_ok = send_telegram_photo(
                bot_token=token,
                chat_id=chat_id,
                photo_path=chart_path,
                caption=short_caption,
                parse_mode="HTML",
            )
            msg_ok = send_telegram_message(
                bot_token=token,
                chat_id=chat_id,
                text=message,
                parse_mode="HTML",
            )
            ok = photo_ok and msg_ok
    else:
        ok = send_telegram_message(
            bot_token=token,
            chat_id=chat_id,
            text=message,
            parse_mode="HTML",
        )

    if ok:
        print("[HEARTBEAT_SENT]")
        return 0

    print("[HEARTBEAT_SEND_FAILED]")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
