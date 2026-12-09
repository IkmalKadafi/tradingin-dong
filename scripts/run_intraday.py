"""CLI runner for FR-02 Intraday Trigger Scan (09.15-15.45 WIB) with 24h cooldown."""

import argparse
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from hermes_idx.bot.signal_formatter import deliver_signal_to_telegram
from hermes_idx.clients.idx_edge import IdxEdgeClient
from hermes_idx.config import load_settings
from hermes_idx.db.database import init_db
from hermes_idx.market.stock_chart import render_stock_chart_subprocess
from hermes_idx.pipelines.intraday_scan import run_intraday_trigger_scan
from hermes_idx.reasoning.confluence import is_in_cooldown, record_signal_cooldown

WIB = ZoneInfo("Asia/Jakarta")


def main() -> int:
    """Monitor persisted EOD watchlist intraday without calling broker-flow endpoints."""
    parser = argparse.ArgumentParser(description="Run Hermes-IDX Intraday Trigger Scan.")
    parser.add_argument("--dry-run", action="store_true", help="Print triggers without Telegram send.")
    parser.add_argument("--force", action="store_true", help="Run even on holidays or when paused.")
    parser.add_argument("--no-chart", action="store_true", help="Skip rendering trigger PNG charts.")
    args = parser.parse_args()

    settings = load_settings()
    db_path = settings.env.db_path
    init_db(db_path)

    if not settings.env.idx_edge_api_key:
        print("[INTRADAY_SKIPPED] IDX_EDGE_API_KEY belum diisi di .env")
        return 0

    idx_client = IdxEdgeClient(
        api_key=settings.env.idx_edge_api_key,
        db_path=db_path,
        base_url=settings.app.idx_edge_base_url,
        daily_quota=settings.app.idx_edge_daily_quota,
    )

    now_wib = datetime.now(WIB)
    scan_res = run_intraday_trigger_scan(
        db_path=db_path,
        idx_client=idx_client,
        now_wib=now_wib,
        force=args.force,
    )
    if scan_res.skipped:
        print(f"[INTRADAY_SKIPPED] {scan_res.skip_reason}")
        return 0

    if not scan_res.triggers:
        print(f"[NO_INTRADAY_TRIGGERS] watchlist_count={scan_res.watchlist_count}")
        return 0

    for trig in scan_res.triggers:
        if is_in_cooldown(db_path, trig.ticker, now_wib=now_wib):
            print(f"[INTRADAY_COOLDOWN_SKIPPED] {trig.ticker}")
            continue

        rr_ratio = round(
            (trig.suggested_tp1 - trig.suggested_entry)
            / max(1, trig.suggested_entry - trig.suggested_sl),
            2,
        )
        chart_path = (
            None
            if args.no_chart
            else render_stock_chart_subprocess(
                output_path=Path(f"data/charts/{trig.ticker}_intraday.png"),
                ticker=trig.ticker,
                action="BUY",
                entry_price=trig.suggested_entry,
                tp1=trig.suggested_tp1,
                sl=trig.suggested_sl,
                rr_ratio=rr_ratio,
            )
        )
        msg = (
            f"⚡ <b>INTRADAY TRIGGER: {trig.ticker}.JK</b> ({trig.trigger_type})\n"
            f"🕒 {now_wib.strftime('%Y-%m-%d %H:%M WIB')} | Vol: <b>{trig.volume_ratio:.2f}x</b>\n"
            f"• Harga: <code>Rp {trig.last_price:,.0f}</code>\n"
            f"• Entry: <code>Rp {trig.suggested_entry:,}</code> | "
            f"TP1: <code>Rp {trig.suggested_tp1:,}</code> | "
            f"SL: <code>Rp {trig.suggested_sl:,}</code> (R:R 1:{rr_ratio:.2f})"
        )
        if args.dry_run:
            print(f"[DRY_RUN_TRIGGER] {trig.ticker} chart={chart_path}")
            print(msg)
        elif settings.env.telegram_bot_token and settings.env.telegram_chat_id:
            ok = deliver_signal_to_telegram(
                bot_token=settings.env.telegram_bot_token,
                chat_id=settings.env.telegram_chat_id,
                message=msg,
                chart_path=chart_path,
                ticker=trig.ticker,
                action=trig.trigger_type,
            )
            if ok:
                record_signal_cooldown(
                    db_path,
                    trig.ticker,
                    signal_type="INTRADAY_TRIGGER",
                    now_wib=now_wib,
                )
                print(f"[INTRADAY_TRIGGER_SENT] {trig.ticker}")
            else:
                print(f"[INTRADAY_TRIGGER_FAILED] {trig.ticker}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
