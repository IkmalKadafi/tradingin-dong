"""CLI cron runner for daily paper trading Triple-Barrier evaluation & Circuit Breaker."""

import argparse
from datetime import datetime
from zoneinfo import ZoneInfo

from hermes_idx.bot.heartbeat import send_telegram_message
from hermes_idx.clients.idx_edge import IdxEdgeClient
from hermes_idx.config import load_settings
from hermes_idx.db.database import init_db
from hermes_idx.paper.updater import run_daily_paper_update

WIB = ZoneInfo("Asia/Jakarta")


def main() -> int:
    """Evaluate open paper positions, shadow vetoes, and Circuit Breaker status."""
    parser = argparse.ArgumentParser(
        description="Run Hermes-IDX daily paper trading Triple-Barrier update."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulasikan evaluasi tanpa mengubah DB asli atau mengirim Telegram.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Jalankan meskipun bukan hari bursa BEI.",
    )
    parser.add_argument(
        "--max-holding-days",
        type=int,
        default=10,
        help="Batas hari pegang maksimal sebelum TIME_EXPIRED (default: 10).",
    )
    args = parser.parse_args()

    settings = load_settings()
    db_path = settings.env.db_path
    init_db(db_path)

    idx_client = (
        IdxEdgeClient(
            api_key=settings.env.idx_edge_api_key,
            db_path=db_path,
            base_url=settings.app.idx_edge_base_url,
            daily_quota=settings.app.idx_edge_daily_quota,
        )
        if settings.env.idx_edge_api_key
        else None
    )

    res = run_daily_paper_update(
        db_path=db_path,
        app_config=settings.app,
        idx_client=idx_client,
        now_wib=datetime.now(WIB),
        max_holding_days=args.max_holding_days,
        force=args.force,
        dry_run=args.dry_run,
    )
    if res.skipped:
        print(f"[PAPER_UPDATE_SKIPPED] {res.skip_reason}")
        return 0

    cb = res.circuit_breaker
    cb_status = cb.status if cb is not None else "UNKNOWN"
    cb_triggered = cb.triggered_now if cb is not None else False
    tag = "[PAPER_UPDATE_DRY_RUN]" if args.dry_run else "[PAPER_UPDATE_DONE]"
    print(
        f"{tag} checked={len(res.tickers_checked)} closed={len(res.closed_positions)} "
        f"vetoes_labeled={res.shadow_vetoes_labeled} cb_status={cb_status} "
        f"cb_triggered_now={cb_triggered}"
    )

    if res.alert_html:
        if args.dry_run:
            print("--- [DRY_RUN_CB_ALERT] ---")
            print(res.alert_html)
        elif settings.env.telegram_bot_token and settings.env.telegram_chat_id:
            ok_alert = send_telegram_message(
                bot_token=settings.env.telegram_bot_token,
                chat_id=settings.env.telegram_chat_id,
                text=res.alert_html,
                parse_mode="HTML",
            )
            print(f"[CB_ALERT_SENT] ok={ok_alert}")

    if res.summary_html:
        if args.dry_run:
            print("--- [DRY_RUN_PAPER_SUMMARY] ---")
            print(res.summary_html)
        elif (
            res.closed_positions
            and settings.env.telegram_bot_token
            and settings.env.telegram_chat_id
        ):
            ok_sum = send_telegram_message(
                bot_token=settings.env.telegram_bot_token,
                chat_id=settings.env.telegram_chat_id,
                text=res.summary_html,
                parse_mode="HTML",
            )
            print(f"[PAPER_SUMMARY_SENT] ok={ok_sum}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
