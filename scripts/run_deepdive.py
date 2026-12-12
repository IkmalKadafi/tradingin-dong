"""CLI runner for on-demand single-stock deepdive (/deepdive <KODE>)."""

import argparse

from hermes_idx.bot.signal_formatter import deliver_signal_to_telegram
from hermes_idx.config import load_settings
from hermes_idx.pipelines.deepdive import run_deepdive_for_ticker


def main() -> int:
    """Run on-demand deepdive analysis for a single IDX ticker."""
    parser = argparse.ArgumentParser(
        description="Run Hermes-IDX on-demand single-stock deepdive."
    )
    parser.add_argument("ticker", help="Kode saham BEI (contoh: BBCA)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Cetak hasil tanpa mengirim ke Telegram.",
    )
    parser.add_argument(
        "--no-chart",
        action="store_true",
        help="Lewati pembuatan grafik PNG.",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Lewati panggilan Gemini Stage 2.",
    )
    args = parser.parse_args()

    settings = load_settings()
    try:
        res = run_deepdive_for_ticker(
            args.ticker,
            settings,
            dry_run=args.dry_run,
            skip_llm=args.skip_llm,
            no_chart=args.no_chart,
        )
    except ValueError as exc:
        print(f"[DEEPDIVE_ERROR] {exc}")
        return 1

    if args.dry_run:
        print(f"--- [DRY_RUN_DEEPDIVE] {res.ticker} ({res.decision.action}) ---")
        if res.chart_path is not None:
            print(f"[CHART_RENDERED] {res.chart_path}")
        print(res.message_html)
        return 0

    if settings.env.telegram_bot_token and settings.env.telegram_chat_id:
        ok = deliver_signal_to_telegram(
            bot_token=settings.env.telegram_bot_token,
            chat_id=settings.env.telegram_chat_id,
            message=res.message_html,
            chart_path=res.chart_path,
            ticker=res.ticker,
            action=res.decision.action,
        )
        if ok:
            print(f"[DEEPDIVE_SENT] {res.ticker} ({res.decision.action})")
        else:
            print(f"[DEEPDIVE_SEND_FAILED] {res.ticker} ({res.decision.action})")
    else:
        print(res.message_html)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
