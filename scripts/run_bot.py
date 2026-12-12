"""CLI runner for Hermes-IDX Telegram control bot."""

from hermes_idx.bot.telegram_bot import build_telegram_application
from hermes_idx.config import load_settings
from hermes_idx.db.database import init_db


def main() -> int:
    """Initialize DB and start Telegram long-polling bot."""
    settings = load_settings()
    init_db(settings.env.db_path)

    if not settings.env.telegram_bot_token or not settings.env.telegram_chat_id:
        print(
            "[ERROR] TELEGRAM_BOT_TOKEN dan TELEGRAM_CHAT_ID wajib diisi di .env "
            "sebelum menjalankan bot Telegram."
        )
        return 1

    app = build_telegram_application(settings)
    print(
        "Hermes-IDX Telegram bot listening "
        "(/pause, /resume, /status, /fill, /close, /portfolio, "
        "/deepdive, /approve, /rollback, /stats, /reset_cb)..."
    )
    app.run_polling()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
