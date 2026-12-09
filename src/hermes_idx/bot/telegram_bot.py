"""Telegram control bot (/pause, /resume, /status) with SQLite persistent state."""

from pathlib import Path

from telegram import Update
from telegram.ext import Application, ApplicationBuilder, CommandHandler, ContextTypes

from hermes_idx.config import Settings
from hermes_idx.db.database import db_session, get_state, set_state

MANUAL_PAUSE_KEY = "manual_paused"
CIRCUIT_BREAKER_KEY = "circuit_breaker_status"


def set_manual_pause(db_path: Path, paused: bool) -> None:
    """Persist manual pause state ('true' or 'false') into system_state."""
    with db_session(db_path) as conn:
        set_state(conn, MANUAL_PAUSE_KEY, "true" if paused else "false")


def is_manual_paused(db_path: Path) -> bool:
    """Return True if the bot is manually paused via /pause."""
    with db_session(db_path) as conn:
        val = get_state(conn, MANUAL_PAUSE_KEY, default="false")
    return val == "true"


def get_circuit_breaker_status(db_path: Path) -> str:
    """Return current Circuit Breaker status from system_state (default ACTIVE)."""
    with db_session(db_path) as conn:
        return get_state(conn, CIRCUIT_BREAKER_KEY, default="ACTIVE") or "ACTIVE"


def handle_bot_command(
    command: str,
    chat_id: str,
    allowed_chat_id: str,
    db_path: Path,
) -> tuple[bool, str]:
    """Process /pause, /resume, or /status strictly from the authorized chat_id."""
    if not allowed_chat_id or str(chat_id) != str(allowed_chat_id):
        return False, "Unauthorized chat."

    cmd = command.strip().split()[0].lower() if command.strip() else ""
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

    return False, "Perintah tidak dikenali. Gunakan /pause, /resume, atau /status."


def build_telegram_application(settings: Settings) -> Application:
    """Create python-telegram-bot Application wired to /pause, /resume, and /status."""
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
        )
        await update.message.reply_text(reply)

    for cmd_name in ("pause", "resume", "status"):
        app.add_handler(CommandHandler(cmd_name, _dispatch))

    return app
