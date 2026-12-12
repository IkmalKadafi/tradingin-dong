"""WAL-safe online SQLite backup, zip compression, restore verify, and Telegram delivery."""

import html
import shutil
import sqlite3
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
from pydantic import BaseModel

WIB = ZoneInfo("Asia/Jakarta")


class BackupResult(BaseModel):
    """Metadata and delivery status of a compressed SQLite backup run."""

    zip_path: Path
    source_db: Path
    db_size_bytes: int
    zip_size_bytes: int
    integrity_ok: bool
    created_at_wib: str
    sent_to_telegram: bool = False
    cleaned_up: bool = False


def create_compressed_sqlite_backup(
    db_path: Path,
    output_dir: Path | None = None,
    now_wib: datetime | None = None,
) -> BackupResult:
    """Create a WAL-consistent SQLite snapshot via sqlite3.backup(), verify, and zip it."""
    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")

    dt = now_wib or datetime.now(WIB)
    stamp = dt.strftime("%Y%m%d_%H%M%S")
    target_dir = output_dir or (db_path.parent / "backups")
    target_dir.mkdir(parents=True, exist_ok=True)

    snapshot_path = target_dir / f".tmp_{db_path.stem}_{stamp}.db"
    zip_path = target_dir / f"hermes_idx_backup_{stamp}.zip"

    src_conn = sqlite3.connect(db_path)
    dst_conn = sqlite3.connect(snapshot_path)
    try:
        src_conn.execute("PRAGMA busy_timeout=5000;")
        src_conn.backup(dst_conn)
        row = dst_conn.execute("PRAGMA integrity_check;").fetchone()
        integrity_ok = bool(row and str(row[0]).lower() == "ok")
    finally:
        dst_conn.close()
        src_conn.close()

    try:
        db_size_bytes = snapshot_path.stat().st_size
        with zipfile.ZipFile(
            zip_path,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=9,
        ) as zf:
            zf.write(snapshot_path, arcname=db_path.name)
    finally:
        snapshot_path.unlink(missing_ok=True)

    return BackupResult(
        zip_path=zip_path,
        source_db=db_path,
        db_size_bytes=db_size_bytes,
        zip_size_bytes=zip_path.stat().st_size,
        integrity_ok=integrity_ok,
        created_at_wib=dt.strftime("%Y-%m-%d %H:%M WIB"),
    )


def restore_sqlite_backup(zip_path: Path, restore_db_path: Path) -> bool:
    """Extract a .db file from a backup zip archive and verify PRAGMA integrity_check."""
    with zipfile.ZipFile(zip_path, mode="r") as zf:
        db_members = [
            info
            for info in zf.infolist()
            if not info.is_dir()
            and info.filename.endswith(".db")
            and ".." not in Path(info.filename).parts
            and not Path(info.filename).is_absolute()
        ]
        if not db_members:
            raise ValueError("Arsip backup tidak berisi file .db")

        restore_db_path.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(db_members[0], mode="r") as src, restore_db_path.open("wb") as dst:
            shutil.copyfileobj(src, dst)

    conn = sqlite3.connect(restore_db_path)
    try:
        row = conn.execute("PRAGMA integrity_check;").fetchone()
        return bool(row and str(row[0]).lower() == "ok")
    finally:
        conn.close()


def send_telegram_document(
    bot_token: str,
    chat_id: str,
    document_path: Path,
    caption: str = "",
    parse_mode: str | None = "HTML",
    timeout: float = 30.0,
    transport: httpx.BaseTransport | None = None,
) -> bool:
    """Send a local file (e.g. .zip backup) via Telegram Bot API sendDocument."""
    if not bot_token or not chat_id or not document_path.is_file():
        return False

    url = f"https://api.telegram.org/bot{bot_token}/sendDocument"
    data: dict[str, str] = {"chat_id": chat_id}
    if caption:
        data["caption"] = caption
    if parse_mode is not None:
        data["parse_mode"] = parse_mode

    try:
        with document_path.open("rb") as doc_file:
            files = {
                "document": (document_path.name, doc_file, "application/zip"),
            }
            with httpx.Client(timeout=timeout, transport=transport) as client:
                response = client.post(url, data=data, files=files)
        return response.status_code == 200
    except httpx.HTTPError:
        return False


def run_weekly_backup_and_deliver(
    db_path: Path,
    *,
    bot_token: str = "",
    chat_id: str = "",
    output_dir: Path | None = None,
    dry_run: bool = False,
    keep_local: bool = False,
    now_wib: datetime | None = None,
    transport: httpx.BaseTransport | None = None,
) -> BackupResult:
    """Create compressed SQLite backup, send to Telegram if live, and clean up safely."""
    result = create_compressed_sqlite_backup(
        db_path,
        output_dir=output_dir,
        now_wib=now_wib,
    )
    if not result.integrity_ok:
        raise RuntimeError("SQLite backup failed PRAGMA integrity_check.")

    sent = False
    if not dry_run and bot_token and chat_id:
        esc = html.escape
        caption = "\n".join(
            [
                "💾 <b>HERMES-IDX WEEKLY DB BACKUP</b>",
                f"🕒 {esc(result.created_at_wib)}",
                f"• File: <code>{esc(result.zip_path.name)}</code>",
                (
                    f"• Ukuran: {result.db_size_bytes / 1024:.1f} KB → "
                    f"<b>{result.zip_size_bytes / 1024:.1f} KB</b> (.zip)"
                ),
                "• Integrity Check: <b>OK</b>",
            ]
        )
        sent = send_telegram_document(
            bot_token=bot_token,
            chat_id=chat_id,
            document_path=result.zip_path,
            caption=caption,
            parse_mode="HTML",
            transport=transport,
        )

    cleaned = False
    if not keep_local and (dry_run or sent):
        result.zip_path.unlink(missing_ok=True)
        cleaned = True

    return result.model_copy(update={"sent_to_telegram": sent, "cleaned_up": cleaned})
