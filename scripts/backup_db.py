"""CLI runner for weekly compressed SQLite backup & Telegram delivery (Bab 5)."""

import argparse
from pathlib import Path

from hermes_idx.config import load_settings
from hermes_idx.db.backup import restore_sqlite_backup, run_weekly_backup_and_deliver
from hermes_idx.db.database import init_db


def main() -> int:
    """Run SQLite WAL-safe compressed backup and optional Telegram delivery."""
    parser = argparse.ArgumentParser(
        description="Run Hermes-IDX weekly compressed SQLite backup."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Uji backup & restore lokal tanpa mengirim ke Telegram.",
    )
    parser.add_argument(
        "--keep-local",
        action="store_true",
        help="Simpan arsip .zip lokal setelah backup selesai.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Direktori tujuan arsip .zip (default: data/backups/).",
    )
    args = parser.parse_args()

    settings = load_settings()
    db_path = settings.env.db_path
    init_db(db_path)

    if args.dry_run:
        result = run_weekly_backup_and_deliver(
            db_path=db_path,
            output_dir=args.output_dir,
            dry_run=True,
            keep_local=True,
        )
        tmp_restore = result.zip_path.with_name(f".restore_{result.zip_path.stem}.db")
        restore_ok = False
        cleaned = result.cleaned_up
        try:
            restore_ok = restore_sqlite_backup(result.zip_path, tmp_restore)
        finally:
            tmp_restore.unlink(missing_ok=True)
            if not args.keep_local:
                result.zip_path.unlink(missing_ok=True)
                cleaned = True

        print(
            f"[BACKUP_DRY_RUN] db_bytes={result.db_size_bytes} "
            f"zip_bytes={result.zip_size_bytes} "
            f"integrity_ok={result.integrity_ok} restore_ok={restore_ok} "
            f"cleaned_up={cleaned}"
        )
        return 0 if (result.integrity_ok and restore_ok) else 1

    result = run_weekly_backup_and_deliver(
        db_path=db_path,
        bot_token=settings.env.telegram_bot_token,
        chat_id=settings.env.telegram_chat_id,
        output_dir=args.output_dir,
        dry_run=False,
        keep_local=args.keep_local,
    )
    tag = "[BACKUP_SENT]" if result.sent_to_telegram else "[BACKUP_LOCAL_ONLY]"
    print(
        f"{tag} file={result.zip_path.name} db_bytes={result.db_size_bytes} "
        f"zip_bytes={result.zip_size_bytes} integrity_ok={result.integrity_ok} "
        f"cleaned_up={result.cleaned_up}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
