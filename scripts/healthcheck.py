"""Lightweight runtime healthcheck for VPS 1 GB RAM + SQLite WAL + CORE_RULES."""

import argparse
import os
import sqlite3
from pathlib import Path

import psutil
from pydantic import BaseModel, Field

from hermes_idx.config import load_settings
from hermes_idx.db.database import init_db


class HealthcheckReport(BaseModel):
    """Health and memory footprint telemetry for Hermes-IDX."""

    ok: bool
    process_rss_mb: float
    max_rss_mb: float
    rss_within_budget: bool
    ram_used_mb: int
    ram_total_mb: int
    ram_percent: float
    swap_used_mb: int
    swap_total_mb: int
    sqlite_journal_mode: str
    sqlite_integrity_ok: bool
    required_files_ok: bool
    missing_files: list[str] = Field(default_factory=list)
    missing_env_keys: list[str] = Field(default_factory=list)


def run_healthcheck(
    *,
    db_path: Path,
    root_dir: Path = Path("."),
    max_rss_mb: float = 512.0,
    env_values: dict[str, str] | None = None,
    require_env_keys: bool = False,
) -> HealthcheckReport:
    """Inspect process RSS, RAM/Swap, SQLite WAL/integrity, and core files."""
    init_db(db_path)

    proc = psutil.Process(os.getpid())
    process_rss_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
    rss_within_budget = process_rss_mb <= max_rss_mb

    vm = psutil.virtual_memory()
    sm = psutil.swap_memory()

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA busy_timeout=5000;")
        jm_row = conn.execute("PRAGMA journal_mode;").fetchone()
        journal_mode = str(jm_row[0]).lower() if jm_row else "unknown"
        ic_row = conn.execute("PRAGMA integrity_check;").fetchone()
        integrity_ok = bool(ic_row and str(ic_row[0]).lower() == "ok")
    finally:
        conn.close()

    required = ["CORE_RULES.md", "STRATEGY_PLAYBOOK.md", "config/config.json"]
    missing_files = [
        rel for rel in required if not (root_dir / rel).is_file()
    ]
    required_files_ok = len(missing_files) == 0

    missing_env_keys: list[str] = []
    if env_values is not None:
        missing_env_keys = [
            key for key, val in env_values.items() if not str(val or "").strip()
        ]

    env_ok = (len(missing_env_keys) == 0) if require_env_keys else True
    ok = (
        rss_within_budget
        and journal_mode == "wal"
        and integrity_ok
        and required_files_ok
        and env_ok
    )

    return HealthcheckReport(
        ok=ok,
        process_rss_mb=process_rss_mb,
        max_rss_mb=max_rss_mb,
        rss_within_budget=rss_within_budget,
        ram_used_mb=int(vm.used / (1024 * 1024)),
        ram_total_mb=int(vm.total / (1024 * 1024)),
        ram_percent=round(float(vm.percent), 1),
        swap_used_mb=int(sm.used / (1024 * 1024)),
        swap_total_mb=int(sm.total / (1024 * 1024)),
        sqlite_journal_mode=journal_mode,
        sqlite_integrity_ok=integrity_ok,
        required_files_ok=required_files_ok,
        missing_files=missing_files,
        missing_env_keys=missing_env_keys,
    )


def main() -> int:
    """CLI entrypoint checking VPS health, memory footprint, and SQLite WAL."""
    parser = argparse.ArgumentParser(description="Run Hermes-IDX healthcheck.")
    parser.add_argument("--json", action="store_true", help="Output JSON.")
    parser.add_argument(
        "--max-rss-mb",
        type=float,
        default=512.0,
        help="Batas maksimal RSS process dalam MB (default: 512).",
    )
    parser.add_argument(
        "--strict-env",
        action="store_true",
        help="Gagal jika ada key wajib di .env yang belum diisi.",
    )
    args = parser.parse_args()

    settings = load_settings()
    env_map = {
        "IDX_EDGE_API_KEY": settings.env.idx_edge_api_key,
        "ZAPI_API_KEY": settings.env.zapi_api_key,
        "GEMINI_API_KEY": settings.env.gemini_api_key,
        "TELEGRAM_BOT_TOKEN": settings.env.telegram_bot_token,
        "TELEGRAM_CHAT_ID": settings.env.telegram_chat_id,
    }
    report = run_healthcheck(
        db_path=settings.env.db_path,
        max_rss_mb=args.max_rss_mb,
        env_values=env_map,
        require_env_keys=args.strict_env,
    )

    if args.json:
        print(report.model_dump_json(indent=2))
    else:
        tag = "[HEALTHCHECK_OK]" if report.ok else "[HEALTHCHECK_FAILED]"
        print(
            f"{tag} rss={report.process_rss_mb}/{report.max_rss_mb:.0f} MB | "
            f"ram={report.ram_used_mb}/{report.ram_total_mb} MB ({report.ram_percent:.1f}%) | "
            f"swap={report.swap_used_mb}/{report.swap_total_mb} MB | "
            f"sqlite={report.sqlite_journal_mode}/integrity={report.sqlite_integrity_ok} | "
            f"missing_files={len(report.missing_files)} | "
            f"missing_env={len(report.missing_env_keys)}"
        )

    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
