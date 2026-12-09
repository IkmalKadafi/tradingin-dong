"""IDX exchange holiday calendar and active trading day gate (WIB)."""

import json
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

WIB = ZoneInfo("Asia/Jakarta")
DEFAULT_HOLIDAYS_PATH = Path("config/idx_holidays.json")


def load_idx_holidays(
    holidays_path: Path = DEFAULT_HOLIDAYS_PATH,
) -> dict[date, str]:
    """Load IDX exchange holidays from JSON into a {date: name} mapping."""
    if not holidays_path.is_file():
        raise FileNotFoundError(f"Holiday calendar not found: {holidays_path}")

    raw = json.loads(holidays_path.read_text(encoding="utf-8"))
    entries = raw.get("holidays", [])
    result: dict[date, str] = {}
    for item in entries:
        if isinstance(item, str):
            result[date.fromisoformat(item)] = "IDX Holiday"
        elif isinstance(item, dict) and "date" in item:
            result[date.fromisoformat(str(item["date"]))] = str(
                item.get("name", "IDX Holiday")
            )
    return result


def _resolve_wib_date(target: date | datetime | None) -> date:
    if target is None:
        return datetime.now(WIB).date()
    if isinstance(target, datetime):
        if target.tzinfo is not None:
            return target.astimezone(WIB).date()
        return target.date()
    return target


def get_holiday_name(
    target: date,
    holidays_path: Path = DEFAULT_HOLIDAYS_PATH,
) -> str | None:
    """Return the holiday name if target is an IDX holiday, else None."""
    holidays = load_idx_holidays(holidays_path)
    return holidays.get(target)


def is_idx_trading_day(
    target: date | datetime | None = None,
    holidays_path: Path = DEFAULT_HOLIDAYS_PATH,
) -> bool:
    """Return True if target date (WIB) is a weekday and not an IDX holiday."""
    target_date = _resolve_wib_date(target)
    if target_date.weekday() >= 5:
        return False
    holidays = load_idx_holidays(holidays_path)
    return target_date not in holidays
