"""Shared HTTP client response models, SQLite cache helpers, and error classification."""

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import httpx
from pydantic import BaseModel

WIB = ZoneInfo("Asia/Jakarta")


class ApiResponse(BaseModel):
    """Normalized response envelope for external API clients."""

    ok: bool
    status_code: int
    data: Any = None
    cache_hit: bool = False
    fallback_mode: bool = False
    alert_needed: bool = False
    error_code: str | None = None
    error_message: str | None = None
    zap_cost: int = 0


def build_cache_key(
    source: str,
    endpoint: str,
    params: dict[str, Any] | None = None,
) -> str:
    """Create a deterministic cache key from source, endpoint, and sorted params."""
    normalized = endpoint if endpoint.startswith("/") else f"/{endpoint}"
    if not params:
        return f"{source}:{normalized}"
    query = urlencode(sorted((str(k), str(v)) for k, v in params.items()))
    return f"{source}:{normalized}?{query}"


def read_cache(
    conn: sqlite3.Connection,
    cache_key: str,
    now_utc: datetime | None = None,
) -> Any | None:
    """Return cached JSON payload if present and unexpired, else None."""
    now = now_utc or datetime.now(UTC)
    row = conn.execute(
        """
        SELECT payload_json
        FROM data_cache
        WHERE cache_key = ? AND expires_at > ?
        """,
        (cache_key, now.isoformat()),
    ).fetchone()
    if row is None:
        return None
    return json.loads(str(row["payload_json"]))


def write_cache(
    conn: sqlite3.Connection,
    cache_key: str,
    source: str,
    payload: Any,
    ttl_seconds: int,
    now_utc: datetime | None = None,
) -> None:
    """Upsert a JSON-serializable payload into data_cache with UTC TTL."""
    now = now_utc or datetime.now(UTC)
    expires = now + timedelta(seconds=ttl_seconds)
    conn.execute(
        """
        INSERT INTO data_cache (cache_key, source, payload_json, updated_at, expires_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(cache_key) DO UPDATE SET
            source = excluded.source,
            payload_json = excluded.payload_json,
            updated_at = excluded.updated_at,
            expires_at = excluded.expires_at
        """,
        (cache_key, source, json.dumps(payload), now.isoformat(), expires.isoformat()),
    )


def classify_http_error(status_code: int) -> tuple[bool, str]:
    """Classify HTTP error status into (alert_needed, error_code)."""
    if status_code in (401, 403):
        return True, "AUTH_ERROR"
    if status_code == 429:
        return True, "RATE_LIMITED"
    return False, f"HTTP_{status_code}"


def parse_response_payload(response: httpx.Response) -> Any:
    """Parse response body as JSON, falling back to plain text if non-JSON."""
    try:
        return response.json()
    except ValueError:
        return response.text


def parse_json_strict(response: httpx.Response) -> tuple[bool, Any]:
    """Parse JSON strictly, rejecting HTML or non-JSON responses even on HTTP 200."""
    content_type = response.headers.get("content-type", "").lower()
    if "text/html" in content_type or "application/xhtml" in content_type:
        return False, None
    text = response.text.lstrip()
    if text.lower().startswith(("<!doctype html", "<html")):
        return False, None
    try:
        return True, response.json()
    except ValueError:
        return False, None
