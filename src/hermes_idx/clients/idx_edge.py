"""IDX Edge PRO (stock.arjum.com) client with daily quota tracking and SQLite caching."""

from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from hermes_idx.clients.base import (
    WIB,
    ApiResponse,
    build_cache_key,
    classify_http_error,
    parse_json_strict,
    parse_response_payload,
    read_cache,
    write_cache,
)
from hermes_idx.db.database import db_session, get_state, set_state


def _quota_state_key(now_wib: datetime | None = None) -> str:
    dt = now_wib or datetime.now(WIB)
    return f"idx_edge_calls_{dt.strftime('%Y-%m-%d')}"


def get_idx_edge_daily_usage(
    db_path: Path,
    now_wib: datetime | None = None,
) -> int:
    """Return the number of IDX Edge API calls recorded today (WIB)."""
    key = _quota_state_key(now_wib)
    with db_session(db_path) as conn:
        raw = get_state(conn, key, default="0") or "0"
    return int(raw)


def get_idx_edge_remaining_quota(
    db_path: Path,
    daily_quota: int = 1000,
    now_wib: datetime | None = None,
) -> int:
    """Return remaining IDX Edge daily API calls."""
    used = get_idx_edge_daily_usage(db_path, now_wib=now_wib)
    return max(0, daily_quota - used)


class IdxEdgeClient:
    """HTTP client wrapper for IDX Edge PRO (stock.arjum.com)."""

    def __init__(
        self,
        api_key: str,
        db_path: Path,
        base_url: str = "https://stock.arjum.com",
        daily_quota: int = 1000,
        timeout: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.api_key = api_key
        self.db_path = db_path
        self.base_url = base_url.rstrip("/")
        self.daily_quota = daily_quota
        self.timeout = timeout
        self.transport = transport

    def _increment_daily_usage(self) -> None:
        key = _quota_state_key()
        with db_session(self.db_path) as conn:
            current = int(get_state(conn, key, default="0") or "0")
            set_state(conn, key, str(current + 1))

    def get(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
        cache_ttl_seconds: int = 0,
    ) -> ApiResponse:
        """Perform a GET request against IDX Edge with caching and quota tracking."""
        normalized_endpoint = endpoint if endpoint.startswith("/") else f"/{endpoint}"
        cache_key = build_cache_key("idx_edge", normalized_endpoint, params)

        if cache_ttl_seconds > 0:
            with db_session(self.db_path) as conn:
                cached = read_cache(conn, cache_key)
            if cached is not None:
                return ApiResponse(ok=True, status_code=200, data=cached, cache_hit=True)

        headers = {
            "X-API-Key": self.api_key,
            "Accept": "application/json",
        }
        try:
            with httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout,
                transport=self.transport,
            ) as client:
                response = client.get(normalized_endpoint, params=params, headers=headers)
        except httpx.HTTPError as exc:
            return ApiResponse(
                ok=False,
                status_code=0,
                error_code="NETWORK_ERROR",
                error_message=str(exc),
            )

        self._increment_daily_usage()

        if response.status_code == 200:
            is_json, payload = parse_json_strict(response)
            if not is_json:
                return ApiResponse(
                    ok=False,
                    status_code=response.status_code,
                    fallback_mode=True,
                    error_code="INVALID_NON_JSON_RESPONSE",
                    error_message="IDX Edge returned non-JSON/HTML response",
                )
            if cache_ttl_seconds > 0:
                with db_session(self.db_path) as conn:
                    write_cache(conn, cache_key, "idx_edge", payload, cache_ttl_seconds)
            return ApiResponse(ok=True, status_code=200, data=payload)

        payload = parse_response_payload(response)

        alert_needed, error_code = classify_http_error(response.status_code)
        return ApiResponse(
            ok=False,
            status_code=response.status_code,
            data=payload,
            alert_needed=alert_needed,
            error_code=error_code,
            error_message=f"IDX Edge returned HTTP {response.status_code}",
        )
