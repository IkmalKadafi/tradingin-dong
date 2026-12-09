"""Zapi (zapi.ink) client with Zap Budget Governor, Cost Guard, and SQLite audit log."""

from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel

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
from hermes_idx.db.database import db_session

SourceGroup = Literal["IDX", "PLUANG", "STOCKBIT"]


class ZapiUsageSummary(BaseModel):
    """Daily and monthly Zap usage totals against configured caps."""

    daily_used: int
    daily_remaining: int
    monthly_used: int
    monthly_remaining: int


def get_zapi_usage_summary(
    db_path: Path,
    daily_cap: int = 25,
    monthly_quota: int = 600,
    now_wib: datetime | None = None,
) -> ZapiUsageSummary:
    """Compute today's and this month's Zap usage in WIB from zap_usage_log."""
    dt = now_wib or datetime.now(WIB)
    day_prefix = f"{dt.strftime('%Y-%m-%d')}%"
    month_prefix = f"{dt.strftime('%Y-%m')}%"

    with db_session(db_path) as conn:
        daily_row = conn.execute(
            "SELECT COALESCE(SUM(zap_cost), 0) AS total FROM zap_usage_log WHERE called_at LIKE ?",
            (day_prefix,),
        ).fetchone()
        monthly_row = conn.execute(
            "SELECT COALESCE(SUM(zap_cost), 0) AS total FROM zap_usage_log WHERE called_at LIKE ?",
            (month_prefix,),
        ).fetchone()

    daily_used = int(daily_row["total"]) if daily_row else 0
    monthly_used = int(monthly_row["total"]) if monthly_row else 0
    return ZapiUsageSummary(
        daily_used=daily_used,
        daily_remaining=max(0, daily_cap - daily_used),
        monthly_used=monthly_used,
        monthly_remaining=max(0, monthly_quota - monthly_used),
    )


class ZapiClient:
    """HTTP client wrapper for Zapi (zapi.ink) enforcing FR-07 budget governance."""

    def __init__(
        self,
        api_key: str,
        db_path: Path,
        base_url: str = "https://api.zapi.ink",
        daily_cap: int = 25,
        monthly_quota: int = 600,
        idx_max_cost: int = 2,
        pluang_stockbit_max_cost: int = 5,
        timeout: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.api_key = api_key
        self.db_path = db_path
        self.base_url = base_url.rstrip("/")
        self.daily_cap = daily_cap
        self.monthly_quota = monthly_quota
        self.idx_max_cost = idx_max_cost
        self.pluang_stockbit_max_cost = pluang_stockbit_max_cost
        self.timeout = timeout
        self.transport = transport

    def _max_cost_for_group(self, source_group: SourceGroup) -> int:
        if source_group == "IDX":
            return self.idx_max_cost
        return self.pluang_stockbit_max_cost

    def _log_usage(
        self,
        source_group: SourceGroup,
        endpoint: str,
        zap_cost: int,
        cache_hit: bool,
        http_status: int,
    ) -> None:
        called_at = datetime.now(WIB).isoformat()
        with db_session(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO zap_usage_log (
                    called_at, source_group, endpoint, zap_cost, cache_hit, http_status
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    called_at,
                    source_group,
                    endpoint,
                    zap_cost,
                    1 if cache_hit else 0,
                    http_status,
                ),
            )

    @staticmethod
    def _extract_zap_cost(
        response: httpx.Response,
        estimated_zap_cost: int,
    ) -> int:
        if not (200 <= response.status_code < 300):
            return 0
        raw_cost = response.headers.get("x-zap-cost") or response.headers.get("x-zapi-cost")
        if raw_cost is not None:
            try:
                return max(0, int(raw_cost))
            except ValueError:
                return estimated_zap_cost
        return estimated_zap_cost

    def get(
        self,
        source_group: SourceGroup,
        endpoint: str,
        params: dict[str, Any] | None = None,
        estimated_zap_cost: int = 1,
        cache_ttl_seconds: int = 0,
    ) -> ApiResponse:
        """Perform a GET request against Zapi under Cost Guard and Zap budget limits."""
        normalized_endpoint = endpoint if endpoint.startswith("/") else f"/{endpoint}"
        cache_key = build_cache_key(f"zapi:{source_group}", normalized_endpoint, params)

        if cache_ttl_seconds > 0:
            with db_session(self.db_path) as conn:
                cached = read_cache(conn, cache_key)
            if cached is not None:
                self._log_usage(source_group, normalized_endpoint, 0, True, 200)
                return ApiResponse(
                    ok=True,
                    status_code=200,
                    data=cached,
                    cache_hit=True,
                    zap_cost=0,
                )

        max_cost = self._max_cost_for_group(source_group)
        if estimated_zap_cost > max_cost:
            return ApiResponse(
                ok=False,
                status_code=0,
                fallback_mode=True,
                error_code="ZAPI_FALLBACK_COST_GUARD",
                error_message=(
                    f"Estimated cost {estimated_zap_cost} exceeds {source_group} limit {max_cost}"
                ),
            )

        usage = get_zapi_usage_summary(
            self.db_path,
            daily_cap=self.daily_cap,
            monthly_quota=self.monthly_quota,
        )
        if (
            usage.daily_used + estimated_zap_cost > self.daily_cap
            or usage.monthly_used + estimated_zap_cost > self.monthly_quota
        ):
            return ApiResponse(
                ok=False,
                status_code=0,
                fallback_mode=True,
                error_code="ZAPI_FALLBACK_BUDGET_EXCEEDED",
                error_message=(
                    f"Zap budget exceeded (daily={usage.daily_used}/{self.daily_cap}, "
                    f"monthly={usage.monthly_used}/{self.monthly_quota})"
                ),
            )

        headers = {
            "x-api-key": self.api_key,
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
            self._log_usage(source_group, normalized_endpoint, 0, False, 0)
            return ApiResponse(
                ok=False,
                status_code=0,
                fallback_mode=True,
                error_code="NETWORK_ERROR",
                error_message=str(exc),
            )

        zap_cost = self._extract_zap_cost(response, estimated_zap_cost)
        self._log_usage(source_group, normalized_endpoint, zap_cost, False, response.status_code)

        if 200 <= response.status_code < 300:
            is_json, payload = parse_json_strict(response)
            if not is_json:
                return ApiResponse(
                    ok=False,
                    status_code=response.status_code,
                    fallback_mode=True,
                    error_code="INVALID_NON_JSON_RESPONSE",
                    error_message="Zapi returned non-JSON/HTML response",
                )
            if cache_ttl_seconds > 0:
                with db_session(self.db_path) as conn:
                    write_cache(conn, cache_key, f"zapi:{source_group}", payload, cache_ttl_seconds)
            return ApiResponse(
                ok=True,
                status_code=response.status_code,
                data=payload,
                zap_cost=zap_cost,
            )

        payload = parse_response_payload(response)

        alert_needed, error_code = classify_http_error(response.status_code)
        return ApiResponse(
            ok=False,
            status_code=response.status_code,
            data=payload,
            fallback_mode=True,
            alert_needed=alert_needed,
            error_code=error_code,
            error_message=f"Zapi returned HTTP {response.status_code}",
        )
