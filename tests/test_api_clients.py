from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pytest

from hermes_idx.clients.idx_edge import (
    IdxEdgeClient,
    get_idx_edge_daily_usage,
    get_idx_edge_remaining_quota,
)
from hermes_idx.clients.zapi import ZapiClient, get_zapi_usage_summary
from hermes_idx.db.database import db_session, init_db

WIB = ZoneInfo("Asia/Jakarta")


def test_idx_edge_sends_api_key_tracks_quota_and_caches(tmp_path: Path) -> None:
    db_path = tmp_path / "idx_edge.db"
    init_db(db_path)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.headers.get("X-API-Key") == "test-idx-key"
        return httpx.Response(200, json={"ticker": "BBCA", "price": 10000})

    client = IdxEdgeClient(
        api_key="test-idx-key",
        db_path=db_path,
        transport=httpx.MockTransport(handler),
    )

    first = client.get("/screener", params={"limit": 5}, cache_ttl_seconds=3600)
    assert first.ok is True
    assert first.cache_hit is False
    assert first.data == {"ticker": "BBCA", "price": 10000}
    assert calls == 1
    assert get_idx_edge_daily_usage(db_path) == 1

    second = client.get("/screener", params={"limit": 5}, cache_ttl_seconds=3600)
    assert second.ok is True
    assert second.cache_hit is True
    assert second.data == {"ticker": "BBCA", "price": 10000}
    assert calls == 1
    assert get_idx_edge_daily_usage(db_path) == 1
    assert get_idx_edge_remaining_quota(db_path, daily_quota=1000) == 999


@pytest.mark.parametrize(
    ("status_code", "expected_code"),
    [
        (401, "AUTH_ERROR"),
        (403, "AUTH_ERROR"),
        (429, "RATE_LIMITED"),
    ],
)
def test_idx_edge_flags_auth_and_rate_limit_alerts(
    tmp_path: Path,
    status_code: int,
    expected_code: str,
) -> None:
    db_path = tmp_path / f"idx_err_{status_code}.db"
    init_db(db_path)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"error": "blocked"})

    client = IdxEdgeClient(
        api_key="test-idx-key",
        db_path=db_path,
        transport=httpx.MockTransport(handler),
    )

    res = client.get("/screener")
    assert res.ok is False
    assert res.status_code == status_code
    assert res.alert_needed is True
    assert res.error_code == expected_code


def test_zapi_sends_lowercase_key_logs_usage_and_caches(tmp_path: Path) -> None:
    db_path = tmp_path / "zapi.db"
    init_db(db_path)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.headers.get("x-api-key") == "test-zapi-key"
        return httpx.Response(200, json={"status": "ok", "items": ["BRPT"]})

    client = ZapiClient(
        api_key="test-zapi-key",
        db_path=db_path,
        transport=httpx.MockTransport(handler),
    )

    first = client.get(
        source_group="IDX",
        endpoint="/idx/uma",
        estimated_zap_cost=1,
        cache_ttl_seconds=86400,
    )
    assert first.ok is True
    assert first.cache_hit is False
    assert first.zap_cost == 1
    assert calls == 1

    second = client.get(
        source_group="IDX",
        endpoint="/idx/uma",
        estimated_zap_cost=1,
        cache_ttl_seconds=86400,
    )
    assert second.ok is True
    assert second.cache_hit is True
    assert second.zap_cost == 0
    assert calls == 1

    with db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT zap_cost, cache_hit, http_status FROM zap_usage_log ORDER BY id"
        ).fetchall()

    assert [(r["zap_cost"], r["cache_hit"], r["http_status"]) for r in rows] == [
        (1, 0, 200),
        (0, 1, 200),
    ]

    summary = get_zapi_usage_summary(db_path)
    assert summary.daily_used == 1
    assert summary.monthly_used == 1
    assert summary.monthly_remaining == 599


def test_zapi_cost_guard_blocks_expensive_endpoint(tmp_path: Path) -> None:
    db_path = tmp_path / "zapi_cost.db"
    init_db(db_path)
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={})

    client = ZapiClient(
        api_key="test-zapi-key",
        db_path=db_path,
        idx_max_cost=2,
        transport=httpx.MockTransport(handler),
    )

    res = client.get(
        source_group="IDX",
        endpoint="/idx/heavy",
        estimated_zap_cost=3,
    )
    assert calls == 0
    assert res.ok is False
    assert res.fallback_mode is True
    assert res.error_code == "ZAPI_FALLBACK_COST_GUARD"


def test_zapi_daily_and_monthly_budget_caps_trigger_fallback(tmp_path: Path) -> None:
    now_wib = datetime.now(WIB)
    today_ts = now_wib.isoformat()
    earlier_day = 1 if now_wib.day != 1 else 2
    earlier_ts = now_wib.replace(day=earlier_day).isoformat()

    # Daily cap test (25 Zap already used today)
    db_daily = tmp_path / "zapi_daily_cap.db"
    init_db(db_daily)
    with db_session(db_daily) as conn:
        conn.execute(
            """
            INSERT INTO zap_usage_log (called_at, source_group, endpoint, zap_cost, cache_hit, http_status)
            VALUES (?, 'IDX', '/seed', 25, 0, 200)
            """,
            (today_ts,),
        )

    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={})

    daily_client = ZapiClient(
        api_key="test-zapi-key",
        db_path=db_daily,
        daily_cap=25,
        monthly_quota=600,
        transport=httpx.MockTransport(handler),
    )
    res_daily = daily_client.get(source_group="IDX", endpoint="/idx/uma", estimated_zap_cost=1)
    assert calls == 0
    assert res_daily.ok is False
    assert res_daily.fallback_mode is True
    assert res_daily.error_code == "ZAPI_FALLBACK_BUDGET_EXCEEDED"

    # Monthly cap test (600 Zap already used earlier this month, 0 today)
    db_monthly = tmp_path / "zapi_monthly_cap.db"
    init_db(db_monthly)
    with db_session(db_monthly) as conn:
        conn.execute(
            """
            INSERT INTO zap_usage_log (called_at, source_group, endpoint, zap_cost, cache_hit, http_status)
            VALUES (?, 'IDX', '/seed', 600, 0, 200)
            """,
            (earlier_ts,),
        )

    monthly_client = ZapiClient(
        api_key="test-zapi-key",
        db_path=db_monthly,
        daily_cap=25,
        monthly_quota=600,
        transport=httpx.MockTransport(handler),
    )
    res_monthly = monthly_client.get(source_group="IDX", endpoint="/idx/uma", estimated_zap_cost=1)
    assert calls == 0
    assert res_monthly.ok is False
    assert res_monthly.fallback_mode is True
    assert res_monthly.error_code == "ZAPI_FALLBACK_BUDGET_EXCEEDED"


def test_zapi_401_429_triggers_alert_and_fallback(tmp_path: Path) -> None:
    db_path = tmp_path / "zapi_429.db"
    init_db(db_path)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": "rate limit"})

    client = ZapiClient(
        api_key="test-zapi-key",
        db_path=db_path,
        transport=httpx.MockTransport(handler),
    )

    res = client.get(source_group="PLUANG", endpoint="/pluang/orderbook", estimated_zap_cost=1)
    assert res.ok is False
    assert res.status_code == 429
    assert res.alert_needed is True
    assert res.fallback_mode is True
    assert res.error_code == "RATE_LIMITED"

    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT http_status, zap_cost FROM zap_usage_log ORDER BY id DESC LIMIT 1"
        ).fetchone()
    assert row["http_status"] == 429
    assert row["zap_cost"] == 0


def test_clients_reject_html_200_and_do_not_cache(tmp_path: Path) -> None:
    db_path = tmp_path / "html_reject.db"
    init_db(db_path)

    def html_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text="<!doctype html><html><body>SPA</body></html>",
        )

    idx_client = IdxEdgeClient(
        api_key="test-idx-key",
        db_path=db_path,
        transport=httpx.MockTransport(html_handler),
    )
    idx_res = idx_client.get("/api/broker-summary/BBCA", cache_ttl_seconds=3600)
    assert idx_res.ok is False
    assert idx_res.error_code == "INVALID_NON_JSON_RESPONSE"

    zapi_client = ZapiClient(
        api_key="test-zapi-key",
        db_path=db_path,
        transport=httpx.MockTransport(html_handler),
    )
    zapi_res = zapi_client.get("IDX", "/v1/finance:idx/suspension", cache_ttl_seconds=3600)
    assert zapi_res.ok is False
    assert zapi_res.fallback_mode is True
    assert zapi_res.error_code == "INVALID_NON_JSON_RESPONSE"

    with db_session(db_path) as conn:
        cache_count = conn.execute("SELECT COUNT(*) FROM data_cache").fetchone()[0]
    assert cache_count == 0
