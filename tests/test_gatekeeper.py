import json
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

from hermes_idx.clients.zapi import ZapiClient
from hermes_idx.db.database import db_session, init_db
from hermes_idx.market.gatekeeper import (
    BoardSnapshot,
    CorporateActionEvent,
    evaluate_gatekeeper,
    fetch_daily_board_snapshot,
    normalize_ticker,
)

WIB = ZoneInfo("Asia/Jakarta")


def test_normalize_ticker_strips_jk_suffix() -> None:
    assert normalize_ticker(" bbca.jk ") == "BBCA"
    assert normalize_ticker("TLKM") == "TLKM"
    assert normalize_ticker("asii.JK") == "ASII"


def test_evaluate_gatekeeper_blocks_fca_uma_and_suspended() -> None:
    snapshot = BoardSnapshot(
        fca={"BREN"},
        uma={"FREN"},
        suspended={"WIKA"},
    )

    v_bren = evaluate_gatekeeper("BREN", snapshot, as_of_date=date(2026, 12, 9))
    assert v_bren.allowed is False
    assert "FCA_BOARD" in v_bren.blocked_reasons

    v_fren = evaluate_gatekeeper("FREN.JK", snapshot, as_of_date=date(2026, 12, 9))
    assert v_fren.allowed is False
    assert "UMA_STATUS" in v_fren.blocked_reasons

    v_wika = evaluate_gatekeeper("WIKA", snapshot, as_of_date=date(2026, 12, 9))
    assert v_wika.allowed is False
    assert "SUSPENDED" in v_wika.blocked_reasons

    v_bbca = evaluate_gatekeeper("BBCA", snapshot, as_of_date=date(2026, 12, 9))
    assert v_bbca.allowed is True
    assert v_bbca.blocked_reasons == []


def test_evaluate_gatekeeper_ex_date_windows_h3_warning_vs_h2_hard_veto() -> None:
    snapshot = BoardSnapshot(
        corporate_actions=[
            CorporateActionEvent(
                ticker="BBCA",
                action_type="DIVIDEND",
                ex_date=date(2026, 12, 10),
            )
        ]
    )

    # H-4: outside window
    v_h4 = evaluate_gatekeeper("BBCA", snapshot, as_of_date=date(2026, 12, 6))
    assert v_h4.allowed is True
    assert v_h4.near_ex_date is False
    assert v_h4.hard_veto_ex_date is False

    # H-3: warning only, still allowed
    v_h3 = evaluate_gatekeeper("BBCA", snapshot, as_of_date=date(2026, 12, 7))
    assert v_h3.allowed is True
    assert v_h3.near_ex_date is True
    assert v_h3.hard_veto_ex_date is False
    assert v_h3.corporate_action_warning is not None

    # H-2, H0, H+1: hard veto blocked
    for blocked_day in (date(2026, 12, 8), date(2026, 12, 10), date(2026, 12, 11)):
        verdict = evaluate_gatekeeper("BBCA", snapshot, as_of_date=blocked_day)
        assert verdict.allowed is False
        assert verdict.near_ex_date is True
        assert verdict.hard_veto_ex_date is True

    # H+2: warning window, allowed
    v_h2_after = evaluate_gatekeeper("BBCA", snapshot, as_of_date=date(2026, 12, 12))
    assert v_h2_after.allowed is True
    assert v_h2_after.near_ex_date is True
    assert v_h2_after.hard_veto_ex_date is False

    # H+3: outside window
    v_h3_after = evaluate_gatekeeper("BBCA", snapshot, as_of_date=date(2026, 12, 13))
    assert v_h3_after.allowed is True
    assert v_h3_after.near_ex_date is False


def test_fetch_daily_board_snapshot_caches_zapi_and_merges_manual_blocklist(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "gatekeeper.db"
    init_db(db_path)

    manual_path = tmp_path / "manual_blocklist.json"
    manual_path.write_text(
        json.dumps(
            {
                "updated_at": "2026-12-09",
                "fca": [],
                "uma": ["ABCD"],
                "suspended": [],
                "corporate_actions": [],
            }
        ),
        encoding="utf-8",
    )

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if request.url.path == "/v1/finance:idx/market-activity":
            return httpx.Response(
                200,
                json={"data": {"data": {"Results": [{"KodeEmiten": "BREN", "UMAID": 1}]}}},
            )
        if request.url.path == "/v1/finance:idx/calendar":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "items": [
                            {
                                "code": "BBCA",
                                "action_type": "DIVIDEND",
                                "ex_date": "2026-12-10",
                            }
                        ]
                    }
                },
            )
        if request.url.path == "/v1/finance:idx/suspension":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "items": [
                            {"code": "MKNT", "infoType": "SPT", "title": "Temporary Trading Suspension"}
                        ]
                    }
                },
            )
        return httpx.Response(404, json={})

    zapi = ZapiClient(
        api_key="test-zapi-key",
        db_path=db_path,
        transport=httpx.MockTransport(handler),
    )

    snap_1 = fetch_daily_board_snapshot(
        db_path=db_path,
        zapi_client=zapi,
        manual_path=manual_path,
        cache_ttl_seconds=86400,
    )
    assert calls == 3
    assert snap_1.fallback_mode is False
    assert snap_1.source == "zapi_idx+manual_blocklist"
    assert "BREN" in snap_1.uma
    assert "ABCD" in snap_1.uma
    assert "MKNT" in snap_1.suspended
    assert len(snap_1.corporate_actions) == 1
    assert snap_1.corporate_actions[0].ticker == "BBCA"

    snap_2 = fetch_daily_board_snapshot(
        db_path=db_path,
        zapi_client=zapi,
        manual_path=manual_path,
        cache_ttl_seconds=86400,
    )
    assert calls == 3
    assert "BREN" in snap_2.uma
    assert "ABCD" in snap_2.uma


def test_fetch_daily_board_snapshot_graceful_fallback_when_zapi_budget_exceeded(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "gatekeeper_fallback.db"
    init_db(db_path)

    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO zap_usage_log (
                called_at, source_group, endpoint, zap_cost, cache_hit, http_status
            ) VALUES (?, 'IDX', '/seed', 25, 0, 200)
            """,
            (datetime.now(WIB).isoformat(),),
        )

    manual_path = tmp_path / "manual_blocklist.json"
    manual_path.write_text(
        json.dumps(
            {
                "updated_at": "2026-12-09",
                "fca": ["MANUALFCA"],
                "uma": [],
                "suspended": [],
                "corporate_actions": [],
            }
        ),
        encoding="utf-8",
    )

    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={})

    zapi = ZapiClient(
        api_key="test-zapi-key",
        db_path=db_path,
        daily_cap=25,
        transport=httpx.MockTransport(handler),
    )

    snap = fetch_daily_board_snapshot(
        db_path=db_path,
        zapi_client=zapi,
        manual_path=manual_path,
        cache_ttl_seconds=86400,
    )
    assert calls == 0
    assert snap.fallback_mode is True
    assert snap.source == "manual_blocklist"
    assert "MANUALFCA" in snap.fca

    verdict = evaluate_gatekeeper("MANUALFCA", snap, as_of_date=date(2026, 12, 9))
    assert verdict.allowed is False
    assert "FCA_BOARD" in verdict.blocked_reasons
