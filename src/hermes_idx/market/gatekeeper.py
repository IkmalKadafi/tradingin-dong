"""FR-03 Corporate Action & Board Gatekeeper (Zapi IDX + manual_blocklist fallback)."""

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from hermes_idx.clients.base import read_cache, write_cache
from hermes_idx.clients.zapi import ZapiClient
from hermes_idx.db.database import db_session

WIB = ZoneInfo("Asia/Jakarta")
DEFAULT_MANUAL_BLOCKLIST_PATH = Path("config/manual_blocklist.json")
GATEKEEPER_CACHE_KEY = "gatekeeper:daily_board_snapshot"


def normalize_ticker(ticker: str) -> str:
    """Normalize an IDX ticker symbol by trimming whitespace and stripping .JK."""
    cleaned = ticker.strip().upper()
    if cleaned.endswith(".JK"):
        return cleaned[:-3]
    return cleaned


class CorporateActionEvent(BaseModel):
    """Scheduled corporate action entry relevant to ex-date risk checks."""

    ticker: str
    action_type: str = "CORPORATE_ACTION"
    cum_date: date | None = None
    ex_date: date | None = None


class BoardSnapshot(BaseModel):
    """Daily IDX board restriction and corporate action snapshot."""

    fca: set[str] = Field(default_factory=set)
    uma: set[str] = Field(default_factory=set)
    suspended: set[str] = Field(default_factory=set)
    corporate_actions: list[CorporateActionEvent] = Field(default_factory=list)
    source: str = "manual_blocklist"
    fallback_mode: bool = False


class GatekeeperVerdict(BaseModel):
    """Gatekeeper evaluation outcome for a single IDX ticker."""

    ticker: str
    allowed: bool
    blocked_reasons: list[str] = Field(default_factory=list)
    corporate_action_warning: str | None = None
    near_ex_date: bool = False
    hard_veto_ex_date: bool = False
    source: str = "manual_blocklist"
    fallback_mode: bool = False


def _extract_ticker_set(raw_items: Any) -> set[str]:
    result: set[str] = set()
    if not isinstance(raw_items, list):
        return result
    for item in raw_items:
        if isinstance(item, str) and item.strip():
            result.add(normalize_ticker(item))
        elif isinstance(item, dict):
            code = (
                item.get("ticker")
                or item.get("code")
                or item.get("Code")
                or item.get("KodeEmiten")
                or item.get("Emiten")
                or item.get("symbol")
            )
            if isinstance(code, str) and code.strip():
                result.add(normalize_ticker(code))
    return result


def _parse_iso_date(raw: Any) -> date | None:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()[:10]
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def _parse_corporate_actions(raw_items: Any) -> list[CorporateActionEvent]:
    if not isinstance(raw_items, list):
        return []
    events: list[CorporateActionEvent] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        raw_ticker = (
            item.get("ticker")
            or item.get("code")
            or item.get("Code")
            or item.get("KodeEmiten")
            or item.get("symbol")
        )
        if not isinstance(raw_ticker, str) or not raw_ticker.strip():
            continue

        explicit_ex = (
            item.get("ex_date") or item.get("ExDate") or item.get("TanggalEx")
        )
        desc = str(
            item.get("description") or item.get("Judul") or item.get("Title") or ""
        )
        action_type = str(
            item.get("action_type") or item.get("type") or item.get("Jenis") or "CORPORATE_ACTION"
        )

        ex_date = _parse_iso_date(explicit_ex)
        if ex_date is None and "ex" in desc.lower() and (
            "dividen" in desc.lower() or "hmetd" in desc.lower() or "split" in desc.lower()
        ):
            ex_date = _parse_iso_date(item.get("date"))
            action_type = desc[:80]

        if ex_date is None and item.get("cum_date") is None:
            continue

        events.append(
            CorporateActionEvent(
                ticker=normalize_ticker(raw_ticker),
                action_type=action_type,
                cum_date=_parse_iso_date(item.get("cum_date") or item.get("CumDate")),
                ex_date=ex_date,
            )
        )
    return events


def _unwrap_payload(payload: Any) -> Any:
    if isinstance(payload, dict):
        if isinstance(payload.get("content"), (dict, list)):
            return payload["content"]
        if isinstance(payload.get("data"), (dict, list)):
            inner = payload["data"]
            if isinstance(inner, dict):
                if isinstance(inner.get("items"), list):
                    return inner["items"]
                if isinstance(inner.get("data"), dict) and isinstance(
                    inner["data"].get("Results"), list
                ):
                    return inner["data"]["Results"]
            return inner
        if isinstance(payload.get("items"), (dict, list)):
            return payload["items"]
    return payload


def load_manual_blocklist(
    path: Path = DEFAULT_MANUAL_BLOCKLIST_PATH,
) -> BoardSnapshot:
    """Load local manual_blocklist.json fallback snapshot."""
    if not path.is_file():
        return BoardSnapshot(source="manual_blocklist", fallback_mode=False)

    raw = json.loads(path.read_text(encoding="utf-8"))
    return BoardSnapshot(
        fca=_extract_ticker_set(raw.get("fca", [])),
        uma=_extract_ticker_set(raw.get("uma", [])),
        suspended=_extract_ticker_set(raw.get("suspended", [])),
        corporate_actions=_parse_corporate_actions(raw.get("corporate_actions", [])),
        source="manual_blocklist",
        fallback_mode=False,
    )


def parse_zapi_idx_payload(
    board_payload: Any,
    ca_payload: Any = None,
    suspension_payload: Any = None,
) -> BoardSnapshot:
    """Parse Zapi IDX monitoring, suspension, and calendar payloads into BoardSnapshot."""
    fca: set[str] = set()
    uma: set[str] = set()
    suspended: set[str] = set()
    corporate_actions: list[CorporateActionEvent] = []

    board = _unwrap_payload(board_payload)
    if isinstance(board, dict):
        fca |= _extract_ticker_set(board.get("fca", []))
        uma |= _extract_ticker_set(board.get("uma", []))
        suspended |= _extract_ticker_set(board.get("suspended", []))
        corporate_actions.extend(
            _parse_corporate_actions(board.get("corporate_actions", []))
        )
    elif isinstance(board, list):
        for item in board:
            if not isinstance(item, dict):
                continue
            code = (
                item.get("ticker")
                or item.get("code")
                or item.get("Code")
                or item.get("KodeEmiten")
                or item.get("symbol")
            )
            status = str(
                item.get("status")
                or item.get("board")
                or item.get("infoType")
                or ("UMA" if "UMAID" in item or "UMADate" in item else "")
            ).upper()
            if not isinstance(code, str) or not code.strip():
                continue
            norm = normalize_ticker(code)
            if "FCA" in status or "PEMANTAUAN" in status:
                fca.add(norm)
            elif "UMA" in status:
                uma.add(norm)
            elif "SUSPEN" in status or status == "SPT":
                suspended.add(norm)

    susp_data = _unwrap_payload(suspension_payload)
    if isinstance(susp_data, list):
        for item in susp_data:
            if not isinstance(item, dict):
                continue
            code = item.get("code") or item.get("ticker") or item.get("Code")
            info_type = str(item.get("infoType") or "").upper()
            title = str(item.get("title") or "").lower()
            if not isinstance(code, str) or not code.strip():
                continue
            if "unsuspension" in title or "pencabutan" in title or info_type == "UNS":
                continue
            if info_type == "SPT" or "suspension" in title or "penghentian" in title:
                suspended.add(normalize_ticker(code))

    ca_data = _unwrap_payload(ca_payload)
    if isinstance(ca_data, dict):
        corporate_actions.extend(
            _parse_corporate_actions(
                ca_data.get("corporate_actions")
                or ca_data.get("events")
                or ca_data.get("items")
                or []
            )
        )
    elif isinstance(ca_data, list):
        corporate_actions.extend(_parse_corporate_actions(ca_data))

    return BoardSnapshot(
        fca=fca,
        uma=uma,
        suspended=suspended,
        corporate_actions=corporate_actions,
        source="zapi_idx",
        fallback_mode=False,
    )


def _merge_snapshots(
    primary: BoardSnapshot,
    manual: BoardSnapshot,
    source: str,
    fallback_mode: bool,
) -> BoardSnapshot:
    return BoardSnapshot(
        fca=primary.fca | manual.fca,
        uma=primary.uma | manual.uma,
        suspended=primary.suspended | manual.suspended,
        corporate_actions=[*primary.corporate_actions, *manual.corporate_actions],
        source=source,
        fallback_mode=fallback_mode,
    )


def fetch_daily_board_snapshot(
    db_path: Path,
    zapi_client: ZapiClient | None = None,
    manual_path: Path = DEFAULT_MANUAL_BLOCKLIST_PATH,
    board_endpoint: str = "/v1/finance:idx/market-activity",
    ca_endpoint: str = "/v1/finance:idx/calendar",
    suspension_endpoint: str = "/v1/finance:idx/suspension",
    cache_ttl_seconds: int = 86400,
) -> BoardSnapshot:
    """Fetch daily Zapi IDX board snapshot (cached 24h) merged with manual_blocklist."""
    if cache_ttl_seconds > 0:
        with db_session(db_path) as conn:
            cached = read_cache(conn, GATEKEEPER_CACHE_KEY)
        if isinstance(cached, dict):
            return BoardSnapshot.model_validate(cached)

    manual_snap = load_manual_blocklist(manual_path)
    if zapi_client is None:
        return manual_snap.model_copy(
            update={"fallback_mode": True, "source": "manual_blocklist"}
        )

    board_res = zapi_client.get(
        source_group="IDX",
        endpoint=board_endpoint,
        params={"type": "uma"} if "market-activity" in board_endpoint else None,
        estimated_zap_cost=1,
        cache_ttl_seconds=cache_ttl_seconds,
    )
    ca_res = zapi_client.get(
        source_group="IDX",
        endpoint=ca_endpoint,
        params={"range": "m"} if "calendar" in ca_endpoint else None,
        estimated_zap_cost=1,
        cache_ttl_seconds=cache_ttl_seconds,
    )
    susp_res = zapi_client.get(
        source_group="IDX",
        endpoint=suspension_endpoint,
        estimated_zap_cost=1,
        cache_ttl_seconds=cache_ttl_seconds,
    )

    if not board_res.ok and not ca_res.ok and not susp_res.ok:
        return manual_snap.model_copy(
            update={"fallback_mode": True, "source": "manual_blocklist"}
        )

    zapi_snap = parse_zapi_idx_payload(
        board_payload=board_res.data if board_res.ok else None,
        ca_payload=ca_res.data if ca_res.ok else None,
        suspension_payload=susp_res.data if susp_res.ok else None,
    )
    merged = _merge_snapshots(
        primary=zapi_snap,
        manual=manual_snap,
        source="zapi_idx+manual_blocklist",
        fallback_mode=False,
    )

    if cache_ttl_seconds > 0:
        with db_session(db_path) as conn:
            write_cache(
                conn,
                GATEKEEPER_CACHE_KEY,
                "zapi_idx+manual_blocklist",
                merged.model_dump(mode="json"),
                cache_ttl_seconds,
            )

    return merged


def evaluate_gatekeeper(
    ticker: str,
    snapshot: BoardSnapshot,
    as_of_date: date | None = None,
) -> GatekeeperVerdict:
    """Evaluate FCA/UMA/suspended status and corporate action ex-date window for a ticker."""
    norm = normalize_ticker(ticker)
    today = as_of_date or datetime.now(WIB).date()

    blocked_reasons: list[str] = []
    if norm in snapshot.fca:
        blocked_reasons.append("FCA_BOARD")
    if norm in snapshot.uma:
        blocked_reasons.append("UMA_STATUS")
    if norm in snapshot.suspended:
        blocked_reasons.append("SUSPENDED")

    near_ex_date = False
    hard_veto_ex_date = False
    warnings: list[str] = []

    for event in snapshot.corporate_actions:
        if normalize_ticker(event.ticker) != norm or event.ex_date is None:
            continue
        delta_days = (today - event.ex_date).days
        if -3 <= delta_days <= 2:
            near_ex_date = True
            warnings.append(f"{event.action_type} ex-date {event.ex_date.isoformat()}")
        if -2 <= delta_days <= 1:
            hard_veto_ex_date = True
            if "EX_DATE_WINDOW" not in blocked_reasons:
                blocked_reasons.append("EX_DATE_WINDOW")

    return GatekeeperVerdict(
        ticker=norm,
        allowed=len(blocked_reasons) == 0,
        blocked_reasons=blocked_reasons,
        corporate_action_warning="; ".join(warnings) if warnings else None,
        near_ex_date=near_ex_date,
        hard_veto_ex_date=hard_veto_ex_date,
        source=snapshot.source,
        fallback_mode=snapshot.fallback_mode,
    )
