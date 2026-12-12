"""Zapi Pluang Order Book pre-signal verification wrapper (FR-04 & FR-07)."""

from typing import Any

from pydantic import BaseModel

from hermes_idx.clients.zapi import ZapiClient
from hermes_idx.market.gatekeeper import normalize_ticker

PLUANG_ORDERBOOK_ENDPOINT = "/v1/finance:pluang/orderbook"


class OrderBookCheck(BaseModel):
    """Structured pre-signal order book verification snapshot from Zapi Pluang."""

    ticker: str
    available: bool
    best_bid: float | None = None
    best_ask: float | None = None
    spread_pct: float | None = None
    total_bid_lots: int = 0
    total_ask_lots: int = 0
    bid_ask_ratio: float | None = None
    ara_arb_lock_flag: str | None = None
    warning: str | None = None
    status_label: str
    summary_line: str


def _coerce_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val.replace(",", "").strip())
        except ValueError:
            return None
    return None


def _coerce_int(val: Any) -> int | None:
    num = _coerce_float(val)
    if num is None:
        return None
    return round(num)


def _parse_single_level(item: Any) -> tuple[float, int] | None:
    if isinstance(item, dict):
        price: float | None = None
        for key in ("price", "p"):
            if key in item:
                price = _coerce_float(item.get(key))
                if price is not None:
                    break
        lot: int | None = None
        for key in ("lot", "lots", "volume", "vol", "qty", "quantity"):
            if key in item:
                lot = _coerce_int(item.get(key))
                if lot is not None:
                    break
        if price is not None and lot is not None and price > 0 and lot > 0:
            return price, lot
        return None

    if isinstance(item, (list, tuple)) and len(item) >= 2:
        price = _coerce_float(item[0])
        lot = _coerce_int(item[1])
        if price is not None and lot is not None and price > 0 and lot > 0:
            return price, lot
    return None


def _parse_side(raw_levels: Any) -> list[tuple[float, int]]:
    if not isinstance(raw_levels, list):
        return []
    parsed: list[tuple[float, int]] = []
    for item in raw_levels:
        level = _parse_single_level(item)
        if level is not None:
            parsed.append(level)
    return parsed


def _parse_orderbook_levels(
    payload: Any,
) -> tuple[list[tuple[float, int]], list[tuple[float, int]]]:
    """Extract sorted (price, lot) bid/ask queues from flexible Pluang payloads."""
    if not isinstance(payload, dict):
        return [], []

    container: dict[str, Any] = payload
    for wrapper_key in ("data", "orderbook", "book"):
        inner = container.get(wrapper_key)
        if isinstance(inner, dict):
            bids_inner, asks_inner = _parse_orderbook_levels(inner)
            if bids_inner or asks_inner:
                return bids_inner, asks_inner

    raw_bids: Any = None
    for key in ("bids", "bid", "buy", "buys"):
        if key in container:
            raw_bids = container[key]
            break

    raw_asks: Any = None
    for key in ("asks", "ask", "offers", "offer", "sell", "sells"):
        if key in container:
            raw_asks = container[key]
            break

    bids = sorted(_parse_side(raw_bids), key=lambda x: x[0], reverse=True)
    asks = sorted(_parse_side(raw_asks), key=lambda x: x[0])
    return bids, asks


def fetch_pre_signal_orderbook(
    ticker: str,
    zapi_client: ZapiClient | None,
    estimated_zap_cost: int = 1,
    cache_ttl_seconds: int = 120,
) -> OrderBookCheck:
    """Fetch 1x pre-signal order book via Zapi Pluang with [OB_SKIPPED] fallback."""
    norm = normalize_ticker(ticker)
    if zapi_client is None:
        return OrderBookCheck(
            ticker=norm,
            available=False,
            status_label="[OB_SKIPPED]",
            summary_line="[OB_SKIPPED] Zapi tidak aktif; cek bid/offer manual di sekuritas.",
        )

    resp = zapi_client.get(
        source_group="PLUANG",
        endpoint=PLUANG_ORDERBOOK_ENDPOINT,
        params={"code": norm},
        estimated_zap_cost=estimated_zap_cost,
        cache_ttl_seconds=cache_ttl_seconds,
    )
    if not resp.ok:
        code = resp.error_code or "ZAPI_FALLBACK"
        return OrderBookCheck(
            ticker=norm,
            available=False,
            status_label="[OB_SKIPPED]",
            summary_line=f"[OB_SKIPPED] {code}; cek bid/offer manual.",
        )

    bids, asks = _parse_orderbook_levels(resp.data)
    if not bids and not asks:
        return OrderBookCheck(
            ticker=norm,
            available=False,
            status_label="[OB_SKIPPED]",
            summary_line="[OB_SKIPPED] Data order book kosong; cek bid/offer manual.",
        )

    best_bid = bids[0][0] if bids else None
    best_ask = asks[0][0] if asks else None
    total_bid_lots = sum(lot for _, lot in bids)
    total_ask_lots = sum(lot for _, lot in asks)

    spread_pct: float | None = None
    if best_bid is not None and best_ask is not None and best_bid > 0:
        spread_pct = round((best_ask - best_bid) / best_bid * 100.0, 2)

    bid_ask_ratio: float | None = (
        round(total_bid_lots / total_ask_lots, 2) if total_ask_lots > 0 else None
    )

    ara_arb_lock_flag: str | None = None
    warning: str | None = None
    status_label = "OK"

    if total_ask_lots == 0 and total_bid_lots > 0:
        ara_arb_lock_flag = "ARA_LOCKED"
        warning = "ARA_LOCKED"
        status_label = "WARNING"
    elif total_bid_lots == 0 and total_ask_lots > 0:
        ara_arb_lock_flag = "ARB_LOCKED"
        warning = "ARB_LOCKED"
        status_label = "WARNING"
    elif spread_pct is not None and spread_pct > 2.0:
        warning = f"WIDE_SPREAD ({spread_pct:.2f}%)"
        status_label = "WARNING"

    bid_str = f"Rp {best_bid:,.0f}" if best_bid is not None else "-"
    ask_str = f"Rp {best_ask:,.0f}" if best_ask is not None else "-"
    spread_str = f"{spread_pct:.2f}%" if spread_pct is not None else "-"
    warn_suffix = f" | ⚠️ {warning}" if warning else ""
    summary_line = (
        f"Bid {bid_str} ({total_bid_lots:,} lot) vs "
        f"Ask {ask_str} ({total_ask_lots:,} lot) | Spread {spread_str}{warn_suffix}"
    )

    return OrderBookCheck(
        ticker=norm,
        available=True,
        best_bid=best_bid,
        best_ask=best_ask,
        spread_pct=spread_pct,
        total_bid_lots=total_bid_lots,
        total_ask_lots=total_ask_lots,
        bid_ask_ratio=bid_ask_ratio,
        ara_arb_lock_flag=ara_arb_lock_flag,
        warning=warning,
        status_label=status_label,
        summary_line=summary_line,
    )
