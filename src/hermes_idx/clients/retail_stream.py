"""Zapi Stockbit on-demand contrarian retail euphoria detector (FR-05 & FR-07)."""

import re
from typing import Any

from pydantic import BaseModel

from hermes_idx.clients.zapi import ZapiClient
from hermes_idx.market.gatekeeper import normalize_ticker
from hermes_idx.news.sanitizer import build_untrusted_headlines_block, sanitize_text

STOCKBIT_STREAM_ENDPOINT = "/v1/finance:stockbit/stream"
_HYPE_KEYWORDS = (
    "ara",
    "terbang",
    "to the moon",
    "gaspol",
    "serok",
    "haka",
    "all in",
    "cuan luber",
    "bandar masuk",
    "multibagger",
    "pasti naik",
    "gorengan",
)
_HYPE_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(k) for k in _HYPE_KEYWORDS) + r")\b",
    re.IGNORECASE,
)


class RetailStreamRiskSignal(BaseModel):
    """Contrarian retail euphoria analysis strictly routed to risk_analysis."""

    ticker: str
    available: bool
    posts_analyzed: int = 0
    hype_post_count: int = 0
    hype_ratio: float = 0.0
    retail_hype_flag: bool = False
    contrarian_warning: str | None = None
    sanitized_snippets_block: str = ""
    status_label: str
    summary_line: str


def _extract_post_texts(payload: Any) -> list[str]:
    """Extract raw community post strings from flexible Stockbit stream payloads."""
    raw_items: list[Any] = []
    if isinstance(payload, list):
        raw_items = payload
    elif isinstance(payload, dict):
        inner = payload.get("data")
        if isinstance(inner, list):
            raw_items = inner
        elif isinstance(inner, dict):
            for key in ("stream", "posts", "items", "messages"):
                candidate = inner.get(key)
                if isinstance(candidate, list):
                    raw_items = candidate
                    break
        else:
            for key in ("stream", "posts", "items", "messages"):
                candidate = payload.get(key)
                if isinstance(candidate, list):
                    raw_items = candidate
                    break

    texts: list[str] = []
    for item in raw_items:
        if isinstance(item, str) and item.strip():
            texts.append(item)
            continue
        if isinstance(item, dict):
            for text_key in ("content", "body", "text", "message", "title"):
                val = item.get(text_key)
                if isinstance(val, str) and val.strip():
                    texts.append(val)
                    break
    return texts


def fetch_retail_stream_risk(
    ticker: str,
    zapi_client: ZapiClient | None,
    estimated_zap_cost: int = 1,
    cache_ttl_seconds: int = 300,
    max_posts: int = 15,
) -> RetailStreamRiskSignal:
    """Fetch on-demand Stockbit stream and flag excessive retail euphoria."""
    norm = normalize_ticker(ticker)
    if zapi_client is None:
        return RetailStreamRiskSignal(
            ticker=norm,
            available=False,
            status_label="[STREAM_SKIPPED]",
            summary_line="[STREAM_SKIPPED] Zapi tidak aktif; andalkan berita RSS & broker flow EOD.",
        )

    resp = zapi_client.get(
        source_group="STOCKBIT",
        endpoint=STOCKBIT_STREAM_ENDPOINT,
        params={"symbol": norm},
        estimated_zap_cost=estimated_zap_cost,
        cache_ttl_seconds=cache_ttl_seconds,
    )
    if not resp.ok:
        code = resp.error_code or "ZAPI_FALLBACK"
        return RetailStreamRiskSignal(
            ticker=norm,
            available=False,
            status_label="[STREAM_SKIPPED]",
            summary_line=f"[STREAM_SKIPPED] {code}; andalkan berita RSS & broker flow EOD.",
        )

    raw_texts = _extract_post_texts(resp.data)[:max_posts]
    sanitized = [
        clean
        for raw in raw_texts
        if (clean := sanitize_text(raw, max_chars=240))
    ]
    posts_analyzed = len(sanitized)
    hype_post_count = sum(1 for post in sanitized if _HYPE_RE.search(post))
    hype_ratio = round(hype_post_count / posts_analyzed, 2) if posts_analyzed > 0 else 0.0
    retail_hype_flag = hype_post_count >= 3 or (
        posts_analyzed >= 4 and hype_ratio >= 0.45
    )

    snippets_block = (
        build_untrusted_headlines_block(
            sanitized, max_items=5, max_chars_per_item=240
        )
        if sanitized
        else ""
    )

    if retail_hype_flag:
        return RetailStreamRiskSignal(
            ticker=norm,
            available=True,
            posts_analyzed=posts_analyzed,
            hype_post_count=hype_post_count,
            hype_ratio=hype_ratio,
            retail_hype_flag=True,
            contrarian_warning=(
                "EUFORIA RITEL TINGGI — waspada potensi pompom/distribusi bandar."
            ),
            sanitized_snippets_block=snippets_block,
            status_label="HYPE_RED_FLAG",
            summary_line=(
                f"⚠️ Euforia ritel tinggi ({hype_post_count}/{posts_analyzed} post) "
                "— red flag risk_analysis"
            ),
        )

    return RetailStreamRiskSignal(
        ticker=norm,
        available=True,
        posts_analyzed=posts_analyzed,
        hype_post_count=hype_post_count,
        hype_ratio=hype_ratio,
        retail_hype_flag=False,
        contrarian_warning=None,
        sanitized_snippets_block=snippets_block,
        status_label="OK",
        summary_line=(
            f"Stream ritel normal ({hype_post_count}/{posts_analyzed} post indikasi euforia)"
        ),
    )
