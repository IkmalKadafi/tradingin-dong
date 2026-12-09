"""FR-05 Emitter news aggregator: Google News RSS, local media RSS, and blogger whitelist."""

import json
import logging
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import feedparser
from pydantic import BaseModel, Field

from hermes_idx.clients.base import read_cache, write_cache
from hermes_idx.db.database import db_session
from hermes_idx.market.gatekeeper import normalize_ticker
from hermes_idx.news.sanitizer import build_untrusted_headlines_block, sanitize_text

DEFAULT_NEWS_SOURCES_PATH = Path("config/news_sources.json")
logger = logging.getLogger(__name__)


class MediaSourceConfig(BaseModel):
    """Local Indonesian financial media RSS feed definition."""

    name: str
    url: str


class BloggerSourceConfig(BaseModel):
    """Whitelisted independent blogger RSS feed with trading horizon tag."""

    source_name: str
    url: str
    horizon_type: Literal["SWING_TECH", "FUNDAMENTAL_VALUE"]


class NewsSourcesConfig(BaseModel):
    """Configuration schema for config/news_sources.json."""

    google_news_ticker_template: str
    local_media_rss: list[MediaSourceConfig] = Field(default_factory=list)
    blogger_whitelist: list[BloggerSourceConfig] = Field(default_factory=list)


class EmitterNewsItem(BaseModel):
    """Sanitized news item relevant to a specific IDX ticker."""

    title: str
    source: str
    category: Literal["GOOGLE_NEWS", "LOCAL_MEDIA", "BLOGGER"]
    horizon_type: Literal["SWING_TECH", "FUNDAMENTAL_VALUE"] | None = None
    published: str = ""
    link: str = ""


class EmitterNewsBundle(BaseModel):
    """Aggregated, sanitized, prompt-ready news bundle for a ticker."""

    ticker: str
    items: list[EmitterNewsItem] = Field(default_factory=list)
    untrusted_prompt_block: str = "<untrusted_text></untrusted_text>"
    cache_hit: bool = False


def load_news_sources(
    config_path: Path = DEFAULT_NEWS_SOURCES_PATH,
) -> NewsSourcesConfig:
    """Load news_sources.json configuration."""
    if not config_path.is_file():
        raise FileNotFoundError(f"News sources config not found: {config_path}")
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    return NewsSourcesConfig.model_validate(raw)


def sync_blogger_whitelist_to_db(
    db_path: Path,
    bloggers: Sequence[BloggerSourceConfig],
) -> int:
    """Upsert whitelisted bloggers and their horizon types into blogger_trust."""
    with db_session(db_path) as conn:
        for blogger in bloggers:
            conn.execute(
                """
                INSERT INTO blogger_trust (source_name, horizon_type)
                VALUES (?, ?)
                ON CONFLICT(source_name) DO UPDATE SET
                    horizon_type = excluded.horizon_type
                """,
                (blogger.source_name, blogger.horizon_type),
            )
    return len(bloggers)


def _extract_entries(parsed: Any) -> list[Any]:
    if isinstance(parsed, dict):
        return list(parsed.get("entries", []))
    return list(getattr(parsed, "entries", []))


def _entry_field(entry: Any, key: str, default: str = "") -> str:
    val = entry.get(key, default) if isinstance(entry, dict) else getattr(entry, key, default)
    return str(val or default)


def _entry_source_title(entry: Any, fallback: str) -> str:
    raw_src = entry.get("source", {}) if isinstance(entry, dict) else getattr(entry, "source", {})
    if isinstance(raw_src, dict):
        title = raw_src.get("title")
    else:
        title = getattr(raw_src, "title", None)
    cleaned = sanitize_text(str(title or ""), max_chars=80)
    return cleaned or fallback


def fetch_emitter_news(
    ticker: str,
    db_path: Path,
    config_path: Path = DEFAULT_NEWS_SOURCES_PATH,
    max_items: int = 12,
    cache_ttl_seconds: int = 1800,
    feed_parser: Callable[[str], Any] | None = None,
) -> EmitterNewsBundle:
    """Aggregate, sanitize, filter, and cache news & blogger posts for an IDX ticker."""
    norm = normalize_ticker(ticker)
    cache_key = f"news:emitter:{norm}"

    if cache_ttl_seconds > 0:
        with db_session(db_path) as conn:
            cached = read_cache(conn, cache_key)
        if isinstance(cached, dict):
            bundle = EmitterNewsBundle.model_validate(cached)
            return bundle.model_copy(update={"cache_hit": True})

    cfg = load_news_sources(config_path)
    if cfg.blogger_whitelist:
        sync_blogger_whitelist_to_db(db_path, cfg.blogger_whitelist)

    parser = feed_parser or feedparser.parse
    ticker_re = re.compile(rf"\b{re.escape(norm)}\b", re.IGNORECASE)

    feeds: list[
        tuple[str, str, Literal["GOOGLE_NEWS", "LOCAL_MEDIA", "BLOGGER"], Literal["SWING_TECH", "FUNDAMENTAL_VALUE"] | None, bool]
    ] = [
        (
            cfg.google_news_ticker_template.format(ticker=norm),
            "Google News",
            "GOOGLE_NEWS",
            None,
            False,
        )
    ]
    for media in cfg.local_media_rss:
        feeds.append((media.url, media.name, "LOCAL_MEDIA", None, True))
    for blogger in cfg.blogger_whitelist:
        feeds.append((blogger.url, blogger.source_name, "BLOGGER", blogger.horizon_type, True))

    items: list[EmitterNewsItem] = []
    seen_titles: set[str] = set()

    for url, default_source, category, horizon_type, require_ticker_match in feeds:
        if len(items) >= max_items:
            break
        try:
            parsed = parser(url)
        except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
            logger.warning("Failed to parse RSS feed %s: %s", url, exc)
            continue

        for entry in _extract_entries(parsed):
            title = sanitize_text(_entry_field(entry, "title"), max_chars=240)
            if not title:
                continue
            if require_ticker_match and not ticker_re.search(title):
                continue

            norm_key = title.lower()
            if norm_key in seen_titles:
                continue
            seen_titles.add(norm_key)

            source_label = (
                _entry_source_title(entry, default_source)
                if category == "GOOGLE_NEWS"
                else default_source
            )
            items.append(
                EmitterNewsItem(
                    title=title,
                    source=source_label,
                    category=category,
                    horizon_type=horizon_type,
                    published=sanitize_text(_entry_field(entry, "published"), max_chars=60),
                    link=_entry_field(entry, "link").strip(),
                )
            )
            if len(items) >= max_items:
                break

    formatted_lines = [
        f"[{item.source}{' | ' + item.horizon_type if item.horizon_type else ''}] {item.title}"
        for item in items
    ]
    prompt_block = build_untrusted_headlines_block(
        formatted_lines,
        max_items=max_items,
        max_chars_per_item=300,
    )

    bundle = EmitterNewsBundle(
        ticker=norm,
        items=items,
        untrusted_prompt_block=prompt_block,
        cache_hit=False,
    )
    if cache_ttl_seconds > 0:
        with db_session(db_path) as conn:
            write_cache(
                conn,
                cache_key,
                "emitter_news_rss",
                bundle.model_dump(mode="json"),
                cache_ttl_seconds,
            )

    return bundle
