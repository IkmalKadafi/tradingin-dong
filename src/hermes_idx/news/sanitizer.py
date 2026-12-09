"""Anti-prompt-injection sanitizer and untrusted-text delimiters for external news."""

import html
import re
from collections.abc import Sequence

_SCRIPT_STYLE_RE = re.compile(
    r"<\s*(script|style)\b[^>]*>.*?<\s*/\s*\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_UNTRUSTED_TOKEN_RE = re.compile(r"untrusted_text", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")


def sanitize_text(raw: str, max_chars: int = 500) -> str:
    """Strip HTML, script/style blocks, delimiter tokens, and truncate cleanly."""
    if not raw:
        return ""
    cleaned = _SCRIPT_STYLE_RE.sub(" ", raw)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = _UNTRUSTED_TOKEN_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if max_chars > 0 and len(cleaned) > max_chars:
        return cleaned[:max_chars].rstrip()
    return cleaned


def wrap_untrusted_text(raw: str, max_chars: int = 500) -> str:
    """Sanitize raw text and wrap it inside <untrusted_text>...</untrusted_text>."""
    cleaned = sanitize_text(raw, max_chars=max_chars)
    return f"<untrusted_text>{cleaned}</untrusted_text>"


def build_untrusted_headlines_block(
    headlines: Sequence[str],
    max_items: int = 12,
    max_chars_per_item: int = 240,
) -> str:
    """Format up to max_items sanitized headlines inside a single <untrusted_text> block."""
    items = [
        sanitize_text(item, max_chars=max_chars_per_item)
        for item in headlines
        if item and sanitize_text(item, max_chars=max_chars_per_item)
    ][:max_items]
    if not items:
        return "<untrusted_text></untrusted_text>"
    joined = "- " + "\n- ".join(items)
    return f"<untrusted_text>\n{joined}\n</untrusted_text>"
