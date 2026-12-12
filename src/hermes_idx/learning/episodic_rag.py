"""Layer 1 Continuous Learning: Dynamic Few-Shot RAG (SQLite FTS5) & Post-Mortem (FR-10)."""

import re
import sqlite3
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from hermes_idx.db.database import db_session, search_episodic_memory
from hermes_idx.market.gatekeeper import normalize_ticker

_FTS_RESERVED = frozenset({"AND", "OR", "NOT", "NEAR"})
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


class EpisodicCase(BaseModel):
    """Structured episodic post-mortem retrieved via FTS5 BM25 similarity."""

    id: str
    ticker: str
    sector: str
    regime_ihsg: str
    pattern_tags: str
    post_mortem_summary: str
    outcome_label: str


def build_fts5_or_query(terms: Sequence[str]) -> str:
    """Build a safe quoted FTS5 OR query stripping reserved operators and punctuation."""
    tokens: list[str] = []
    seen_lower: set[str] = set()

    for term in terms:
        if not term:
            continue
        for match in _TOKEN_RE.findall(term):
            if len(match) < 2 or match.upper() in _FTS_RESERVED:
                continue
            low = match.lower()
            if low in seen_lower:
                continue
            seen_lower.add(low)
            tokens.append(f'"{match}"')

    return " OR ".join(tokens)


def build_post_mortem_summary(
    *,
    ticker: str,
    regime_ihsg: str,
    outcome_label: str,
    entry_price: float,
    exit_price: float,
    net_pnl_pct: float,
    holding_days: int,
    pattern_tags: str = "",
    playbook_version_id: str = "v1.0.0",
    soft_risk_veto: str = "N/A",
) -> str:
    """Create a deterministic Indonesian post-mortem lesson with zero LLM tokens."""
    norm = normalize_ticker(ticker)
    if outcome_label == "TP1_HIT":
        lesson = "Target untung (TP1) tercapai sesuai rencana; konfluensi sinyal tervalidasi."
    elif outcome_label == "SL_HIT":
        lesson = (
            "Batas rugi (SL) tersentuh; evaluasi ulang kekuatan tren, rezim pasar, "
            "dan konfirmasi volume sebelum entry serupa."
        )
    else:
        lesson = (
            "Posisi ditutup karena melewati horizon pegang maksimal (TIME_EXPIRED); "
            "momentum bergerak lambat."
        )

    tags_part = f" | Pola: {pattern_tags}" if pattern_tags.strip() else ""
    return (
        f"{norm} pada rezim {regime_ihsg} ({playbook_version_id}, RiskVeto={soft_risk_veto}) "
        f"masuk Rp {entry_price:,.0f} keluar Rp {exit_price:,.0f} "
        f"({net_pnl_pct:+.2f}% dalam {holding_days}H){tags_part}. {lesson}"
    )


def record_trade_post_mortem_on_conn(
    conn: sqlite3.Connection,
    *,
    episode_id: str,
    ticker: str,
    sector: str,
    regime_ihsg: str,
    pattern_tags: str,
    outcome_label: str,
    post_mortem_summary: str,
) -> EpisodicCase:
    """Idempotently upsert one episodic post-mortem record inside an open SQLite txn."""
    norm = normalize_ticker(ticker)
    sec = sector.strip() or "IDX_GENERAL"
    tags = pattern_tags.strip() or "GENERAL"
    conn.execute("DELETE FROM episodic_memory WHERE id = ?", (episode_id,))
    conn.execute(
        """
        INSERT INTO episodic_memory (
            id, ticker, sector, regime_ihsg, pattern_tags,
            post_mortem_summary, outcome_label
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (episode_id, norm, sec, regime_ihsg, tags, post_mortem_summary, outcome_label),
    )
    return EpisodicCase(
        id=episode_id,
        ticker=norm,
        sector=sec,
        regime_ihsg=regime_ihsg,
        pattern_tags=tags,
        post_mortem_summary=post_mortem_summary,
        outcome_label=outcome_label,
    )


def record_trade_post_mortem(
    db_path: Path,
    *,
    episode_id: str,
    ticker: str,
    regime_ihsg: str,
    outcome_label: str,
    entry_price: float,
    exit_price: float,
    net_pnl_pct: float,
    holding_days: int,
    sector: str = "IDX_GENERAL",
    pattern_tags: str = "",
    playbook_version_id: str = "v1.0.0",
    soft_risk_veto: str = "N/A",
    custom_summary: str | None = None,
) -> EpisodicCase:
    """Build (if needed) and idempotently persist an episodic post-mortem into SQLite FTS5."""
    summary = (
        custom_summary.strip()
        if custom_summary and custom_summary.strip()
        else build_post_mortem_summary(
            ticker=ticker,
            regime_ihsg=regime_ihsg,
            outcome_label=outcome_label,
            entry_price=entry_price,
            exit_price=exit_price,
            net_pnl_pct=net_pnl_pct,
            holding_days=holding_days,
            pattern_tags=pattern_tags,
            playbook_version_id=playbook_version_id,
            soft_risk_veto=soft_risk_veto,
        )
    )
    with db_session(db_path) as conn:
        return record_trade_post_mortem_on_conn(
            conn,
            episode_id=episode_id,
            ticker=ticker,
            sector=sector,
            regime_ihsg=regime_ihsg,
            pattern_tags=pattern_tags,
            outcome_label=outcome_label,
            post_mortem_summary=summary,
        )


def retrieve_similar_episodes(
    db_path: Path,
    *,
    ticker: str,
    regime_ihsg: str,
    pattern_tags: str = "",
    sector: str = "",
    limit: int = 5,
) -> list[EpisodicCase]:
    """Query SQLite FTS5 episodic_memory ordered by BM25 similarity (max 5 items)."""
    clamped_limit = max(1, min(limit, 5))
    query = build_fts5_or_query(
        [normalize_ticker(ticker), regime_ihsg, pattern_tags, sector]
    )
    if not query:
        return []

    with db_session(db_path) as conn:
        rows = search_episodic_memory(conn, query, limit=clamped_limit)

    return [EpisodicCase.model_validate(row) for row in rows]


def format_few_shot_rag_block(
    cases: Sequence[EpisodicCase],
    max_chars: int = 1600,
) -> str:
    """Format retrieved episodic cases into a compact prompt block within max_chars."""
    if not cases:
        return ""

    lines: list[str] = []
    total_len = 0
    for idx, case in enumerate(cases, start=1):
        line = (
            f"{idx}. [{case.outcome_label}] {case.ticker} | "
            f"Rezim: {case.regime_ihsg} | Pola: {case.pattern_tags} | "
            f"Pelajaran: {case.post_mortem_summary}"
        )
        added = len(line) + (1 if lines else 0)
        if lines and total_len + added > max_chars:
            break
        if not lines and len(line) > max_chars:
            lines.append(line[: max_chars - 3].rstrip() + "...")
            break
        lines.append(line)
        total_len += added

    return "\n".join(lines)
