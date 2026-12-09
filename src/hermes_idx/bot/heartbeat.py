"""Daily 08.20 WIB Heartbeat telemetry collector, HTML formatter, and Telegram sender."""

import html
import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import psutil
from pydantic import BaseModel, Field

from hermes_idx.bot.telegram_bot import get_circuit_breaker_status, is_manual_paused
from hermes_idx.clients.idx_edge import get_idx_edge_remaining_quota
from hermes_idx.clients.zapi import get_zapi_usage_summary
from hermes_idx.config import Settings
from hermes_idx.db.database import init_db
from hermes_idx.market.holidays import is_idx_trading_day
from hermes_idx.market.ihsg_regime import IhsgRegimeResult, fetch_ihsg_regime
from hermes_idx.news.ihsg_sentiment import IhsgSentimentResult, get_ihsg_sentiment

WIB = ZoneInfo("Asia/Jakarta")
logger = logging.getLogger(__name__)


class HeartbeatReport(BaseModel):
    """Structured snapshot of server health, quotas, and IHSG macro state."""

    timestamp_wib: str
    trading_day: bool
    ram_used_mb: int
    ram_total_mb: int
    ram_percent: float
    manual_paused: bool
    circuit_breaker_status: str
    idx_edge_remaining: int
    idx_edge_daily_quota: int
    zapi_daily_used: int
    zapi_daily_cap: int
    zapi_monthly_remaining: int
    zapi_monthly_quota: int
    ihsg_regime: str
    ihsg_close: float | None = None
    ihsg_change_pct: float | None = None
    ihsg_ma20: float | None = None
    ihsg_ma50: float | None = None
    ihsg_sentiment_score: float | None = None
    ihsg_key_takeaway: str = ""
    ihsg_sentiment_note: str = ""
    ihsg_catalysts: list[str] = Field(default_factory=list)
    ihsg_risk_watch: list[str] = Field(default_factory=list)
    ihsg_action_stance: str = ""
    llm_offline: bool = False


def collect_heartbeat_report(
    settings: Settings,
    now_wib: datetime | None = None,
    regime_fetcher: Callable[[], IhsgRegimeResult] | None = None,
    sentiment_fetcher: Callable[[], IhsgSentimentResult] | None = None,
) -> HeartbeatReport:
    """Gather system RAM, bot state, API quotas, IHSG regime, and sentiment."""
    dt = now_wib or datetime.now(WIB)
    db_path = settings.env.db_path
    init_db(db_path)

    mem = psutil.virtual_memory()
    ram_used_mb = int(mem.used / (1024 * 1024))
    ram_total_mb = int(mem.total / (1024 * 1024))

    paused = is_manual_paused(db_path)
    cb_status = get_circuit_breaker_status(db_path)

    idx_remaining = get_idx_edge_remaining_quota(
        db_path,
        daily_quota=settings.app.idx_edge_daily_quota,
        now_wib=dt,
    )
    zapi_summary = get_zapi_usage_summary(
        db_path,
        daily_cap=settings.app.zapi_daily_hard_cap,
        monthly_quota=settings.app.zapi_monthly_quota,
        now_wib=dt,
    )

    ihsg_regime = "UNAVAILABLE"
    ihsg_close: float | None = None
    ihsg_change_pct: float | None = None
    ihsg_ma20: float | None = None
    ihsg_ma50: float | None = None
    try:
        regime_res = (
            regime_fetcher()
            if regime_fetcher is not None
            else fetch_ihsg_regime(db_path, cache_ttl_seconds=3600)
        )
        ihsg_regime = regime_res.regime
        ihsg_close = regime_res.close
        ihsg_change_pct = regime_res.change_pct
        ihsg_ma20 = regime_res.ma20
        ihsg_ma50 = regime_res.ma50
    except (OSError, RuntimeError, ValueError, TimeoutError, KeyError) as exc:
        logger.warning("Failed to fetch IHSG regime for heartbeat: %s", exc)

    sentiment_score: float | None = None
    key_takeaway = ""
    sentiment_note = ""
    catalysts: list[str] = []
    risk_watch: list[str] = []
    action_stance = ""
    llm_offline = True
    try:
        sentiment_res = (
            sentiment_fetcher()
            if sentiment_fetcher is not None
            else get_ihsg_sentiment(
                db_path=db_path,
                api_key=settings.env.gemini_api_key,
                cache_ttl_seconds=3600,
                model=settings.app.gemini_model,
                fallback_models=settings.app.gemini_fallback_models,
            )
        )
        sentiment_score = sentiment_res.score
        key_takeaway = sentiment_res.key_takeaway
        sentiment_note = sentiment_res.summary
        catalysts = list(sentiment_res.catalysts)
        risk_watch = list(sentiment_res.risk_watch)
        action_stance = sentiment_res.action_stance
        llm_offline = sentiment_res.llm_offline
    except (OSError, RuntimeError, ValueError, TimeoutError, KeyError) as exc:
        logger.warning("Failed to fetch IHSG sentiment for heartbeat: %s", exc)
        sentiment_note = f"[LLM_OFFLINE] {exc}"

    return HeartbeatReport(
        timestamp_wib=dt.strftime("%Y-%m-%d %H:%M WIB"),
        trading_day=is_idx_trading_day(dt),
        ram_used_mb=ram_used_mb,
        ram_total_mb=ram_total_mb,
        ram_percent=round(float(mem.percent), 1),
        manual_paused=paused,
        circuit_breaker_status=cb_status,
        idx_edge_remaining=idx_remaining,
        idx_edge_daily_quota=settings.app.idx_edge_daily_quota,
        zapi_daily_used=zapi_summary.daily_used,
        zapi_daily_cap=settings.app.zapi_daily_hard_cap,
        zapi_monthly_remaining=zapi_summary.monthly_remaining,
        zapi_monthly_quota=settings.app.zapi_monthly_quota,
        ihsg_regime=ihsg_regime,
        ihsg_close=ihsg_close,
        ihsg_change_pct=ihsg_change_pct,
        ihsg_ma20=ihsg_ma20,
        ihsg_ma50=ihsg_ma50,
        ihsg_sentiment_score=sentiment_score,
        ihsg_key_takeaway=key_takeaway,
        ihsg_sentiment_note=sentiment_note,
        ihsg_catalysts=catalysts,
        ihsg_risk_watch=risk_watch,
        ihsg_action_stance=action_stance,
        llm_offline=llm_offline,
    )


def _regime_badge(regime: str) -> tuple[str, str]:
    if regime == "BULLISH":
        return "🟢 BULLISH", "Breakout & Buy on Weakness normal."
    if regime == "SIDEWAYS":
        return "🟡 SIDEWAYS", "Perketat konfluensi & target TP konservatif."
    if regime == "BEARISH":
        return "🔴 BEARISH", "Mode defensif (selektif / utamakan cash)."
    return f"⚪ {regime}", "Data rezim tidak tersedia."


def _sentiment_label(score: float) -> str:
    if score >= 0.2:
        return "Bullish"
    if score <= -0.2:
        return "Bearish"
    return "Netral"


def format_heartbeat_message(report: HeartbeatReport) -> str:
    """Format HeartbeatReport into a structured Telegram HTML briefing."""
    esc = html.escape
    bot_state = "PAUSED" if report.manual_paused else "ACTIVE"
    trading_label = "YA" if report.trading_day else "TIDAK"
    regime_badge, playbook_stance = _regime_badge(report.ihsg_regime)

    lines: list[str] = [
        "📊 <b>HERMES-IDX DAILY BRIEFING</b>",
        f"🕒 {esc(report.timestamp_wib)}  |  Hari Bursa: <b>{trading_label}</b>",
        "",
        "📈 <b>KONDISI IHSG (^JKSE)</b>",
        f"• Rezim: <b>{esc(regime_badge)}</b>",
    ]

    if report.ihsg_close is not None and report.ihsg_change_pct is not None:
        lines.append(
            f"• Harga: <b>{report.ihsg_close:,.2f}</b> ({report.ihsg_change_pct:+.2f}%)"
        )
    if report.ihsg_ma20 is not None and report.ihsg_ma50 is not None:
        lines.append(
            f"• Tren MA: MA20 <code>{report.ihsg_ma20:,.2f}</code> | MA50 <code>{report.ihsg_ma50:,.2f}</code>"
        )
    lines.append(f"• Mode Playbook: {esc(playbook_stance)}")

    lines.extend(["", "🗞 <b>ANALISA SENTIMEN BERITA</b>"])
    if report.ihsg_sentiment_score is not None and not report.llm_offline:
        sent_label = _sentiment_label(report.ihsg_sentiment_score)
        lines.append(
            f"• Skor: <b>{report.ihsg_sentiment_score:+.2f}</b> ({sent_label})"
        )
        if report.ihsg_key_takeaway:
            lines.append(f"• <b>Inti:</b> {esc(report.ihsg_key_takeaway)}")
        if report.ihsg_sentiment_note:
            lines.append(f"• <b>Analisa:</b> {esc(report.ihsg_sentiment_note)}")
        if report.ihsg_catalysts:
            lines.append("• <b>Katalis Utama:</b>")
            for item in report.ihsg_catalysts[:4]:
                lines.append(f"  - {esc(item)}")
        if report.ihsg_risk_watch:
            lines.append("• <b>Waspadai:</b>")
            for risk in report.ihsg_risk_watch[:2]:
                lines.append(f"  - {esc(risk)}")
        if report.ihsg_action_stance:
            lines.append(f"• <b>Sikap Hari Ini:</b> {esc(report.ihsg_action_stance)}")
    else:
        note = report.ihsg_sentiment_note or "[LLM_OFFLINE]"
        lines.append(f"• Skor: <b>N/A</b> | {esc(note)}")

    lines.extend(
        [
            "",
            "⚙️ <b>SISTEM &amp; KUOTA</b>",
            f"• RAM: {report.ram_used_mb}/{report.ram_total_mb} MB ({report.ram_percent:.1f}%)",
            f"• Bot: <b>{bot_state}</b> | Circuit Breaker: <b>{esc(report.circuit_breaker_status)}</b>",
            f"• IDX Edge: <code>{report.idx_edge_remaining}/{report.idx_edge_daily_quota}</code>",
            (
                f"• Zapi: Harian <code>{report.zapi_daily_used}/{report.zapi_daily_cap}</code> | "
                f"Bulanan <code>{report.zapi_monthly_remaining}/{report.zapi_monthly_quota}</code>"
            ),
        ]
    )
    return "\n".join(lines)


def send_telegram_message(
    bot_token: str,
    chat_id: str,
    text: str,
    parse_mode: str | None = "HTML",
    timeout: float = 15.0,
    transport: httpx.BaseTransport | None = None,
) -> bool:
    """Send a text message via Telegram Bot API sendMessage."""
    if not bot_token or not chat_id:
        return False

    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload: dict[str, str] = {"chat_id": chat_id, "text": text}
    if parse_mode is not None:
        payload["parse_mode"] = parse_mode

    try:
        with httpx.Client(timeout=timeout, transport=transport) as client:
            response = client.post(url, json=payload)
        return response.status_code == 200
    except httpx.HTTPError:
        return False


def send_telegram_photo(
    bot_token: str,
    chat_id: str,
    photo_path: Path,
    caption: str = "",
    parse_mode: str | None = "HTML",
    timeout: float = 20.0,
    transport: httpx.BaseTransport | None = None,
) -> bool:
    """Send an image PNG with optional caption via Telegram Bot API sendPhoto."""
    if not bot_token or not chat_id or not photo_path.is_file():
        return False

    url = f"https://api.telegram.org/bot{bot_token}/sendPhoto"
    data: dict[str, str] = {"chat_id": chat_id}
    if caption:
        data["caption"] = caption
    if parse_mode is not None:
        data["parse_mode"] = parse_mode

    try:
        with photo_path.open("rb") as photo_file:
            files = {"photo": (photo_path.name, photo_file, "image/png")}
            with httpx.Client(timeout=timeout, transport=transport) as client:
                response = client.post(url, data=data, files=files)
        return response.status_code == 200
    except httpx.HTTPError:
        return False
