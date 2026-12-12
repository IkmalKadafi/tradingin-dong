"""Telegram HTML formatter and photo/text delivery for stock signals (FR-04/FR-06)."""

import html
from collections.abc import Sequence
from pathlib import Path

import httpx

from hermes_idx.bot.heartbeat import send_telegram_message, send_telegram_photo
from hermes_idx.reasoning.confluence import SignalDecision


def format_signal_message(
    decision: SignalDecision,
    ihsg_regime: str,
    scan_phase: str,
    as_of_wib: str,
    orderbook_line: str | None = None,
    retail_risk_line: str | None = None,
) -> str:
    """Format SignalDecision into a clean, beginner-friendly Telegram HTML card."""
    esc = html.escape
    is_buy = decision.action == "BUY"
    badge = "🟢 <b>SINYAL PELUANG BELI (BUY)</b>" if is_buy else "🟡 <b>PANTAU DULU (WAIT)</b>"

    tp_pct = (
        (decision.tp1 - decision.entry_price) / decision.entry_price * 100.0
        if decision.entry_price
        else 0.0
    )
    sl_pct = (
        (decision.sl - decision.entry_price) / decision.entry_price * 100.0
        if decision.entry_price
        else 0.0
    )

    lines: list[str] = [
        f"{badge} — <b>{esc(decision.ticker)}.JK</b>",
        f"🕒 {esc(as_of_wib)}  |  Fase: <b>{esc(scan_phase)}</b>  |  IHSG: <b>{esc(ihsg_regime)}</b>",
        "",
        "💰 <b>RENCANA HARGA (FR-09)</b>",
        f"• Area Beli (Entry): <code>Rp {decision.entry_price:,}</code>",
        f"• Target Untung (TP1): <code>Rp {decision.tp1:,}</code> (<b>{tp_pct:+.1f}%</b>)",
        f"• Batas Rugi (SL): <code>Rp {decision.sl:,}</code> (<b>{sl_pct:+.1f}%</b>)",
        f"• Rasio Untung vs Rugi: <b>1 : {decision.rr_ratio:.2f}</b>",
    ]

    if decision.llm_offline:
        raw_note = decision.summary_id.removeprefix("[LLM_OFFLINE]").strip()
        note = raw_note or "Analisa Gemini sedang tidak tersedia."
        lines.extend(
            [
                "",
                "🤖 <b>STATUS ANALISA AI</b>",
                f"• <b>[LLM_OFFLINE]</b> {esc(note)}",
            ]
        )
    elif decision.analysis is not None:
        a = decision.analysis
        pillar_label = ", ".join(decision.pillar_names) if decision.pillar_names else "-"
        lines.extend(
            [
                "",
                "🧠 <b>RINGKASAN 4 LENSA ANALISIS</b>",
                f"• <b>Inti:</b> {esc(a.plain_summary_id)}",
                f"• <b>Konfluensi:</b> {decision.pillars_agreed}/3 pilar ({esc(pillar_label)}) | Risk Veto: <b>{esc(decision.soft_risk_veto)}</b>",
                f"• <b>Fundamental ({a.equity.equity_score:.0f}/100):</b> {esc(a.equity.valuation_note)}",
                f"• <b>Teknikal &amp; Bandar ({a.quant.quant_score:.0f}/100):</b> {esc(a.quant.trend_structure)} | Broker EOD: <b>{esc(a.quant.broker_flow_verdict)}</b>",
            ]
        )
        if a.equity.key_catalysts:
            lines.append("• <b>Katalis Berita:</b>")
            for cat in a.equity.key_catalysts[:3]:
                lines.append(f"  - {esc(cat)}")
        if a.risk.bear_case_reasons:
            lines.append("• <b>Catatan Risiko:</b>")
            for r in a.risk.bear_case_reasons[:2]:
                lines.append(f"  - {esc(r)}")

    if decision.blocked_by_reason and not decision.llm_offline:
        lines.append(f"• <b>Alasan Ditahan:</b> <code>{esc(decision.blocked_by_reason)}</code>")

    if orderbook_line or retail_risk_line:
        lines.extend(["", "📘 <b>VERIFIKASI ORDER BOOK &amp; RITEL</b>"])
        if orderbook_line:
            lines.append(f"• <b>Order Book:</b> {esc(orderbook_line)}")
        if retail_risk_line:
            lines.append(f"• <b>Stream Ritel:</b> {esc(retail_risk_line)}")

    lines.extend(
        [
            "",
            f"📌 <i>Playbook: {esc(decision.playbook_version_id)} | Model: {esc(decision.model_version)}</i>",
            "⚠️ <i>Co-Pilot Read-Only: cek bid/offer terakhir di aplikasi sekuritas sebelum order.</i>",
        ]
    )
    return "\n".join(lines)


def deliver_signal_to_telegram(
    bot_token: str,
    chat_id: str,
    message: str,
    chart_path: Path | None,
    ticker: str,
    action: str,
    transport: httpx.BaseTransport | None = None,
) -> bool:
    """Deliver signal HTML message + optional stock chart PNG to Telegram."""
    if chart_path is not None and chart_path.is_file():
        if len(message) <= 1024:
            return send_telegram_photo(
                bot_token=bot_token,
                chat_id=chat_id,
                photo_path=chart_path,
                caption=message,
                parse_mode="HTML",
                transport=transport,
            )
        short_caption = f"📊 <b>{html.escape(ticker)}.JK — {html.escape(action)}</b>"
        photo_ok = send_telegram_photo(
            bot_token=bot_token,
            chat_id=chat_id,
            photo_path=chart_path,
            caption=short_caption,
            parse_mode="HTML",
            transport=transport,
        )
        msg_ok = send_telegram_message(
            bot_token=bot_token,
            chat_id=chat_id,
            text=message,
            parse_mode="HTML",
            transport=transport,
        )
        return photo_ok and msg_ok

    return send_telegram_message(
        bot_token=bot_token,
        chat_id=chat_id,
        text=message,
        parse_mode="HTML",
        transport=transport,
    )


def format_eod_watchlist_summary(
    decisions: Sequence[SignalDecision],
    ihsg_regime: str,
    as_of_wib: str,
) -> str:
    """Consolidate WAIT watchlist decisions into 1 compact Telegram HTML summary."""
    esc = html.escape
    lines: list[str] = [
        "📋 <b>RINGKASAN WATCHLIST EOD (MODE PANTAU / WAIT)</b>",
        f"🕒 {esc(as_of_wib)}  |  IHSG: <b>{esc(ihsg_regime)}</b>  |  Kandidat: <b>{len(decisions)}</b>",
        "",
    ]

    for idx, dec in enumerate(decisions, start=1):
        reason = dec.blocked_by_reason or "WAIT"
        summary = (
            dec.analysis.plain_summary_id
            if dec.analysis is not None
            else (dec.summary_id or "[LLM_OFFLINE]")
        )
        short_sum = summary[:170] + "..." if len(summary) > 173 else summary
        lines.extend(
            [
                (
                    f"<b>{idx}. {esc(dec.ticker)}.JK</b> — Entry <code>Rp {dec.entry_price:,}</code> | "
                    f"TP1 <code>Rp {dec.tp1:,}</code> | SL <code>Rp {dec.sl:,}</code> (R:R 1:{dec.rr_ratio:.2f})"
                ),
                f"   • Status: <code>{esc(reason)}</code> | {esc(short_sum)}",
            ]
        )

    lines.extend(
        [
            "",
            "💡 <i>Ingin lihat peta grafik &amp; analisa penuh 1 saham? Kirim:</i> <code>/deepdive KODE</code>",
        ]
    )
    return "\n".join(lines)
