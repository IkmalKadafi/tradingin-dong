import json
from pathlib import Path

import httpx
import pandas as pd

from hermes_idx.bot.signal_formatter import (
    deliver_signal_to_telegram,
    format_eod_watchlist_summary,
    format_signal_message,
)
from hermes_idx.market.stock_chart import render_stock_chart_from_df
from hermes_idx.reasoning.confluence import SignalDecision
from hermes_idx.reasoning.schemas import (
    EquityResearchOutput,
    MacroStrategyOutput,
    QuantResearchOutput,
    RiskAnalysisOutput,
    Stage2MultiLensOutput,
)


def _make_stock_df(bars: int = 60) -> pd.DataFrame:
    dates = pd.date_range("2026-09-01", periods=bars, freq="B")
    closes = [9000.0 + i * 8.5 for i in range(bars)]
    opens = [c - 20.0 for c in closes]
    highs = [c + 30.0 for c in closes]
    lows = [o - 25.0 for o in opens]
    vols = [5_000_000.0 * (1.4 if i == bars - 1 else 1.0) for i in range(bars)]
    return pd.DataFrame(
        {
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": closes,
            "Volume": vols,
        },
        index=dates,
    )


def _sample_decision(
    action: str = "BUY",
    llm_offline: bool = False,
) -> SignalDecision:
    analysis = (
        None
        if llm_offline
        else Stage2MultiLensOutput(
            equity=EquityResearchOutput(
                fundamental_bias="BULLISH",
                valuation_note="ROE & laba tumbuh solid <aman>.",
                key_catalysts=["Ekspansi kredit digital", "Dividen stabil"],
                equity_score=80.0,
            ),
            macro=MacroStrategyOutput(
                ihsg_regime="BULLISH",
                ihsg_sentiment_score=0.35,
                sector_flow_status="Inflow perbankan",
                macro_bias="RISK_ON",
                tp_aggressiveness_mode="NORMAL",
            ),
            quant=QuantResearchOutput(
                trend_structure="UPTREND_BREAKOUT",
                volatility_risk="MEDIUM",
                seasonality_winrate=66.0,
                broker_flow_verdict="ACCUMULATION",
                quant_score=82.0,
            ),
            risk=RiskAnalysisOutput(
                bear_case_reasons=["Profit taking area 9.900"],
                early_warning_signals=["Volume mengecil jika gagal bertahan"],
                invalidation_price=9275.0,
                retail_hype_flag=False,
                soft_risk_veto="APPROVE",
            ),
            plain_summary_id="Saham BBCA breakout sehat dengan dukungan aliran dana & berita positif.",
        )
    )
    return SignalDecision(
        ticker="BBCA",
        action=action,  # type: ignore[arg-type]
        entry_price=9500,
        tp1=9900,
        sl=9275,
        rr_ratio=1.78,
        pillars_agreed=0 if llm_offline else 3,
        pillar_names=[] if llm_offline else ["QUANT", "BROKER_FLOW_EOD", "EQUITY_SENTIMENT"],
        soft_risk_veto="N/A" if llm_offline else "APPROVE",
        blocked_by_reason="LLM_OFFLINE_WAIT" if llm_offline else None,
        llm_offline=llm_offline,
        playbook_version_id="v1.0.0",
        model_version="gemini-3.5-flash-lite",
        summary_id="[LLM_OFFLINE] Analisa Gemini tidak tersedia." if llm_offline else "Saham BBCA breakout sehat.",
        analysis=analysis,
    )


def test_render_stock_chart_creates_valid_png(tmp_path: Path) -> None:
    df = _make_stock_df()
    out_path = tmp_path / "BBCA_signal.png"

    rendered = render_stock_chart_from_df(
        df=df,
        output_path=out_path,
        ticker="BBCA",
        action="BUY",
        entry_price=9500,
        tp1=9900,
        sl=9275,
        rr_ratio=1.78,
        ihsg_regime="BULLISH",
        pillars_agreed=3,
        playbook_version_id="v1.0.0",
    )

    assert rendered.is_file()
    assert rendered.stat().st_size > 10_000


def test_format_signal_message_buy_wait_and_llm_offline() -> None:
    buy_msg = format_signal_message(
        decision=_sample_decision(action="BUY", llm_offline=False),
        ihsg_regime="BULLISH",
        scan_phase="EOD",
        as_of_wib="2026-12-09 18:00 WIB",
    )
    assert "BBCA" in buy_msg
    assert "9,500" in buy_msg
    assert "9,900" in buy_msg
    assert "9,275" in buy_msg
    assert "1 : 1.78" in buy_msg
    assert "v1.0.0" in buy_msg
    assert "&lt;aman&gt;" in buy_msg
    assert "&amp;" in buy_msg

    offline_msg = format_signal_message(
        decision=_sample_decision(action="WAIT", llm_offline=True),
        ihsg_regime="SIDEWAYS",
        scan_phase="INTRADAY",
        as_of_wib="2026-12-09 10:30 WIB",
    )
    assert "[LLM_OFFLINE]" in offline_msg
    assert "WAIT" in offline_msg


def test_deliver_signal_to_telegram_handles_short_and_long_captions(
    tmp_path: Path,
) -> None:
    png = tmp_path / "dummy.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 128)

    short_paths: list[str] = []

    def short_handler(request: httpx.Request) -> httpx.Response:
        short_paths.append(request.url.path)
        return httpx.Response(200, json={"ok": True})

    ok_short = deliver_signal_to_telegram(
        bot_token="TEST_TOKEN",
        chat_id="12345",
        message="<b>BBCA BUY</b>",
        chart_path=png,
        ticker="BBCA",
        action="BUY",
        transport=httpx.MockTransport(short_handler),
    )
    assert ok_short is True
    assert short_paths == ["/botTEST_TOKEN/sendPhoto"]

    long_calls: list[tuple[str, str]] = []

    def long_handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8", errors="ignore")
        if request.url.path.endswith("/sendMessage"):
            payload = json.loads(body)
            long_calls.append(("sendMessage", payload["text"]))
        else:
            long_calls.append(("sendPhoto", ""))
        return httpx.Response(200, json={"ok": True})

    long_msg = "<b>BBCA</b> " + ("detail analisa " * 100)
    assert len(long_msg) > 1024

    ok_long = deliver_signal_to_telegram(
        bot_token="TEST_TOKEN",
        chat_id="12345",
        message=long_msg,
        chart_path=png,
        ticker="BBCA",
        action="BUY",
        transport=httpx.MockTransport(long_handler),
    )
    assert ok_long is True
    assert [c[0] for c in long_calls] == ["sendPhoto", "sendMessage"]


def test_format_eod_watchlist_summary_consolidates_wait_signals() -> None:
    d1 = _sample_decision(action="WAIT", llm_offline=False)
    d2 = _sample_decision(action="WAIT", llm_offline=True).model_copy(
        update={"ticker": "BMRI"}
    )
    summary = format_eod_watchlist_summary(
        decisions=[d1, d2],
        ihsg_regime="BEARISH",
        as_of_wib="2026-12-09 18:00 WIB",
    )
    assert "RINGKASAN WATCHLIST EOD" in summary
    assert "BBCA.JK" in summary
    assert "BMRI.JK" in summary
    assert "/deepdive KODE" in summary
