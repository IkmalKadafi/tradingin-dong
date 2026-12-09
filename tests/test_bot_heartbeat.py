from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

from hermes_idx.bot.heartbeat import (
    collect_heartbeat_report,
    format_heartbeat_message,
    send_telegram_message,
    send_telegram_photo,
)
from hermes_idx.bot.telegram_bot import handle_bot_command, is_manual_paused
from hermes_idx.config import load_settings
from hermes_idx.db.database import init_db
from hermes_idx.market.ihsg_chart import (
    build_plain_indonesian_summary,
    render_ihsg_chart_from_df,
)
from hermes_idx.market.ihsg_regime import IhsgRegimeResult
from hermes_idx.news.ihsg_sentiment import IhsgSentimentResult

WIB = ZoneInfo("Asia/Jakarta")


def test_telegram_command_pause_resume_and_status(tmp_path: Path) -> None:
    db_path = tmp_path / "bot_state.db"
    init_db(db_path)

    assert is_manual_paused(db_path) is False

    ok_pause, msg_pause = handle_bot_command("/pause", "12345", "12345", db_path)
    assert ok_pause is True
    assert "PAUSED" in msg_pause
    assert is_manual_paused(db_path) is True

    ok_status, msg_status = handle_bot_command("/status", "12345", "12345", db_path)
    assert ok_status is True
    assert "PAUSED" in msg_status

    ok_resume, msg_resume = handle_bot_command("/resume", "12345", "12345", db_path)
    assert ok_resume is True
    assert "ACTIVE" in msg_resume or "RESUMED" in msg_resume
    assert is_manual_paused(db_path) is False


def test_telegram_command_rejects_unauthorized_chat(tmp_path: Path) -> None:
    db_path = tmp_path / "bot_auth.db"
    init_db(db_path)

    ok, msg = handle_bot_command("/pause", "99999", "12345", db_path)
    assert ok is False
    assert "Unauthorized" in msg
    assert is_manual_paused(db_path) is False


def test_collect_and_format_heartbeat_contains_all_bab5_sections(
    monkeypatch,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "hb.db"
    init_db(db_path)
    monkeypatch.setenv("DB_PATH", str(db_path))
    settings = load_settings(config_path=Path("config/config.json"), env_file=None)

    mock_regime = IhsgRegimeResult(
        regime="BULLISH",
        close=7350.0,
        change_pct=0.85,
        ma20=7280.0,
        ma50=7150.0,
        ma20_slope_pct=0.42,
        as_of="2026-12-08",
    )
    mock_sentiment = IhsgSentimentResult(
        score=0.40,
        key_takeaway="Aksi beli asing menopang rebound IHSG <kuat> & selektif.",
        summary="Positif moderat ditopang saham perbankan.",
        catalysts=["Inflow perbankan", "Rupiah stabil"],
        risk_watch=["Data inflasi AS"],
        action_stance="Selektif buy on weakness.",
        headlines_used=5,
        llm_offline=False,
    )

    report = collect_heartbeat_report(
        settings=settings,
        now_wib=datetime(2026, 12, 8, 8, 20, tzinfo=WIB),
        regime_fetcher=lambda: mock_regime,
        sentiment_fetcher=lambda: mock_sentiment,
    )
    text = format_heartbeat_message(report)

    assert "<b>HERMES-IDX DAILY BRIEFING</b>" in text
    assert "MB" in text
    assert "ACTIVE" in text
    assert "1000/1000" in text
    assert "600/600" in text
    assert "BULLISH" in text
    assert "+0.40" in text
    assert "&lt;kuat&gt; &amp; selektif" in text
    assert "Inflow perbankan" in text
    assert "Data inflasi AS" in text
    assert "Selektif buy on weakness." in text


def test_send_telegram_message_uses_bot_api() -> None:
    captured_payload: dict[str, str] = {}

    def ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == "https://api.telegram.org/botTEST_TOKEN/sendMessage"
        import json

        captured_payload.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True})

    sent = send_telegram_message(
        bot_token="TEST_TOKEN",
        chat_id="12345",
        text="hello",
        transport=httpx.MockTransport(ok_handler),
    )
    assert sent is True
    assert captured_payload == {"chat_id": "12345", "text": "hello", "parse_mode": "HTML"}

    def fail_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"ok": False})

    failed = send_telegram_message(
        bot_token="TEST_TOKEN",
        chat_id="12345",
        text="hello",
        transport=httpx.MockTransport(fail_handler),
    )
    assert failed is False


def test_send_telegram_photo_and_render_ihsg_chart(tmp_path: Path) -> None:
    import pandas as pd

    dates = pd.date_range("2026-09-01", periods=60, freq="B")
    df = pd.DataFrame(
        {
            "Open": [7000.0 + i * 5 for i in range(60)],
            "High": [7025.0 + i * 5 for i in range(60)],
            "Low": [6980.0 + i * 5 for i in range(60)],
            "Close": [7010.0 + i * 5 for i in range(60)],
            "Volume": [100_000_000 + i * 1_000_000 for i in range(60)],
        },
        index=dates,
    )
    chart_path = tmp_path / "ihsg.png"
    rendered = render_ihsg_chart_from_df(
        df=df,
        output_path=chart_path,
        regime="BULLISH",
        close=7305.0,
        change_pct=0.45,
        sentiment_score=0.40,
    )
    assert rendered.is_file()
    assert rendered.stat().st_size > 1024

    def photo_handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == "https://api.telegram.org/botTEST_TOKEN/sendPhoto"
        assert b"ihsg.png" in request.content
        return httpx.Response(200, json={"ok": True})

    ok = send_telegram_photo(
        bot_token="TEST_TOKEN",
        chat_id="12345",
        photo_path=rendered,
        caption="<b>IHSG</b>",
        transport=httpx.MockTransport(photo_handler),
    )
    assert ok is True


def test_build_plain_indonesian_summary_variants() -> None:
    bearish_below = build_plain_indonesian_summary("BEARISH", 5200.0, 5300.0, 5400.0, -0.3)
    assert "uang tunai" in bearish_below

    bearish_bounce = build_plain_indonesian_summary("BEARISH", 5350.0, 5300.0, 5425.0, -0.4)
    assert "bangkit tipis" in bearish_bounce
    assert "negatif" in bearish_bounce

    sideways = build_plain_indonesian_summary("SIDEWAYS", 5400.0, 5390.0, 5380.0, 0.0)
    assert "naik-turun datar" in sideways

    bullish = build_plain_indonesian_summary("BULLISH", 5600.0, 5500.0, 5350.0, 0.5)
    assert "sehat dan naik" in bullish
    assert "mendukung" in bullish
