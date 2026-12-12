"""CLI runner for FR-02 EOD Deep Scan + Stage 2 Reasoning + Telegram Signal Delivery."""

import argparse
import logging
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from hermes_idx.bot.heartbeat import send_telegram_message
from hermes_idx.bot.signal_formatter import (
    deliver_signal_to_telegram,
    format_eod_watchlist_summary,
    format_signal_message,
)
from hermes_idx.clients.idx_edge import IdxEdgeClient
from hermes_idx.clients.orderbook import fetch_pre_signal_orderbook
from hermes_idx.clients.zapi import ZapiClient
from hermes_idx.config import load_settings
from hermes_idx.db.database import init_db
from hermes_idx.market.gatekeeper import (
    evaluate_gatekeeper,
    fetch_daily_board_snapshot,
    normalize_ticker,
)
from hermes_idx.market.ihsg_regime import fetch_ihsg_regime
from hermes_idx.market.stock_chart import render_stock_chart_subprocess
from hermes_idx.news.emitter_news import fetch_emitter_news
from hermes_idx.news.ihsg_sentiment import get_ihsg_sentiment
from hermes_idx.paper.portfolio import open_paper_position
from hermes_idx.pipelines.eod_scan import (
    fetch_history_ohlcv,
    fetch_screener_tickers,
    run_eod_deep_scan,
)
from hermes_idx.reasoning.confluence import SignalDecision, evaluate_confluence
from hermes_idx.reasoning.schemas import Stage2Result
from hermes_idx.reasoning.stage2_engine import (
    load_playbook_version,
    run_stage2_reasoning,
)
from hermes_idx.screener.stage1 import Stage1Candidate
from hermes_idx.screener.technicals import compute_technical_snapshot

WIB = ZoneInfo("Asia/Jakarta")
MAX_EOD_OB_CHECKS = 3
DEFAULT_UNIVERSE = ("BBCA", "BBRI", "BMRI", "TLKM", "ASII", "ICBP", "UNTR", "ADRO", "INDF", "PGAS")
logger = logging.getLogger(__name__)


def _fetch_universe_ohlcv(
    tickers: list[str],
    idx_client: IdxEdgeClient | None,
) -> dict[str, pd.DataFrame]:
    result: dict[str, pd.DataFrame] = {}
    for raw in tickers:
        norm = normalize_ticker(raw)
        if idx_client is not None:
            df_idx = fetch_history_ohlcv(norm, idx_client)
            if df_idx is not None and len(df_idx) >= 50:
                result[norm] = df_idx
                continue
        try:
            df = yf.Ticker(f"{norm}.JK").history(period="6mo", interval="1d")
            if not df.empty:
                result[norm] = df
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            logger.warning("Failed to fetch fallback yfinance history for %s: %s", norm, exc)
            continue
    return result


def main() -> int:
    """Execute EOD Deep Scan, Stage 2 analysis on watchlist, and deliver signals."""
    parser = argparse.ArgumentParser(description="Run Hermes-IDX EOD Deep Scan.")
    parser.add_argument(
        "--tickers",
        default="",
        help="Comma-separated IDX tickers (default: IDX Edge screener + blue-chip universe).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print output without Telegram send or DB veto writes.")
    parser.add_argument("--force", action="store_true", help="Run even on holidays or when paused.")
    parser.add_argument("--no-chart", action="store_true", help="Skip rendering stock PNG charts.")
    parser.add_argument("--skip-llm", action="store_true", help="Skip Gemini Stage 2 calls.")
    parser.add_argument(
        "--send-wait-charts",
        action="store_true",
        help="Send individual PNG charts even for WAIT signals instead of 1 consolidated summary.",
    )
    args = parser.parse_args()

    settings = load_settings()
    db_path = settings.env.db_path
    init_db(db_path)

    now_wib = datetime.now(WIB)

    zapi_client = (
        ZapiClient(
            api_key=settings.env.zapi_api_key,
            db_path=db_path,
            base_url=settings.app.zapi_base_url,
            daily_cap=settings.app.zapi_daily_hard_cap,
            monthly_quota=settings.app.zapi_monthly_quota,
            idx_max_cost=settings.app.zapi_idx_max_cost,
            pluang_stockbit_max_cost=settings.app.zapi_pluang_stockbit_max_cost,
        )
        if settings.env.zapi_api_key
        else None
    )
    idx_client = (
        IdxEdgeClient(
            api_key=settings.env.idx_edge_api_key,
            db_path=db_path,
            base_url=settings.app.idx_edge_base_url,
            daily_quota=settings.app.idx_edge_daily_quota,
        )
        if settings.env.idx_edge_api_key
        else None
    )

    if args.tickers.strip():
        tickers = [normalize_ticker(t) for t in args.tickers.split(",") if t.strip()]
    else:
        screener_tickers = fetch_screener_tickers(idx_client) if idx_client is not None else []
        tickers = list(dict.fromkeys([*screener_tickers, *DEFAULT_UNIVERSE]))[:15]

    board = fetch_daily_board_snapshot(db_path=db_path, zapi_client=zapi_client)
    universe = _fetch_universe_ohlcv(tickers, idx_client=idx_client)

    eod_res = run_eod_deep_scan(
        universe_ohlcv=universe,
        board_snapshot=board,
        db_path=db_path,
        idx_client=idx_client,
        now_wib=now_wib,
        force=args.force,
        dry_run=args.dry_run,
    )
    if eod_res.skipped:
        print(f"[EOD_SKIPPED] {eod_res.skip_reason}")
        return 0

    watchlist = eod_res.watchlist
    if watchlist is None or not watchlist.items:
        print(
            f"[EOD_DONE] evaluated={eod_res.total_evaluated} vetoed={eod_res.vetoed_count} watchlist=0"
        )
        return 0

    ihsg = fetch_ihsg_regime(db_path, cache_ttl_seconds=3600)
    ihsg_sent = get_ihsg_sentiment(
        db_path=db_path,
        api_key="" if args.skip_llm else settings.env.gemini_api_key,
        cache_ttl_seconds=3600,
        model=settings.app.gemini_model,
        fallback_models=settings.app.gemini_fallback_models,
    )
    playbook_ver = load_playbook_version()

    print(
        f"[EOD_WATCHLIST] count={len(watchlist.items)} vetoed={eod_res.vetoed_count} "
        f"tickers={[i.ticker for i in watchlist.items]}"
    )

    as_of_wib = now_wib.strftime("%Y-%m-%d %H:%M WIB")
    wait_decisions: list[SignalDecision] = []
    ob_checks_done = 0

    for item in watchlist.items:
        df = universe.get(item.ticker)
        if df is None:
            continue

        candidate = Stage1Candidate(
            ticker=item.ticker,
            technicals=compute_technical_snapshot(df),
            gatekeeper=evaluate_gatekeeper(item.ticker, board, as_of_date=now_wib.date()),
            stage1_score=item.stage1_score,
            eod_broker_net_buy=item.eod_broker_net_buy,
        )

        if args.skip_llm:
            stage2 = Stage2Result(
                ticker=item.ticker,
                playbook_version_id=playbook_ver,
                model_version=settings.app.gemini_model,
                analysis=None,
                llm_offline=True,
                offline_note="[LLM_OFFLINE] Mode --skip-llm aktif.",
            )
        else:
            news = fetch_emitter_news(item.ticker, db_path=db_path)
            stage2 = run_stage2_reasoning(
                candidate=candidate,
                ihsg_regime=ihsg,
                ihsg_sentiment_score=ihsg_sent.score,
                news_bundle=news,
                api_key=settings.env.gemini_api_key,
                model=settings.app.gemini_model,
                fallback_models=settings.app.gemini_fallback_models,
                db_path=db_path,
            )

        decision = evaluate_confluence(
            candidate=candidate,
            stage2=stage2,
            ihsg_regime=ihsg,
            db_path=db_path,
            now_wib=now_wib,
            record_cooldown_on_buy=not args.dry_run,
            log_soft_veto=not args.dry_run,
        )

        if decision.action == "WAIT" and not args.send_wait_charts:
            wait_decisions.append(decision)
            if args.dry_run:
                print(
                    f"--- [DRY_RUN_WAIT] {item.ticker} "
                    f"({decision.blocked_by_reason or 'WAIT'}) ---"
                )
            continue

        ob_line: str | None = None
        ob_lock_flag: str | None = None
        if decision.action == "BUY":
            if ob_checks_done < MAX_EOD_OB_CHECKS:
                ob = fetch_pre_signal_orderbook(item.ticker, zapi_client)
                ob_checks_done += 1
                ob_line = ob.summary_line
                ob_lock_flag = ob.ara_arb_lock_flag
            else:
                ob_line = (
                    "[OB_SKIPPED] Kuota verifikasi order book EOD harian (3 saham) tercapai."
                )

        chart_path: Path | None = None
        if not args.no_chart:
            chart_path = render_stock_chart_subprocess(
                output_path=Path(f"data/charts/{item.ticker}_signal.png"),
                ticker=item.ticker,
                action=decision.action,
                entry_price=decision.entry_price,
                tp1=decision.tp1,
                sl=decision.sl,
                rr_ratio=decision.rr_ratio,
                ihsg_regime=ihsg.regime,
                pillars_agreed=decision.pillars_agreed,
                playbook_version_id=decision.playbook_version_id,
            )

        message = format_signal_message(
            decision=decision,
            ihsg_regime=ihsg.regime,
            scan_phase="EOD",
            as_of_wib=as_of_wib,
            orderbook_line=ob_line,
        )

        if args.dry_run:
            print(f"--- [DRY_RUN_SIGNAL] {item.ticker} ({decision.action}) ---")
            if chart_path is not None:
                print(f"[CHART_RENDERED] {chart_path}")
            print(message)
        elif settings.env.telegram_bot_token and settings.env.telegram_chat_id:
            ok = deliver_signal_to_telegram(
                bot_token=settings.env.telegram_bot_token,
                chat_id=settings.env.telegram_chat_id,
                message=message,
                chart_path=chart_path,
                ticker=item.ticker,
                action=decision.action,
            )
            if ok:
                print(f"[SIGNAL_SENT] {item.ticker} ({decision.action})")
            else:
                print(f"[SIGNAL_SEND_FAILED] {item.ticker} ({decision.action})")

        if not args.dry_run and decision.action == "BUY":
            feature_snap: dict[str, object] = {
                "candle_pattern": candidate.technicals.candle_pattern,
                "broker_flow_verdict": (
                    decision.analysis.quant.broker_flow_verdict
                    if decision.analysis is not None
                    else "ACCUMULATION"
                    if (candidate.eod_broker_net_buy or 0.0) > 0
                    else "NEUTRAL"
                ),
                "scan_phase": "EOD",
                "macro_bias": (
                    decision.analysis.macro.macro_bias
                    if decision.analysis is not None
                    else "NEUTRAL"
                ),
                "rsi14": candidate.technicals.rsi14,
                "volume_ratio": candidate.technicals.volume_ratio,
            }
            paper_res = open_paper_position(
                db_path=db_path,
                decision=decision,
                app_config=settings.app,
                scan_phase="EOD",
                ihsg_regime=ihsg.regime,
                ihsg_sentiment_score=ihsg_sent.score,
                signal_date=now_wib.strftime("%Y-%m-%d"),
                feature_snapshot=feature_snap,
                ara_arb_flag=ob_lock_flag or candidate.technicals.ara_arb_flag,
            )
            if paper_res.opened:
                print(
                    f"[PAPER_OPENED] {paper_res.ticker} "
                    f"lots={paper_res.virtual_lots} signal_id={paper_res.signal_id}"
                )
            else:
                print(f"[PAPER_SKIPPED] {paper_res.ticker} ({paper_res.reason})")

    if wait_decisions:
        summary_msg = format_eod_watchlist_summary(
            decisions=wait_decisions,
            ihsg_regime=ihsg.regime,
            as_of_wib=as_of_wib,
        )
        if args.dry_run:
            print("--- [DRY_RUN_WAIT_SUMMARY] ---")
            print(summary_msg)
        elif settings.env.telegram_bot_token and settings.env.telegram_chat_id:
            ok = send_telegram_message(
                bot_token=settings.env.telegram_bot_token,
                chat_id=settings.env.telegram_chat_id,
                text=summary_msg,
                parse_mode="HTML",
            )
            if ok:
                print(f"[WAIT_SUMMARY_SENT] count={len(wait_decisions)}")
            else:
                print(f"[WAIT_SUMMARY_SEND_FAILED] count={len(wait_decisions)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
