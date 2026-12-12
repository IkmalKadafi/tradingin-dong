from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pandas as pd

from hermes_idx.bot.telegram_bot import set_manual_pause
from hermes_idx.clients.idx_edge import IdxEdgeClient
from hermes_idx.db.database import CIRCUIT_BREAKER_KEY, init_db, set_state
from hermes_idx.market.gatekeeper import BoardSnapshot
from hermes_idx.pipelines.eod_scan import BrokerFlowSummary, run_eod_deep_scan
from hermes_idx.pipelines.intraday_scan import run_intraday_trigger_scan
from hermes_idx.pipelines.watchlist import (
    WatchlistItem,
    WatchlistSnapshot,
    load_watchlist,
    save_watchlist,
)

WIB = ZoneInfo("Asia/Jakarta")


def _make_rising_df(
    base_price: float = 4000.0,
    step: float = 20.0,
    volume: float = 6_000_000.0,
    bars: int = 60,
) -> pd.DataFrame:
    dates = pd.date_range("2026-09-01", periods=bars, freq="B")
    closes = [base_price + i * step for i in range(bars)]
    opens = [c - step * 0.4 for c in closes]
    highs = [c + step * 0.5 for c in closes]
    lows = [o - step * 0.5 for o in opens]
    vols = [volume * (1.4 if i == bars - 1 else 1.0) for i in range(bars)]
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


def test_eod_deep_scan_filters_distribution_and_persists_watchlist(tmp_path: Path) -> None:
    db_path = tmp_path / "eod.db"
    init_db(db_path)

    universe = {
        "BBCA": _make_rising_df(base_price=8000.0, step=30.0, volume=6_000_000.0),
        "BBRI": _make_rising_df(base_price=4000.0, step=18.0, volume=8_000_000.0),
        "TLKM": _make_rising_df(base_price=3000.0, step=15.0, volume=9_000_000.0),
    }

    broker_map = {
        "BBCA": BrokerFlowSummary(ticker="BBCA", net_buy_value=80_000_000_000.0, verdict="ACCUMULATION"),
        "BBRI": BrokerFlowSummary(ticker="BBRI", net_buy_value=45_000_000_000.0, verdict="ACCUMULATION"),
        "TLKM": BrokerFlowSummary(ticker="TLKM", net_buy_value=-50_000_000_000.0, verdict="DISTRIBUTION"),
    }

    result = run_eod_deep_scan(
        universe_ohlcv=universe,
        board_snapshot=BoardSnapshot(),
        db_path=db_path,
        now_wib=datetime(2026, 12, 9, 18, 0, tzinfo=WIB),
        broker_fetcher=lambda ticker: broker_map[ticker],
    )

    assert result.skipped is False
    assert result.vetoed_count == 1
    assert result.watchlist is not None
    tickers = [item.ticker for item in result.watchlist.items]
    assert set(tickers) == {"BBCA", "BBRI"}
    assert "TLKM" not in tickers

    persisted = load_watchlist(db_path)
    assert persisted is not None
    assert [item.ticker for item in persisted.items] == tickers


def test_eod_deep_scan_skips_non_trading_day(tmp_path: Path) -> None:
    db_path = tmp_path / "eod_weekend.db"
    init_db(db_path)

    result = run_eod_deep_scan(
        universe_ohlcv={},
        board_snapshot=BoardSnapshot(),
        db_path=db_path,
        now_wib=datetime(2026, 12, 5, 18, 0, tzinfo=WIB),
        force=False,
    )
    assert result.skipped is True
    assert result.skip_reason == "NON_TRADING_DAY"


def test_intraday_scan_never_calls_broker_summary_endpoints(tmp_path: Path) -> None:
    db_path = tmp_path / "intraday.db"
    init_db(db_path)

    save_watchlist(
        db_path,
        WatchlistSnapshot(
            generated_at_wib="2026-12-08T18:00:00+07:00",
            scan_date="2026-12-08",
            items=[
                WatchlistItem(
                    ticker="BBCA",
                    scan_date="2026-12-08",
                    stage1_score=88.5,
                    eod_close=9450.0,
                    eod_resistance_20d=9500.0,
                    eod_support_20d=9100.0,
                    suggested_entry=9450,
                    suggested_tp1=9950,
                    suggested_sl=9200,
                    rr_ratio=2.0,
                    broker_flow_verdict="ACCUMULATION",
                    eod_broker_net_buy=80_000_000_000.0,
                )
            ],
        ),
    )

    requested_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_paths.append(request.url.path)
        return httpx.Response(
            200,
            json={
                "ticker": "BBCA",
                "last_price": 9550.0,
                "day_open": 9450.0,
                "day_high": 9575.0,
                "day_low": 9425.0,
                "intraday_volume": 12_000_000.0,
                "avg_volume_20d": 8_000_000.0,
            },
        )

    idx_client = IdxEdgeClient(
        api_key="test-idx-key",
        db_path=db_path,
        transport=httpx.MockTransport(handler),
    )

    result = run_intraday_trigger_scan(
        db_path=db_path,
        idx_client=idx_client,
        now_wib=datetime(2026, 12, 9, 10, 30, tzinfo=WIB),
    )

    assert requested_paths == ["/api/chart/BBCA"]
    assert all("broker" not in p.lower() and "akumulasi" not in p.lower() for p in requested_paths)
    assert result.skipped is False
    assert len(result.triggers) == 1
    assert result.triggers[0].ticker == "BBCA"
    assert result.triggers[0].scan_phase == "INTRADAY"
    assert result.triggers[0].trigger_type == "BREAKOUT_VOLUME"


def test_intraday_scan_respects_manual_pause_and_empty_watchlist(tmp_path: Path) -> None:
    db_path = tmp_path / "intraday_gates.db"
    init_db(db_path)

    idx_client = IdxEdgeClient(
        api_key="test-idx-key",
        db_path=db_path,
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={})),
    )

    empty_res = run_intraday_trigger_scan(
        db_path=db_path,
        idx_client=idx_client,
        now_wib=datetime(2026, 12, 9, 10, 30, tzinfo=WIB),
    )
    assert empty_res.skipped is True
    assert empty_res.skip_reason == "EMPTY_WATCHLIST"

    set_manual_pause(db_path, True)
    paused_res = run_intraday_trigger_scan(
        db_path=db_path,
        idx_client=idx_client,
        now_wib=datetime(2026, 12, 9, 10, 30, tzinfo=WIB),
    )
    assert paused_res.skipped is True
    assert paused_res.skip_reason == "MANUAL_PAUSED"


def test_intraday_scan_respects_circuit_breaker_halt(tmp_path: Path) -> None:
    db_path = tmp_path / "intraday_cb.db"
    init_db(db_path)

    from hermes_idx.db.database import db_session

    with db_session(db_path) as conn:
        set_state(conn, CIRCUIT_BREAKER_KEY, "HALTED")

    idx_client = IdxEdgeClient(
        api_key="test-idx-key",
        db_path=db_path,
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={})),
    )
    halted_res = run_intraday_trigger_scan(
        db_path=db_path,
        idx_client=idx_client,
        now_wib=datetime(2026, 12, 9, 10, 30, tzinfo=WIB),
    )
    assert halted_res.skipped is True
    assert halted_res.skip_reason == "CIRCUIT_BREAKER_HALT"
