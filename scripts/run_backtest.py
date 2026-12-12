"""CLI runner for Ephemeral Local Backtester & STRATEGY_PLAYBOOK.md Calibration."""

import argparse

import pandas as pd
import yfinance as yf
from pydantic import ValidationError

from hermes_idx.clients.idx_edge import IdxEdgeClient
from hermes_idx.config import load_settings
from hermes_idx.db.database import init_db
from hermes_idx.learning.backtester import (
    BacktestParams,
    compare_backtest_runs,
    propose_calibrated_playbook,
    run_backtest_subprocess,
    run_ohlcv_walkforward_backtest,
)
from hermes_idx.market.gatekeeper import normalize_ticker
from hermes_idx.pipelines.eod_scan import fetch_history_ohlcv


def _load_walkforward_ohlcv(
    raw_tickers: str,
    idx_client: IdxEdgeClient | None,
) -> dict[str, pd.DataFrame]:
    result: dict[str, pd.DataFrame] = {}
    for raw in raw_tickers.split(","):
        if not raw.strip():
            continue
        norm = normalize_ticker(raw)
        if idx_client is not None:
            df_idx = fetch_history_ohlcv(norm, idx_client)
            if df_idx is not None and len(df_idx) >= 60:
                result[norm] = df_idx
                continue
        try:
            df_yf = yf.Ticker(f"{norm}.JK").history(period="6mo", interval="1d")
            if len(df_yf.dropna()) >= 60:
                result[norm] = df_yf
        except (OSError, RuntimeError, ValueError, KeyError):
            continue
    return result


def main() -> int:
    """Execute ephemeral backtest subprocess (or OHLCV walk-forward) and optionally propose draft."""
    parser = argparse.ArgumentParser(
        description="Run Hermes-IDX Ephemeral Local Backtester & Playbook Calibration."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulasikan backtest tanpa mengusulkan revisi ke playbook_versions.",
    )
    parser.add_argument(
        "--tickers",
        default="",
        help="Opsional: kode saham BEI dipisah koma untuk walk-forward OHLCV (mis. BBCA,BBRI).",
    )
    parser.add_argument("--min-quant-score", type=float, default=70.0)
    parser.add_argument("--min-equity-score", type=float, default=70.0)
    parser.add_argument("--min-rr", type=float, default=1.6)
    parser.add_argument("--max-risk-pct", type=float, default=1.5)
    parser.add_argument("--max-holding-days", type=int, default=10)
    parser.add_argument("--allow-bearish", action="store_true")
    parser.add_argument(
        "--propose-version",
        default="",
        help="Jika diisi (mis. v1.1.0), simpan draft revisi ke SQLite untuk /approve.",
    )
    parser.add_argument(
        "--force-propose",
        action="store_true",
        help="Simpan usulan revisi meskipun is_improvement=False.",
    )
    args = parser.parse_args()

    try:
        candidate = BacktestParams(
            min_quant_score=args.min_quant_score,
            min_equity_score=args.min_equity_score,
            min_rr_ratio=args.min_rr,
            max_risk_per_trade_pct=args.max_risk_pct,
            max_holding_days=args.max_holding_days,
            allow_bearish_entries=args.allow_bearish,
        )
    except ValidationError as exc:
        print(f"[BACKTEST_INVALID_PARAMS] {exc}")
        return 1

    settings = load_settings()
    init_db(settings.env.db_path)
    baseline = BacktestParams()

    if args.tickers.strip():
        idx_client = (
            IdxEdgeClient(
                api_key=settings.env.idx_edge_api_key,
                db_path=settings.env.db_path,
                base_url=settings.app.idx_edge_base_url,
                daily_quota=settings.app.idx_edge_daily_quota,
            )
            if settings.env.idx_edge_api_key
            else None
        )
        ohlcv_map = _load_walkforward_ohlcv(args.tickers, idx_client)
        base_m = run_ohlcv_walkforward_backtest(ohlcv_map, baseline, settings.app)
        cand_m = run_ohlcv_walkforward_backtest(ohlcv_map, candidate, settings.app)
        delta = compare_backtest_runs("ohlcv", base_m, cand_m, baseline, candidate)
    else:
        delta = run_backtest_subprocess(
            db_path=settings.env.db_path,
            app_config=settings.app,
            baseline_params=baseline,
            candidate_params=candidate,
        )

    b = delta.baseline
    c = delta.candidate
    b_pf = f"{b.profit_factor:.2f}" if b.profit_factor is not None else "N/A"
    c_pf = f"{c.profit_factor:.2f}" if c.profit_factor is not None else "N/A"

    print(f"BACKTEST EPHEMERAL HERMES-IDX (Mode: {delta.mode})")
    print(
        f"- Baseline : Trades={b.total_trades}, WR={b.win_rate_pct:.1f}%, "
        f"PF={b_pf}, Return={b.total_return_pct:+.2f}%, MaxDD={b.max_drawdown_pct:.2f}%"
    )
    print(
        f"- Candidate: Trades={c.total_trades}, WR={c.win_rate_pct:.1f}%, "
        f"PF={c_pf}, Return={c.total_return_pct:+.2f}%, MaxDD={c.max_drawdown_pct:.2f}%"
    )
    print(
        f"- Delta    : WR={delta.win_rate_delta_pct:+.2f}%, "
        f"Return={delta.total_return_delta_pct:+.2f}%, "
        f"MaxDD={delta.max_drawdown_delta_pct:+.2f}%, Improvement={delta.is_improvement}"
    )

    if args.propose_version and not args.dry_run:
        if delta.is_improvement or args.force_propose:
            rec = propose_calibrated_playbook(
                settings.env.db_path,
                target_version_id=args.propose_version,
                delta=delta,
            )
            print(
                f"[PLAYBOOK_PROPOSED] version={rec.version_id} "
                f"(kirim /approve {rec.version_id} di Telegram untuk mengaktifkan)"
            )
        else:
            print(
                "[PLAYBOOK_SKIPPED] Kandidat tidak menunjukkan peningkatan; "
                "gunakan --force-propose jika tetap ingin membuat draft."
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
