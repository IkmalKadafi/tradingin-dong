"""Ephemeral subprocess local backtester & STRATEGY_PLAYBOOK.md calibrator (Bab 5 & FR-10)."""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from hermes_idx.config import AppConfig
from hermes_idx.db.database import db_session
from hermes_idx.learning.playbook_manager import (
    DEFAULT_PLAYBOOK_PATH,
    PlaybookVersionRecord,
    propose_playbook_revision,
)
from hermes_idx.paper.portfolio import (
    SHARES_PER_LOT,
    calculate_net_pnl,
    calculate_position_size,
)
from hermes_idx.screener.technicals import (
    compute_technical_snapshot,
    is_near_ara_or_arb,
    round_to_idx_tick,
)

_CALIBRATION_SECTION_RE = re.compile(
    r"\n*## 4\. Kalibrasi Parameter.*",
    re.DOTALL,
)


class BacktestParams(BaseModel):
    """Tunable strategy parameters bounded by CORE_RULES.md immutable floors."""

    min_quant_score: float = Field(default=65.0, ge=0.0, le=100.0)
    min_equity_score: float = Field(default=65.0, ge=0.0, le=100.0)
    min_rr_ratio: float = Field(default=1.5, ge=1.5, le=10.0)
    max_risk_per_trade_pct: float = Field(default=1.5, gt=0.0, le=1.5)
    tp_atr_multiplier: float = Field(default=2.5, gt=0.5, le=10.0)
    sl_atr_multiplier: float = Field(default=1.5, gt=0.5, le=5.0)
    max_holding_days: int = Field(default=10, ge=1, le=60)
    allow_bearish_entries: bool = False


class BacktestMetrics(BaseModel):
    """Summary performance metrics from a backtest simulation run."""

    total_trades: int
    win_count: int
    loss_count: int
    win_rate_pct: float
    profit_factor: float | None = None
    gross_profit_idr: float
    gross_loss_idr: float
    total_return_pct: float
    max_drawdown_pct: float
    final_equity_idr: float


class BacktestDelta(BaseModel):
    """Comparison delta between baseline and candidate parameter sets."""

    mode: Literal["ledger", "ohlcv"]
    baseline: BacktestMetrics
    candidate: BacktestMetrics
    baseline_params: BacktestParams
    candidate_params: BacktestParams
    win_rate_delta_pct: float
    profit_factor_delta: float | None = None
    total_return_delta_pct: float
    max_drawdown_delta_pct: float
    trade_count_delta: int
    is_improvement: bool


def _is_number(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _finalize_metrics(
    initial_capital: float,
    equity: float,
    max_dd: float,
    win_count: int,
    loss_count: int,
    gross_profit: float,
    gross_loss: float,
) -> BacktestMetrics:
    total = win_count + loss_count
    win_rate = round(win_count / total * 100.0, 2) if total > 0 else 0.0
    pf = round(gross_profit / gross_loss, 2) if gross_loss > 0 else None
    ret_pct = (
        round((equity - initial_capital) / initial_capital * 100.0, 2)
        if initial_capital > 0
        else 0.0
    )
    return BacktestMetrics(
        total_trades=total,
        win_count=win_count,
        loss_count=loss_count,
        win_rate_pct=win_rate,
        profit_factor=pf,
        gross_profit_idr=round(gross_profit, 2),
        gross_loss_idr=round(gross_loss, 2),
        total_return_pct=ret_pct,
        max_drawdown_pct=round(max_dd, 2),
        final_equity_idr=round(equity, 2),
    )


def replay_ledger_backtest(
    db_path: Path,
    params: BacktestParams,
    app_config: AppConfig,
) -> BacktestMetrics:
    """Replay CLOSED signals_ledger rows under candidate BacktestParams filters."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM signals_ledger WHERE status = 'CLOSED' ORDER BY id ASC"
        ).fetchall()

    initial = float(app_config.virtual_capital_idr)
    equity = initial
    peak = initial
    max_dd = 0.0
    win_count = 0
    loss_count = 0
    gross_profit = 0.0
    gross_loss = 0.0
    risk_scale = params.max_risk_per_trade_pct / max(
        app_config.max_risk_per_trade_pct, 1e-6
    )

    for row in rows:
        regime = str(row["regime_ihsg"] or "").upper()
        if not params.allow_bearish_entries and regime == "BEARISH":
            continue

        quant_score = row["quant_score"]
        if quant_score is not None and float(quant_score) < params.min_quant_score:
            continue

        equity_score = row["equity_score"]
        if equity_score is not None and float(equity_score) < params.min_equity_score:
            continue

        entry = float(row["entry_price"])
        tp1 = float(row["tp1"])
        sl = float(row["sl"])
        if entry <= sl or sl <= 0:
            continue
        if (tp1 - entry) / (entry - sl) < params.min_rr_ratio:
            continue

        lots = int(row["virtual_lots"])
        buy_outflow = (
            entry
            * (1.0 + app_config.slippage_pct / 100.0)
            * (1.0 + app_config.buy_fee_pct / 100.0)
            * lots
            * SHARES_PER_LOT
        )
        pnl_pct = float(row["net_pnl_pct"]) if row["net_pnl_pct"] is not None else 0.0

        raw_pnl_idr: object = None
        if row["feature_snapshot_json"]:
            try:
                parsed = json.loads(str(row["feature_snapshot_json"]))
                if isinstance(parsed, dict):
                    raw_pnl_idr = parsed.get("net_pnl_idr")
            except (json.JSONDecodeError, TypeError):
                raw_pnl_idr = None

        base_pnl = (
            float(raw_pnl_idr)  # type: ignore[arg-type]
            if _is_number(raw_pnl_idr)
            else buy_outflow * (pnl_pct / 100.0)
        )
        pnl_idr = base_pnl * risk_scale

        equity += pnl_idr
        peak = max(peak, equity)
        dd = ((peak - equity) / peak * 100.0) if peak > 0 else 0.0
        max_dd = max(max_dd, dd)

        if pnl_idr > 0:
            win_count += 1
            gross_profit += pnl_idr
        else:
            loss_count += 1
            if pnl_idr < 0:
                gross_loss += abs(pnl_idr)

    return _finalize_metrics(
        initial_capital=initial,
        equity=equity,
        max_dd=max_dd,
        win_count=win_count,
        loss_count=loss_count,
        gross_profit=gross_profit,
        gross_loss=gross_loss,
    )


def run_ohlcv_walkforward_backtest(
    ohlcv_by_ticker: dict[str, pd.DataFrame],
    params: BacktestParams,
    app_config: AppConfig,
    *,
    step_bars: int = 5,
) -> BacktestMetrics:
    """Walk-forward simulate Stage 1 signals on historical OHLCV with BEI friction."""
    initial = float(app_config.virtual_capital_idr)
    equity = initial
    peak = initial
    max_dd = 0.0
    win_count = 0
    loss_count = 0
    gross_profit = 0.0
    gross_loss = 0.0
    step = max(1, step_bars)

    required = ["Open", "High", "Low", "Close", "Volume"]
    for _ticker, raw_df in sorted(ohlcv_by_ticker.items()):
        clean = raw_df[required].dropna().copy()
        if len(clean) < 60:
            continue

        idx = 50
        while idx < len(clean) - 1:
            window = clean.iloc[: idx + 1]
            snap = compute_technical_snapshot(window)
            if snap.quant_score < params.min_quant_score:
                idx += step
                continue

            entry = round_to_idx_tick(snap.close, "nearest")
            sl = round_to_idx_tick(entry - params.sl_atr_multiplier * snap.atr14, "down")
            tp1 = round_to_idx_tick(entry + params.tp_atr_multiplier * snap.atr14, "up")
            if sl <= 0 or entry <= sl:
                idx += step
                continue
            if (tp1 - entry) / (entry - sl) < params.min_rr_ratio:
                idx += step
                continue

            sizing = calculate_position_size(
                equity_idr=equity,
                entry_price=float(entry),
                sl_price=float(sl),
                max_risk_per_trade_pct=params.max_risk_per_trade_pct,
                buy_fee_pct=app_config.buy_fee_pct,
                sell_fee_pct=app_config.sell_fee_pct,
                slippage_pct=app_config.slippage_pct,
                available_cash_idr=equity,
            )
            if sizing.lots <= 0:
                idx += step
                continue

            end_idx = min(idx + params.max_holding_days, len(clean) - 1)
            raw_exit = float(clean.iloc[end_idx]["Close"])
            exit_idx = end_idx
            for j in range(idx + 1, end_idx + 1):
                bar = clean.iloc[j]
                prev_close = float(clean.iloc[j - 1]["Close"])
                b_open = float(bar["Open"])
                b_high = float(bar["High"])
                b_low = float(bar["Low"])
                b_close = float(bar["Close"])
                _, lock_flag = is_near_ara_or_arb(
                    prev_close=prev_close,
                    close=b_close,
                    high=b_high,
                    low=b_low,
                )
                if b_open <= sl or b_low <= sl:
                    if lock_flag == "ARB_LOCKED":
                        continue
                    raw_exit = min(b_open, float(sl))
                    exit_idx = j
                    break
                if b_open >= tp1 or b_high >= tp1:
                    raw_exit = max(b_open, float(tp1))
                    exit_idx = j
                    break

            pnl = calculate_net_pnl(
                entry_price=float(entry),
                exit_price=raw_exit,
                lots=sizing.lots,
                buy_fee_pct=app_config.buy_fee_pct,
                sell_fee_pct=app_config.sell_fee_pct,
                slippage_pct=app_config.slippage_pct,
            )
            equity += pnl.net_pnl_idr
            peak = max(peak, equity)
            dd = ((peak - equity) / peak * 100.0) if peak > 0 else 0.0
            max_dd = max(max_dd, dd)

            if pnl.net_pnl_idr > 0:
                win_count += 1
                gross_profit += pnl.net_pnl_idr
            else:
                loss_count += 1
                if pnl.net_pnl_idr < 0:
                    gross_loss += abs(pnl.net_pnl_idr)

            idx = max(idx + step, exit_idx + 1)

    return _finalize_metrics(
        initial_capital=initial,
        equity=equity,
        max_dd=max_dd,
        win_count=win_count,
        loss_count=loss_count,
        gross_profit=gross_profit,
        gross_loss=gross_loss,
    )


def compare_backtest_runs(
    mode: Literal["ledger", "ohlcv"],
    baseline: BacktestMetrics,
    candidate: BacktestMetrics,
    baseline_params: BacktestParams,
    candidate_params: BacktestParams,
) -> BacktestDelta:
    """Compare baseline and candidate BacktestMetrics and determine improvement."""
    win_rate_delta = round(candidate.win_rate_pct - baseline.win_rate_pct, 2)
    return_delta = round(candidate.total_return_pct - baseline.total_return_pct, 2)
    dd_delta = round(candidate.max_drawdown_pct - baseline.max_drawdown_pct, 2)
    pf_delta = (
        round(candidate.profit_factor - baseline.profit_factor, 2)
        if candidate.profit_factor is not None and baseline.profit_factor is not None
        else None
    )
    is_improvement = (
        candidate.total_trades > 0
        and (return_delta > 0 or win_rate_delta > 0)
        and dd_delta <= 1.0
    )

    return BacktestDelta(
        mode=mode,
        baseline=baseline,
        candidate=candidate,
        baseline_params=baseline_params,
        candidate_params=candidate_params,
        win_rate_delta_pct=win_rate_delta,
        profit_factor_delta=pf_delta,
        total_return_delta_pct=return_delta,
        max_drawdown_delta_pct=dd_delta,
        trade_count_delta=candidate.total_trades - baseline.total_trades,
        is_improvement=is_improvement,
    )


def run_backtest_subprocess(
    *,
    db_path: Path,
    app_config: AppConfig,
    baseline_params: BacktestParams,
    candidate_params: BacktestParams,
    timeout_seconds: int = 60,
) -> BacktestDelta:
    """Execute ledger replay backtest inside an isolated ephemeral subprocess."""
    env = os.environ.copy()
    src_dir = str(Path("src").resolve())
    existing_pp = env.get("PYTHONPATH", "")
    if src_dir not in existing_pp:
        env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        job_file = tmp_path / "job.json"
        out_file = tmp_path / "out.json"
        job_file.write_text(
            json.dumps(
                {
                    "db_path": str(db_path),
                    "app_config": app_config.model_dump(),
                    "baseline_params": baseline_params.model_dump(),
                    "candidate_params": candidate_params.model_dump(),
                }
            ),
            encoding="utf-8",
        )

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "hermes_idx.learning.backtester",
                "--job",
                str(job_file),
                "--output",
                str(out_file),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=env,
        )
        if proc.returncode != 0 or not out_file.is_file():
            err_msg = proc.stderr.strip() or proc.stdout.strip() or "unknown error"
            raise RuntimeError(
                f"Backtest subprocess failed (rc={proc.returncode}): {err_msg}"
            )

        return BacktestDelta.model_validate_json(out_file.read_text(encoding="utf-8"))


def propose_calibrated_playbook(
    db_path: Path,
    *,
    target_version_id: str,
    delta: BacktestDelta,
    playbook_path: Path = DEFAULT_PLAYBOOK_PATH,
) -> PlaybookVersionRecord:
    """Propose a calibrated STRATEGY_PLAYBOOK.md revision pending user /approve."""
    if not playbook_path.is_file():
        raise FileNotFoundError(f"Playbook file not found: {playbook_path}")

    current_text = playbook_path.read_text(encoding="utf-8")
    base_body = _CALIBRATION_SECTION_RE.sub("", current_text).rstrip()
    cp = delta.candidate_params
    pf_str = (
        f"{delta.candidate.profit_factor:.2f}"
        if delta.candidate.profit_factor is not None
        else "N/A"
    )
    calibration_block = "\n".join(
        [
            "",
            "## 4. Kalibrasi Parameter",
            f"- `min_quant_score`: {cp.min_quant_score:.1f}",
            f"- `min_equity_score`: {cp.min_equity_score:.1f}",
            f"- `min_rr_ratio`: {cp.min_rr_ratio:.2f}",
            f"- `max_risk_per_trade_pct`: {cp.max_risk_per_trade_pct:.2f}%",
            f"- `max_holding_days`: {cp.max_holding_days} hari bursa",
            f"- `allow_bearish_entries`: {'true' if cp.allow_bearish_entries else 'false'}",
            (
                f"- Backtest Delta ({delta.mode}): WR {delta.win_rate_delta_pct:+.2f}%, "
                f"Return {delta.total_return_delta_pct:+.2f}%, "
                f"MaxDD {delta.max_drawdown_delta_pct:+.2f}%, PF={pf_str}"
            ),
            "",
        ]
    )
    updated_content = base_body + "\n" + calibration_block
    diff_summary = (
        f"Kalibrasi parameter Playbook -> {target_version_id} "
        f"(Return {delta.total_return_delta_pct:+.2f}%, "
        f"WR {delta.win_rate_delta_pct:+.2f}%)"
    )

    return propose_playbook_revision(
        db_path,
        version_id=target_version_id,
        new_content=updated_content,
        diff_summary=diff_summary,
        backtest_delta=delta.model_dump(),
        playbook_path=playbook_path,
    )


def main() -> int:
    """Ephemeral subprocess worker executing backtest job and writing JSON delta."""
    parser = argparse.ArgumentParser(description="Ephemeral Hermes-IDX Backtester Worker.")
    parser.add_argument("--job", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    payload = json.loads(args.job.read_text(encoding="utf-8"))
    db_path = Path(payload["db_path"])
    app_cfg = AppConfig.model_validate(payload["app_config"])
    base_params = BacktestParams.model_validate(payload["baseline_params"])
    cand_params = BacktestParams.model_validate(payload["candidate_params"])

    base_metrics = replay_ledger_backtest(db_path, base_params, app_cfg)
    cand_metrics = replay_ledger_backtest(db_path, cand_params, app_cfg)
    delta = compare_backtest_runs(
        mode="ledger",
        baseline=base_metrics,
        candidate=cand_metrics,
        baseline_params=base_params,
        candidate_params=cand_params,
    )
    args.output.write_text(delta.model_dump_json(indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
