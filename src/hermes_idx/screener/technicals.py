"""BEI tick-size rules, ARA/ARB proximity checks, and pure-Python technical indicators."""

import math
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel


def get_idx_tick_size(price: float) -> int:
    """Return BEI 5-tier price fraction (tick size) in IDR."""
    if price < 200:
        return 1
    if price < 500:
        return 2
    if price < 2000:
        return 5
    if price < 5000:
        return 10
    return 25


def round_to_idx_tick(
    price: float,
    mode: Literal["nearest", "down", "up"] = "nearest",
) -> int:
    """Round an IDR price to a valid BEI tick fraction."""
    tick = get_idx_tick_size(max(1.0, price))
    if mode == "down":
        return max(1, int(math.floor(price / tick) * tick))
    if mode == "up":
        return max(1, int(math.ceil(price / tick) * tick))
    return max(1, int(round(price / tick) * tick))


def is_near_ara_or_arb(
    prev_close: float,
    close: float,
    high: float,
    low: float,
) -> tuple[bool, str | None]:
    """Detect whether price is locked at or near BEI ARA/ARB auto-rejection limits."""
    if prev_close <= 0:
        return False, None

    if prev_close <= 200:
        ara_pct = 0.35
    elif prev_close <= 5000:
        ara_pct = 0.25
    else:
        ara_pct = 0.20

    ara_limit = prev_close * (1.0 + ara_pct)
    arb_limit = prev_close * 0.85

    if close >= ara_limit * 0.99 and close >= high * 0.999:
        return True, "ARA_LOCKED"
    if close <= arb_limit * 1.01 and close <= low * 1.001:
        return True, "ARB_LOCKED"
    return False, None


class TechnicalSnapshot(BaseModel):
    """Deterministic Stage 1 technical summary and BEI-aligned trade levels."""

    close: float
    prev_close: float
    change_pct: float
    avg_value_idr_20d: float
    ma20: float
    ma50: float
    rsi14: float
    macd: float
    macd_signal: float
    macd_hist: float
    atr14: float
    atr_pct: float
    support_20d: float
    resistance_20d: float
    trendline_slope_pct: float
    volume_ratio: float
    candle_pattern: str
    ara_arb_flag: str | None = None
    suggested_entry: int
    suggested_tp1: int
    suggested_sl: int
    rr_ratio: float
    quant_score: float


def _classify_candle_pattern(df: pd.DataFrame) -> str:
    last = df.iloc[-1]
    prev = df.iloc[-2]

    o1, h1, l1, c1 = float(last["Open"]), float(last["High"]), float(last["Low"]), float(last["Close"])
    o0, c0 = float(prev["Open"]), float(prev["Close"])
    body = abs(c1 - o1)
    candle_range = max(h1 - l1, 1e-9)
    upper_wick = h1 - max(o1, c1)
    lower_wick = min(o1, c1) - l1

    if c1 > o1 and c0 < o0 and c1 >= o0 and o1 <= c0:
        return "BULLISH_ENGULFING"
    if c1 < o1 and c0 > o0 and c1 <= o0 and o1 >= c0:
        return "BEARISH_ENGULFING"
    if lower_wick >= 2.0 * max(body, 1e-6) and upper_wick <= 0.4 * candle_range:
        return "HAMMER"
    if upper_wick >= 2.0 * max(body, 1e-6) and lower_wick <= 0.4 * candle_range:
        return "SHOOTING_STAR"
    if body <= 0.12 * candle_range:
        return "DOJI"
    if c1 > o1 and body >= 0.65 * candle_range:
        return "STRONG_BULLISH"
    return "NEUTRAL"


def compute_technical_snapshot(df: pd.DataFrame) -> TechnicalSnapshot:
    """Compute Stage 1 technical indicators and BEI trade levels from OHLCV DataFrame."""
    required = ["Open", "High", "Low", "Close", "Volume"]
    clean = df[required].dropna().copy()
    if len(clean) < 50:
        raise ValueError(f"At least 50 OHLCV bars required, got {len(clean)}")

    closes = clean["Close"].astype(float)
    highs = clean["High"].astype(float)
    lows = clean["Low"].astype(float)
    vols = clean["Volume"].astype(float)

    close = float(closes.iloc[-1])
    prev_close = float(closes.iloc[-2])
    change_pct = ((close - prev_close) / prev_close * 100.0) if prev_close else 0.0

    ma20 = float(closes.rolling(20).mean().iloc[-1])
    ma50 = float(closes.rolling(50).mean().iloc[-1])

    # RSI-14 (Wilder smoothing)
    delta = closes.diff().fillna(0.0)
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)
    avg_gain = float(gains.ewm(alpha=1.0 / 14.0, adjust=False).mean().iloc[-1])
    avg_loss = float(losses.ewm(alpha=1.0 / 14.0, adjust=False).mean().iloc[-1])
    if avg_loss == 0.0:
        rsi14 = 100.0 if avg_gain > 0.0 else 50.0
    else:
        rs = avg_gain / avg_loss
        rsi14 = 100.0 - (100.0 / (1.0 + rs))

    # MACD (12, 26, 9)
    ema12 = closes.ewm(span=12, adjust=False).mean()
    ema26 = closes.ewm(span=26, adjust=False).mean()
    macd_series = ema12 - ema26
    signal_series = macd_series.ewm(span=9, adjust=False).mean()
    macd = float(macd_series.iloc[-1])
    macd_signal = float(signal_series.iloc[-1])
    macd_hist = macd - macd_signal

    # ATR-14
    prev_close_series = closes.shift(1).fillna(closes.iloc[0])
    tr = pd.concat(
        [
            highs - lows,
            (highs - prev_close_series).abs(),
            (lows - prev_close_series).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = float(tr.rolling(14).mean().iloc[-1])
    if atr14 <= 0.0:
        atr14 = max(close * 0.01, float(get_idx_tick_size(close)))
    atr_pct = (atr14 / close * 100.0) if close else 0.0

    support_20d = float(lows.tail(20).min())
    resistance_20d = float(highs.tail(20).max())

    # 20-bar linear trendline slope (% per bar relative to start of 20-bar window)
    y_20 = closes.tail(20).to_numpy(dtype=float)
    slope = float(np.polyfit(np.arange(20, dtype=float), y_20, 1)[0])
    trendline_slope_pct = (slope / y_20[0] * 100.0) if y_20[0] else 0.0

    avg_value_idr_20d = float((closes.tail(20) * vols.tail(20)).mean())
    avg_vol_20d = float(vols.tail(20).mean())
    volume_ratio = (float(vols.iloc[-1]) / avg_vol_20d) if avg_vol_20d > 0 else 1.0

    candle_pattern = _classify_candle_pattern(clean)
    _, ara_arb_flag = is_near_ara_or_arb(
        prev_close=prev_close,
        close=close,
        high=float(highs.iloc[-1]),
        low=float(lows.iloc[-1]),
    )

    suggested_entry = round_to_idx_tick(close, "nearest")
    suggested_sl = round_to_idx_tick(suggested_entry - 1.5 * atr14, "down")
    if suggested_sl >= suggested_entry:
        suggested_sl = max(1, suggested_entry - get_idx_tick_size(suggested_entry))

    if close >= resistance_20d * 0.995:
        suggested_tp1 = round_to_idx_tick(suggested_entry + 2.5 * atr14, "up")
    else:
        suggested_tp1 = round_to_idx_tick(
            max(resistance_20d, float(suggested_entry + get_idx_tick_size(suggested_entry))),
            "nearest",
        )

    risk = max(1.0, float(suggested_entry - suggested_sl))
    reward = max(0.0, float(suggested_tp1 - suggested_entry))
    rr_ratio = round(reward / risk, 2)

    score = 0.0
    if close > ma20 > ma50:
        score += 30.0
    elif close > ma20 or ma20 > ma50:
        score += 15.0
    if trendline_slope_pct > 0:
        score += min(20.0, trendline_slope_pct * 20.0)
    if 45.0 <= rsi14 <= 70.0:
        score += 15.0
    elif 35.0 <= rsi14 < 45.0:
        score += 8.0
    if macd_hist > 0:
        score += 15.0
    if volume_ratio >= 1.1:
        score += min(10.0, (volume_ratio - 1.0) * 15.0)
    if rr_ratio >= 1.5:
        score += min(10.0, rr_ratio * 4.0)

    return TechnicalSnapshot(
        close=round(close, 2),
        prev_close=round(prev_close, 2),
        change_pct=round(change_pct, 2),
        avg_value_idr_20d=round(avg_value_idr_20d, 2),
        ma20=round(ma20, 2),
        ma50=round(ma50, 2),
        rsi14=round(rsi14, 2),
        macd=round(macd, 4),
        macd_signal=round(macd_signal, 4),
        macd_hist=round(macd_hist, 4),
        atr14=round(atr14, 2),
        atr_pct=round(atr_pct, 2),
        support_20d=round(support_20d, 2),
        resistance_20d=round(resistance_20d, 2),
        trendline_slope_pct=round(trendline_slope_pct, 4),
        volume_ratio=round(volume_ratio, 2),
        candle_pattern=candle_pattern,
        ara_arb_flag=ara_arb_flag,
        suggested_entry=suggested_entry,
        suggested_tp1=suggested_tp1,
        suggested_sl=suggested_sl,
        rr_ratio=rr_ratio,
        quant_score=round(min(100.0, max(0.0, score)), 2),
    )
