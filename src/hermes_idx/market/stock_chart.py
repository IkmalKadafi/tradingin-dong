"""Ephemeral subprocess Stock Signal Chart PNG renderer (FR-04)."""

import argparse
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mplfinance as mpf
import numpy as np
import pandas as pd
import yfinance as yf
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter

from hermes_idx.market.gatekeeper import normalize_ticker

_BG_DARK = "#090f1d"
_PANEL_BG = "#111b2e"
_CARD_BG = "#121d33"
_CARD_BORDER = "#243452"
_TEXT_PRIMARY = "#f8fafc"
_TEXT_MUTED = "#94a3b8"


def _format_volume_axis(val: float, _pos: int) -> str:
    if val >= 1_000_000_000:
        return f"{val / 1_000_000_000:.1f}Mlr"
    if val >= 1_000_000:
        return f"{val / 1_000_000:.0f}Jt"
    if val >= 1_000:
        return f"{val / 1_000:.0f}Rb"
    return f"{val:.0f}"


def _draw_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    accent: str,
) -> None:
    card = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor=_CARD_BG,
        edgecolor=_CARD_BORDER,
        linewidth=1.1,
        transform=ax.transAxes,
        clip_on=False,
    )
    ax.add_patch(card)
    bar = FancyBboxPatch(
        (x, y + 0.08),
        0.006,
        h - 0.16,
        boxstyle="round,pad=0.0,rounding_size=0.003",
        facecolor=accent,
        edgecolor="none",
        transform=ax.transAxes,
        clip_on=False,
    )
    ax.add_patch(bar)


def render_stock_chart_from_df(
    df: pd.DataFrame,
    output_path: Path,
    ticker: str,
    action: str,
    entry_price: int,
    tp1: int,
    sl: int,
    rr_ratio: float,
    ihsg_regime: str = "SIDEWAYS",
    pillars_agreed: int = 0,
    playbook_version_id: str = "v1.0.0",
) -> Path:
    """Render a beginner-friendly 60-day Stock Signal Chart PNG with Entry/TP1/SL."""
    norm = normalize_ticker(ticker)
    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    full_df = df[required_cols].dropna().copy()
    if full_df.empty:
        raise ValueError(f"OHLCV DataFrame for {norm} is empty.")

    if not isinstance(full_df.index, pd.DatetimeIndex):
        full_df.index = pd.to_datetime(full_df.index)
    if full_df.index.tz is not None:
        full_df.index = full_df.index.tz_localize(None)

    full_df["MA20"] = full_df["Close"].rolling(20, min_periods=1).mean()
    full_df["MA50"] = full_df["Close"].rolling(50, min_periods=1).mean()
    chart_df = full_df.tail(60).copy()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    high_60 = float(chart_df["High"].max())
    low_60 = float(chart_df["Low"].min())
    ma20_last = float(chart_df["MA20"].iloc[-1])
    ma50_last = float(chart_df["MA50"].iloc[-1])

    tp_pct = ((tp1 - entry_price) / entry_price * 100.0) if entry_price else 0.0
    sl_pct = ((sl - entry_price) / entry_price * 100.0) if entry_price else 0.0

    non_zero_vols = chart_df["Volume"][chart_df["Volume"] > 0]
    latest_vol = float(non_zero_vols.iloc[-1]) if not non_zero_vols.empty else 0.0
    avg_vol20 = float(non_zero_vols.tail(20).mean()) if not non_zero_vols.empty else 0.0
    vol_ratio = (latest_vol / avg_vol20) if avg_vol20 > 0 else 1.0
    if latest_vol <= 0:
        vol_status, vol_color = "BELUM TERCATAT", _TEXT_MUTED
    elif vol_ratio >= 1.15:
        vol_status, vol_color = f"RAMAI ({vol_ratio:.1f}x dari biasanya)", "#22c55e"
    elif vol_ratio <= 0.85:
        vol_status, vol_color = f"SEPI ({vol_ratio:.1f}x dari biasanya)", "#f59e0b"
    else:
        vol_status, vol_color = f"NORMAL ({vol_ratio:.1f}x dari biasanya)", "#38bdf8"

    is_buy = action.upper() == "BUY"
    sig_color = "#22c55e" if is_buy else "#f59e0b"
    sig_label = "PELUANG BELI (BUY)" if is_buy else "PANTAU DULU (WAIT)"

    fig = plt.figure(figsize=(12.2, 8.8), facecolor=_BG_DARK)
    gs = GridSpec(
        4,
        1,
        height_ratios=[1.35, 4.25, 1.35, 0.38],
        hspace=0.28,
        figure=fig,
        left=0.045,
        right=0.905,
        top=0.955,
        bottom=0.03,
    )

    ax_header = fig.add_subplot(gs[0])
    ax_price = fig.add_subplot(gs[1])
    ax_vol = fig.add_subplot(gs[2], sharex=ax_price)
    ax_footer = fig.add_subplot(gs[3])

    try:
        # 1. Header & 4 KPI Cards
        ax_header.set_facecolor(_BG_DARK)
        ax_header.axis("off")

        last_date_str = chart_df.index[-1].strftime("%d %b %Y")
        ax_header.text(
            0.0,
            0.97,
            f"PETA TRADING SAHAM {norm}.JK",
            color=_TEXT_PRIMARY,
            fontsize=14.0,
            fontweight="bold",
            va="top",
            transform=ax_header.transAxes,
        )
        ax_header.text(
            1.0,
            0.96,
            f"60 Hari Bursa  |  Update: {last_date_str}",
            color=_TEXT_MUTED,
            fontsize=9.2,
            ha="right",
            va="top",
            transform=ax_header.transAxes,
        )

        _draw_card(ax_header, 0.00, 0.04, 0.235, 0.72, sig_color)
        ax_header.text(0.018, 0.65, "STATUS SINYAL", color=_TEXT_MUTED, fontsize=8.0, fontweight="bold", transform=ax_header.transAxes)
        ax_header.text(0.018, 0.40, sig_label, color=sig_color, fontsize=10.5, fontweight="bold", transform=ax_header.transAxes)
        ax_header.text(0.018, 0.14, f"{pillars_agreed}/3 Pilar Sepakat", color=_TEXT_MUTED, fontsize=8.0, transform=ax_header.transAxes)

        _draw_card(ax_header, 0.255, 0.04, 0.235, 0.72, "#ffd54f")
        ax_header.text(0.273, 0.65, "AREA BELI (ENTRY)", color=_TEXT_MUTED, fontsize=8.0, fontweight="bold", transform=ax_header.transAxes)
        ax_header.text(0.273, 0.40, f"Rp {entry_price:,}", color=_TEXT_PRIMARY, fontsize=12.5, fontweight="bold", transform=ax_header.transAxes)
        ax_header.text(0.273, 0.14, f"Rasio Untung : Rugi = 1 : {rr_ratio:.2f}", color="#ffd54f", fontsize=7.9, fontweight="bold", transform=ax_header.transAxes)

        _draw_card(ax_header, 0.510, 0.04, 0.235, 0.72, "#38bdf8")
        ax_header.text(0.528, 0.65, "TARGET & BATAS RUGI", color=_TEXT_MUTED, fontsize=8.0, fontweight="bold", transform=ax_header.transAxes)
        ax_header.text(0.528, 0.41, f"Target (TP1): Rp {tp1:,} ({tp_pct:+.1f}%)", color="#22c55e", fontsize=8.6, fontweight="bold", transform=ax_header.transAxes)
        ax_header.text(0.528, 0.16, f"Batas Rugi (SL): Rp {sl:,} ({sl_pct:+.1f}%)", color="#ef4444", fontsize=8.6, fontweight="bold", transform=ax_header.transAxes)

        _draw_card(ax_header, 0.765, 0.04, 0.235, 0.72, "#a855f7")
        ax_header.text(0.783, 0.65, "KONDISI PASAR", color=_TEXT_MUTED, fontsize=8.0, fontweight="bold", transform=ax_header.transAxes)
        ax_header.text(0.783, 0.40, f"IHSG: {ihsg_regime}", color=_TEXT_PRIMARY, fontsize=11.0, fontweight="bold", transform=ax_header.transAxes)
        ax_header.text(0.783, 0.14, f"Playbook {playbook_version_id}", color=_TEXT_MUTED, fontsize=8.0, transform=ax_header.transAxes)

        # 2. Main Candlestick Panel
        market_colors = mpf.make_marketcolors(
            up="#22c55e",
            down="#ef4444",
            edge="inherit",
            wick="inherit",
            volume={"up": "#22c55e", "down": "#ef4444"},
        )
        style = mpf.make_mpf_style(
            base_mpf_style="nightclouds",
            marketcolors=market_colors,
            facecolor=_PANEL_BG,
            figcolor=_BG_DARK,
            gridcolor="#1e293b",
            gridstyle="--",
            y_on_right=True,
        )
        mpf.plot(
            chart_df[["Open", "High", "Low", "Close", "Volume"]],
            type="candle",
            ax=ax_price,
            volume=ax_vol,
            style=style,
            show_nontrading=False,
        )

        for panel in (ax_price, ax_vol):
            panel.set_facecolor(_PANEL_BG)
            panel.grid(True, color="#1e293b", linestyle="--", linewidth=0.7, alpha=0.85)
            panel.yaxis.tick_right()
            panel.tick_params(axis="y", colors=_TEXT_MUTED, labelsize=8.5)
            for spine in panel.spines.values():
                spine.set_color(_CARD_BORDER)

        x_idx = np.arange(len(chart_df))
        ma20_vals = chart_df["MA20"].to_numpy(dtype=float)
        ma50_vals = chart_df["MA50"].to_numpy(dtype=float)

        ax_price.plot(x_idx, ma20_vals, color="#38bdf8", linewidth=1.7, zorder=4)
        ax_price.plot(x_idx, ma50_vals, color="#fbbf24", linewidth=1.7, zorder=4)

        # 20-bar linear regression trendline
        win = min(20, len(chart_df))
        x_trend = x_idx[-win:]
        y_trend_raw = chart_df["Close"].tail(win).to_numpy(dtype=float)
        slope, intercept = np.polyfit(x_trend.astype(float), y_trend_raw, 1)
        ax_price.plot(
            x_trend,
            slope * x_trend + intercept,
            color="#c084fc",
            linestyle="--",
            linewidth=1.6,
            zorder=5,
        )

        # Reward / Risk zone boxes on rightmost 10 bars
        zone_x = x_idx[-min(10, len(x_idx)):]
        ax_price.fill_between(zone_x, entry_price, tp1, color="#22c55e", alpha=0.14, zorder=2)
        ax_price.fill_between(zone_x, sl, entry_price, color="#ef4444", alpha=0.14, zorder=2)

        y_top = max(high_60, float(tp1))
        y_bot = min(low_60, float(sl))
        y_span = max(y_top - y_bot, float(entry_price) * 0.03)
        ax_price.set_ylim(y_bot - 0.12 * y_span, y_top + 0.14 * y_span)

        # Level lines + right-axis pills
        levels = [
            (tp1, "#22c55e", "#052e16", f" TP1 {tp1:,} "),
            (entry_price, "#ffd54f", "#090f1d", f" Entry {entry_price:,} "),
            (sl, "#ef4444", "#ffffff", f" SL {sl:,} "),
        ]
        for level_val, bg_color, fg_color, label_text in levels:
            ax_price.axhline(level_val, color=bg_color, linestyle="--", linewidth=1.2, alpha=0.9, zorder=5)
            ax_price.text(
                1.006,
                level_val,
                label_text,
                color=fg_color,
                fontsize=8.0,
                fontweight="bold",
                va="center",
                ha="left",
                transform=ax_price.get_yaxis_transform(),
                bbox={"boxstyle": "round,pad=0.20", "facecolor": bg_color, "edgecolor": "none"},
                clip_on=False,
            )

        legend_handles = [
            Line2D([0], [0], color="#38bdf8", lw=2.0, label=f"Rata-rata 1 Bln: {ma20_last:,.0f}"),
            Line2D([0], [0], color="#fbbf24", lw=2.0, label=f"Rata-rata 2,5 Bln: {ma50_last:,.0f}"),
            Line2D([0], [0], color="#c084fc", lw=1.6, ls="--", label="Garis Tren 20H"),
            Line2D([0], [0], color="#22c55e", lw=1.6, ls="--", label=f"Target Untung (TP1): {tp1:,}"),
            Line2D([0], [0], color="#ffd54f", lw=1.6, ls="--", label=f"Area Beli: {entry_price:,}"),
            Line2D([0], [0], color="#ef4444", lw=1.6, ls="--", label=f"Batas Rugi (SL): {sl:,}"),
        ]
        leg = ax_price.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.015),
            ncol=3,
            frameon=True,
            facecolor=_CARD_BG,
            edgecolor=_CARD_BORDER,
            framealpha=0.95,
            fontsize=8.0,
            labelcolor=_TEXT_PRIMARY,
            columnspacing=1.2,
        )
        leg.set_zorder(10)

        ax_price.set_ylabel("")
        ax_price.tick_params(axis="x", labelbottom=False)
        ax_price.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))

        # 3. Volume Panel
        if avg_vol20 > 0:
            ax_vol.axhline(avg_vol20, color="#94a3b8", linestyle="--", linewidth=1.0, alpha=0.85)
        ax_vol.yaxis.set_major_formatter(FuncFormatter(_format_volume_axis))
        ax_vol.set_ylabel("")
        ax_vol.tick_params(axis="x", colors=_TEXT_MUTED, labelsize=8.3, rotation=0)
        for lbl in ax_vol.get_xticklabels():
            lbl.set_rotation(0)
            lbl.set_horizontalalignment("center")
        ax_vol.text(
            0.01,
            0.84,
            f"Ramai/Sepi Transaksi: {vol_status}",
            color=vol_color,
            fontsize=8.4,
            fontweight="bold",
            transform=ax_vol.transAxes,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": _BG_DARK, "edgecolor": _CARD_BORDER, "alpha": 0.92},
        )

        # 4. Beginner Footer Guide
        ax_footer.set_facecolor(_BG_DARK)
        ax_footer.axis("off")
        footer_box = FancyBboxPatch(
            (0.0, 0.08),
            1.0,
            0.82,
            boxstyle="round,pad=0.005,rounding_size=0.015",
            facecolor=_CARD_BG,
            edgecolor=_CARD_BORDER,
            linewidth=0.9,
            transform=ax_footer.transAxes,
            clip_on=False,
        )
        ax_footer.add_patch(footer_box)
        ax_footer.text(
            0.5,
            0.49,
            (
                "Zona Hijau = Area Target Untung  |  Zona Merah = Area Batas Rugi (Disiplin Cut Loss)  |  "
                "Verifikasi Bid/Offer di aplikasi sekuritas Anda sebelum order"
            ),
            color=_TEXT_MUTED,
            fontsize=8.0,
            ha="center",
            va="center",
            transform=ax_footer.transAxes,
        )

        fig.savefig(str(output_path), dpi=150, facecolor=_BG_DARK)
    finally:
        plt.close("all")

    return output_path


def render_stock_chart_subprocess(
    output_path: Path,
    ticker: str,
    action: str,
    entry_price: int,
    tp1: int,
    sl: int,
    rr_ratio: float,
    ihsg_regime: str = "SIDEWAYS",
    pillars_agreed: int = 0,
    playbook_version_id: str = "v1.0.0",
    timeout: int = 45,
) -> Path | None:
    """Render Stock Signal Chart PNG in an ephemeral subprocess to release 100% RAM."""
    cmd = [
        sys.executable,
        "-m",
        "hermes_idx.market.stock_chart",
        "--output",
        str(output_path),
        "--ticker",
        normalize_ticker(ticker),
        "--action",
        action,
        "--entry",
        str(entry_price),
        "--tp1",
        str(tp1),
        "--sl",
        str(sl),
        "--rr",
        f"{rr_ratio:.2f}",
        "--regime",
        ihsg_regime,
        "--pillars",
        str(pillars_agreed),
        "--playbook",
        playbook_version_id,
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if proc.returncode == 0 and output_path.is_file() and output_path.stat().st_size > 0:
        return output_path
    return None


def main() -> int:
    """CLI entrypoint for ephemeral stock signal chart rendering."""
    parser = argparse.ArgumentParser(description="Render IDX Stock Signal Chart PNG.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--action", default="WAIT")
    parser.add_argument("--entry", required=True, type=int)
    parser.add_argument("--tp1", required=True, type=int)
    parser.add_argument("--sl", required=True, type=int)
    parser.add_argument("--rr", required=True, type=float)
    parser.add_argument("--regime", default="SIDEWAYS")
    parser.add_argument("--pillars", default=0, type=int)
    parser.add_argument("--playbook", default="v1.0.0")
    args = parser.parse_args()

    norm = normalize_ticker(args.ticker)
    df = yf.Ticker(f"{norm}.JK").history(period="6mo", interval="1d")
    if df.empty:
        return 1

    render_stock_chart_from_df(
        df=df,
        output_path=args.output,
        ticker=norm,
        action=args.action,
        entry_price=args.entry,
        tp1=args.tp1,
        sl=args.sl,
        rr_ratio=args.rr,
        ihsg_regime=args.regime,
        pillars_agreed=args.pillars,
        playbook_version_id=args.playbook,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
