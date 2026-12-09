"""Ephemeral subprocess dashboard renderer for IHSG (^JKSE) in plain Indonesian."""

import argparse
import subprocess
import sys
import textwrap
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

_BG_DARK = "#090f1d"
_PANEL_BG = "#111b2e"
_CARD_BG = "#121d33"
_CARD_BORDER = "#243452"
_TEXT_PRIMARY = "#f8fafc"
_TEXT_MUTED = "#94a3b8"


def build_plain_indonesian_summary(
    regime: str,
    close: float,
    ma20: float,
    ma50: float,
    sentiment_score: float | None,
) -> str:
    """Build a short, jargon-free Indonesian market takeaway for everyday readers."""
    upper = regime.upper()
    news_neg = sentiment_score is not None and sentiment_score <= -0.2
    news_pos = sentiment_score is not None and sentiment_score >= 0.2

    if upper == "BEARISH":
        if close >= ma20:
            msg = (
                "IHSG mulai mencoba bangkit tipis di atas rata-rata 1 bulan, "
                "tapi tren besarnya masih turun. Sebaiknya tetap sabar dan hindari belanja terburu-buru."
            )
        else:
            msg = (
                "Harga masih di bawah rata-rata 1 bulan dan 2,5 bulan — tekanan jual masih kuat. "
                "Lebih aman pegang uang tunai dulu sambil tunggu pasar tenang."
            )
        if news_neg:
            msg += " Berita pasar juga cenderung negatif."
        return msg

    if upper == "BULLISH":
        msg = (
            "Harga berada di atas rata-rata 1 bulan dan 2,5 bulan — tren pasar sedang sehat dan naik. "
            "Peluang cari saham unggulan terbuka, tetap batasi risiko."
        )
        if news_pos:
            msg += " Sentimen berita ikut mendukung."
        return msg

    if upper == "SIDEWAYS":
        return (
            "IHSG sedang bergerak naik-turun datar dan belum punya arah kuat. "
            "Pilih saham yang benar-benar ramai pembelinya saja, jangan terburu-buru."
        )

    return "Data pergerakan pasar belum lengkap; pantau pembukaan pasar terlebih dahulu."


def _regime_visuals(regime: str) -> tuple[str, str, str, str, str]:
    """Return (accent, status_label, status_sub, advice_title, advice_body)."""
    upper = regime.upper()
    if upper == "BULLISH":
        return (
            "#22c55e",
            "LAGI NAIK",
            "Tren sehat, pembeli lebih kuat",
            "Boleh Cari Peluang",
            "Pasar mendukung, tetap\npasang batas rugi",
        )
    if upper == "SIDEWAYS":
        return (
            "#f59e0b",
            "LAGI DATAR",
            "Naik-turun sempit, belum jelas",
            "Pilih-Pilih Saham",
            "Beli secukupnya di saham\nyang jelas ramai pembeli",
        )
    if upper == "BEARISH":
        return (
            "#ef4444",
            "LAGI LESU",
            "Tren masih turun, rawan koreksi",
            "Tahan Dulu",
            "Utamakan simpan cash,\nhindari belanja agresif",
        )
    return (
        "#94a3b8",
        upper,
        "Data pasar belum lengkap",
        "Tunggu & Pantau",
        "Tunggu data lengkap\nsebelum ambil posisi",
    )


def _sentiment_visuals(score: float | None) -> tuple[str, str]:
    if score is None:
        return "#94a3b8", "Belum Tersedia"
    if score >= 0.2:
        return "#22c55e", f"{score:+.2f} (Cenderung Positif)"
    if score <= -0.2:
        return "#ef4444", f"{score:+.2f} (Cenderung Negatif)"
    return "#f59e0b", f"{score:+.2f} (Netral / Campuran)"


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


def _callout_alignment(idx: int, total: int) -> tuple[str, float]:
    """Choose horizontal alignment & offset so on-chart pills never clip edges."""
    if idx <= 9:
        return "left", 1.2
    if idx >= total - 10:
        return "right", -1.2
    return "center", 0.0


def render_ihsg_chart_from_df(
    df: pd.DataFrame,
    output_path: Path,
    regime: str,
    close: float | None = None,
    change_pct: float | None = None,
    sentiment_score: float | None = None,
    action_stance: str = "",  # kept for backward compatibility
) -> Path:
    """Render a plain-Indonesian 60-day IHSG Market Dashboard PNG."""
    del action_stance
    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    full_df = df[required_cols].dropna().copy()
    if full_df.empty:
        raise ValueError("OHLCV DataFrame is empty; cannot render IHSG chart.")

    if not isinstance(full_df.index, pd.DatetimeIndex):
        full_df.index = pd.to_datetime(full_df.index)
    if full_df.index.tz is not None:
        full_df.index = full_df.index.tz_localize(None)

    full_df["MA20"] = full_df["Close"].rolling(20, min_periods=1).mean()
    full_df["MA50"] = full_df["Close"].rolling(50, min_periods=1).mean()

    chart_df = full_df.tail(60).copy()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    latest_close = close if close is not None else float(chart_df["Close"].iloc[-1])
    highs = chart_df["High"].to_numpy(dtype=float)
    lows = chart_df["Low"].to_numpy(dtype=float)
    idx_high = int(np.argmax(highs))
    idx_low = int(np.argmin(lows))
    high_60 = float(highs[idx_high])
    low_60 = float(lows[idx_low])
    ma20_last = float(chart_df["MA20"].iloc[-1])
    ma50_last = float(chart_df["MA50"].iloc[-1])
    dist_from_high_pct = ((latest_close - high_60) / high_60 * 100.0) if high_60 else 0.0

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

    regime_color, regime_label, regime_sub, advice_title, advice_body = _regime_visuals(regime)
    sent_color, sent_label = _sentiment_visuals(sentiment_score)
    summary_text = build_plain_indonesian_summary(
        regime=regime,
        close=latest_close,
        ma20=ma20_last,
        ma50=ma50_last,
        sentiment_score=sentiment_score,
    )

    fig = plt.figure(figsize=(12.6, 9.6), facecolor=_BG_DARK)
    gs = GridSpec(
        5,
        1,
        height_ratios=[1.38, 0.92, 4.35, 1.35, 0.38],
        hspace=0.22,
        figure=fig,
        left=0.045,
        right=0.912,
        top=0.958,
        bottom=0.025,
    )

    ax_header = fig.add_subplot(gs[0])
    ax_summary = fig.add_subplot(gs[1])
    ax_price = fig.add_subplot(gs[2])
    ax_vol = fig.add_subplot(gs[3], sharex=ax_price)
    ax_footer = fig.add_subplot(gs[4])

    try:
        # 1. Header & 4 KPI Cards
        ax_header.set_facecolor(_BG_DARK)
        ax_header.axis("off")

        last_date_str = chart_df.index[-1].strftime("%d %b %Y")
        ax_header.text(
            0.0,
            0.97,
            "PANTAUAN PASAR SAHAM INDONESIA (IHSG)",
            color=_TEXT_PRIMARY,
            fontsize=14.0,
            fontweight="bold",
            va="top",
            transform=ax_header.transAxes,
        )
        ax_header.text(
            1.0,
            0.96,
            f"Data 3 Bulan Terakhir  |  Update: {last_date_str}",
            color=_TEXT_MUTED,
            fontsize=9.2,
            ha="right",
            va="top",
            transform=ax_header.transAxes,
        )

        # Card 1: Kondisi Pasar
        _draw_card(ax_header, 0.00, 0.04, 0.235, 0.72, regime_color)
        ax_header.text(0.018, 0.65, "KONDISI PASAR", color=_TEXT_MUTED, fontsize=8.0, fontweight="bold", transform=ax_header.transAxes)
        ax_header.text(0.018, 0.40, regime_label, color=regime_color, fontsize=11.5, fontweight="bold", transform=ax_header.transAxes)
        ax_header.text(0.018, 0.14, regime_sub, color=_TEXT_MUTED, fontsize=7.8, transform=ax_header.transAxes)

        # Card 2: Harga IHSG
        chg_val = change_pct if change_pct is not None else 0.0
        chg_color = "#22c55e" if chg_val >= 0 else "#ef4444"
        _draw_card(ax_header, 0.255, 0.04, 0.235, 0.72, "#38bdf8")
        ax_header.text(0.273, 0.65, "HARGA IHSG", color=_TEXT_MUTED, fontsize=8.0, fontweight="bold", transform=ax_header.transAxes)
        ax_header.text(0.273, 0.40, f"{latest_close:,.2f}", color=_TEXT_PRIMARY, fontsize=12.8, fontweight="bold", transform=ax_header.transAxes)
        ax_header.text(
            0.273,
            0.14,
            f"Hari ini {chg_val:+.2f}%  |  {dist_from_high_pct:+.1f}% dr puncak",
            color=chg_color,
            fontsize=7.8,
            fontweight="bold",
            transform=ax_header.transAxes,
        )

        # Card 3: Arah Berita + Gauge Bar
        _draw_card(ax_header, 0.510, 0.04, 0.235, 0.72, sent_color)
        ax_header.text(0.528, 0.65, "ARAH BERITA", color=_TEXT_MUTED, fontsize=8.0, fontweight="bold", transform=ax_header.transAxes)
        ax_header.text(0.528, 0.41, sent_label, color=sent_color, fontsize=10.3, fontweight="bold", transform=ax_header.transAxes)

        gx0, gx1, gy = 0.528, 0.724, 0.22
        ax_header.plot([gx0, gx1], [gy, gy], color="#334155", linewidth=4.5, solid_capstyle="round", transform=ax_header.transAxes)
        mid = (gx0 + gx1) / 2.0
        ax_header.plot([gx0, gx0 + (gx1 - gx0) * 0.35], [gy, gy], color="#ef4444", linewidth=3.2, alpha=0.7, transform=ax_header.transAxes)
        ax_header.plot([gx0 + (gx1 - gx0) * 0.65, gx1], [gy, gy], color="#22c55e", linewidth=3.2, alpha=0.7, transform=ax_header.transAxes)
        if sentiment_score is not None:
            clamped = max(-1.0, min(1.0, sentiment_score))
            marker_x = mid + clamped * ((gx1 - gx0) / 2.0)
            ax_header.scatter([marker_x], [gy], color="#ffffff", edgecolor=sent_color, s=55, zorder=5, transform=ax_header.transAxes)
        ax_header.text(gx0, 0.08, "Negatif", color=_TEXT_MUTED, fontsize=6.9, ha="left", transform=ax_header.transAxes)
        ax_header.text(gx1, 0.08, "Positif", color=_TEXT_MUTED, fontsize=6.9, ha="right", transform=ax_header.transAxes)

        # Card 4: Saran Singkat
        _draw_card(ax_header, 0.765, 0.04, 0.235, 0.72, "#a855f7")
        ax_header.text(0.783, 0.65, "SARAN SINGKAT", color=_TEXT_MUTED, fontsize=8.0, fontweight="bold", transform=ax_header.transAxes)
        ax_header.text(0.783, 0.42, advice_title, color=_TEXT_PRIMARY, fontsize=11.0, fontweight="bold", transform=ax_header.transAxes)
        ax_header.text(0.783, 0.11, advice_body, color=_TEXT_MUTED, fontsize=7.6, va="bottom", linespacing=1.25, transform=ax_header.transAxes)

        # 2. Kesimpulan Cepat Banner (leaves bottom ~20% breathing room above chart legend)
        ax_summary.set_facecolor(_BG_DARK)
        ax_summary.axis("off")
        _draw_card(ax_summary, 0.00, 0.22, 1.00, 0.74, regime_color)
        ax_summary.text(
            0.016,
            0.86,
            "KESIMPULAN CEPAT",
            color=regime_color,
            fontsize=8.3,
            fontweight="bold",
            va="top",
            transform=ax_summary.transAxes,
        )
        wrapped_summary = textwrap.fill(summary_text, width=118)
        ax_summary.text(
            0.016,
            0.66,
            wrapped_summary,
            color=_TEXT_PRIMARY,
            fontsize=8.7,
            va="top",
            linespacing=1.28,
            transform=ax_summary.transAxes,
        )

        # 3. Main Candlestick Panel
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

        # Soft glow + MA lines + trend ribbon
        ax_price.plot(x_idx, ma20_vals, color="#38bdf8", linewidth=3.4, alpha=0.18, zorder=3)
        ax_price.plot(x_idx, ma20_vals, color="#38bdf8", linewidth=1.8, zorder=4)
        ax_price.plot(x_idx, ma50_vals, color="#fbbf24", linewidth=3.4, alpha=0.18, zorder=3)
        ax_price.plot(x_idx, ma50_vals, color="#fbbf24", linewidth=1.8, zorder=4)

        ax_price.fill_between(
            x_idx,
            ma20_vals,
            ma50_vals,
            where=(ma20_vals >= ma50_vals),
            interpolate=True,
            color="#22c55e",
            alpha=0.12,
            zorder=2,
        )
        ax_price.fill_between(
            x_idx,
            ma20_vals,
            ma50_vals,
            where=(ma20_vals < ma50_vals),
            interpolate=True,
            color="#ef4444",
            alpha=0.12,
            zorder=2,
        )

        # Breathing room on Y-axis for direct peak/trough callouts
        y_span = max(high_60 - low_60, latest_close * 0.02)
        ax_price.set_ylim(low_60 - 0.14 * y_span, high_60 + 0.15 * y_span)

        # Key price levels
        ax_price.axhline(high_60, color="#ef4444", linestyle=":", linewidth=1.1, alpha=0.75, zorder=3)
        ax_price.axhline(low_60, color="#22c55e", linestyle=":", linewidth=1.1, alpha=0.75, zorder=3)
        ax_price.axhline(latest_close, color="#ffd54f", linestyle="--", linewidth=1.25, alpha=0.95, zorder=5)

        # Direct on-chart Peak & Trough callouts
        ha_high, dx_high = _callout_alignment(idx_high, len(chart_df))
        ax_price.scatter([idx_high], [high_60], color="#ef4444", s=28, zorder=6)
        ax_price.text(
            idx_high + dx_high,
            high_60 + 0.03 * y_span,
            f"Tertinggi: {high_60:,.0f}",
            color="#fecaca",
            fontsize=7.9,
            fontweight="bold",
            ha=ha_high,
            va="bottom",
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "#450a0a", "edgecolor": "#ef4444", "linewidth": 0.8},
            zorder=8,
        )

        ha_low, dx_low = _callout_alignment(idx_low, len(chart_df))
        ax_price.scatter([idx_low], [low_60], color="#22c55e", s=28, zorder=6)
        ax_price.text(
            idx_low + dx_low,
            low_60 - 0.03 * y_span,
            f"Terendah: {low_60:,.0f}",
            color="#bbf7d0",
            fontsize=7.9,
            fontweight="bold",
            ha=ha_low,
            va="top",
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "#052e16", "edgecolor": "#22c55e", "linewidth": 0.8},
            zorder=8,
        )

        # Right-axis highlight pill for latest close
        ax_price.text(
            1.006,
            latest_close,
            f" {latest_close:,.2f} ",
            color="#090f1d",
            fontsize=8.5,
            fontweight="bold",
            va="center",
            ha="left",
            transform=ax_price.get_yaxis_transform(),
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#ffd54f", "edgecolor": "none"},
            clip_on=False,
        )

        # Clean everyday-Indonesian Legend above ax_price
        legend_handles = [
            Line2D([0], [0], color="#38bdf8", lw=2.0, label=f"Rata-rata 1 Bln: {ma20_last:,.0f}"),
            Line2D([0], [0], color="#fbbf24", lw=2.0, label=f"Rata-rata 2,5 Bln: {ma50_last:,.0f}"),
            Line2D([0], [0], color="#ef4444", lw=1.3, ls=":", label=f"Tertinggi 3 Bln: {high_60:,.0f}"),
            Line2D([0], [0], color="#22c55e", lw=1.3, ls=":", label=f"Terendah 3 Bln: {low_60:,.0f}"),
            Line2D([0], [0], color="#ffd54f", lw=1.5, ls="--", label=f"Harga Sekarang: {latest_close:,.2f}"),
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
            fontsize=8.2,
            labelcolor=_TEXT_PRIMARY,
            columnspacing=1.4,
        )
        leg.set_zorder(10)

        ax_price.set_ylabel("")
        ax_price.tick_params(axis="x", labelbottom=False)
        ax_price.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))

        # 4. Volume Panel
        if avg_vol20 > 0:
            ax_vol.axhline(avg_vol20, color="#94a3b8", linestyle="--", linewidth=1.0, alpha=0.85)
            ax_vol.text(
                0.992,
                avg_vol20,
                " Rata-rata biasa ",
                color=_TEXT_MUTED,
                fontsize=7.3,
                va="bottom",
                ha="right",
                transform=ax_vol.get_yaxis_transform(),
            )
        ax_vol.yaxis.set_major_formatter(FuncFormatter(_format_volume_axis))
        ax_vol.set_ylabel("")
        ax_vol.tick_params(axis="x", colors=_TEXT_MUTED, labelsize=8.3, rotation=0)
        for label in ax_vol.get_xticklabels():
            label.set_rotation(0)
            label.set_horizontalalignment("center")
        ax_vol.text(
            0.01,
            0.84,
            f"Ramai/Sepi Transaksi: {vol_status}",
            color=vol_color,
            fontsize=8.5,
            fontweight="bold",
            transform=ax_vol.transAxes,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": _BG_DARK, "edgecolor": _CARD_BORDER, "alpha": 0.92},
        )

        # 5. Beginner Footer Guide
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
                "Cara Baca:  Batang Hijau = Harga Naik  |  Batang Merah = Harga Turun  |  "
                "Garis Biru = Rata-rata 1 Bulan  |  Garis Oranye = Rata-rata 2,5 Bulan"
            ),
            color=_TEXT_MUTED,
            fontsize=8.2,
            ha="center",
            va="center",
            transform=ax_footer.transAxes,
        )

        fig.savefig(str(output_path), dpi=160, facecolor=_BG_DARK)
    finally:
        plt.close("all")

    return output_path


def render_ihsg_chart_subprocess(
    output_path: Path,
    regime: str,
    close: float | None = None,
    change_pct: float | None = None,
    sentiment_score: float | None = None,
    action_stance: str = "",
    timeout: int = 45,
) -> Path | None:
    """Render IHSG dashboard PNG in a short-lived subprocess so RAM returns to OS immediately."""
    cmd = [
        sys.executable,
        "-m",
        "hermes_idx.market.ihsg_chart",
        "--output",
        str(output_path),
        "--regime",
        regime,
    ]
    if close is not None:
        cmd.extend(["--close", f"{close:.2f}"])
    if change_pct is not None:
        cmd.extend(["--change-pct", f"{change_pct:.2f}"])
    if sentiment_score is not None:
        cmd.extend(["--sentiment-score", f"{sentiment_score:.2f}"])
    if action_stance:
        cmd.extend(["--action-stance", action_stance])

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
    """CLI entrypoint for ephemeral ^JKSE dashboard rendering."""
    parser = argparse.ArgumentParser(description="Render IHSG (^JKSE) Market Dashboard PNG.")
    parser.add_argument("--output", required=True, type=Path, help="Output PNG path.")
    parser.add_argument("--regime", default="UNKNOWN", help="IHSG regime label.")
    parser.add_argument("--close", type=float, default=None, help="Latest IHSG close.")
    parser.add_argument("--change-pct", type=float, default=None, help="Daily change percent.")
    parser.add_argument("--sentiment-score", type=float, default=None, help="IHSG sentiment score.")
    parser.add_argument("--action-stance", default="", help="Short daily stance text.")
    args = parser.parse_args()

    df = yf.Ticker("^JKSE").history(period="6mo", interval="1d")
    if df.empty:
        return 1

    render_ihsg_chart_from_df(
        df=df,
        output_path=args.output,
        regime=args.regime,
        close=args.close,
        change_pct=args.change_pct,
        sentiment_score=args.sentiment_score,
        action_stance=args.action_stance,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
