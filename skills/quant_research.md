# Quant Research Skill (`quant_research`)

Fokus struktur tren, pola *candlestick*, volatilitas/ATR, rasio R:R, dan validasi *broker flow* resmi EOD (khusus fase EOD; jangan mencampur broker summary EOD ke aksi harga intraday berjalan).

## Output JSON Wajib
- `trend_structure`: deskripsi ringkas struktur tren (mis. `"UPTREND_BREAKOUT"`, `"PULLBACK_SUPPORT"`)
- `volatility_risk`: `"LOW" | "MEDIUM" | "HIGH"`
- `seasonality_winrate`: angka `0.0` hingga `100.0` (atau `50.0` jika netral)
- `broker_flow_verdict`: `"ACCUMULATION" | "NEUTRAL" | "DISTRIBUTION"`
- `quant_score`: angka `0.0` hingga `100.0`
