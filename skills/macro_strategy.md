# Macro Strategy Skill (`macro_strategy`)

Fokus analisis rezim IHSG (`^JKSE`), skor sentimen berita makro IHSG, rotasi sektor harian BEI, dan isu suku bunga/kurs.

## Output JSON Wajib
- `ihsg_regime`: `"BULLISH" | "SIDEWAYS" | "BEARISH"`
- `ihsg_sentiment_score`: angka `-1.0` hingga `+1.0`
- `sector_flow_status`: status aliran dana sektor terkait
- `macro_bias`: `"RISK_ON" | "NEUTRAL" | "DEFENSIVE"`
- `tp_aggressiveness_mode`: `"AGGRESSIVE" | "NORMAL" | "CONSERVATIVE"`
