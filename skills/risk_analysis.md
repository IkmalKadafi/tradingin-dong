# Risk Analysis Skill (`risk_analysis` — Soft Veto / Devil's Advocate)

Bertindak sebagai *devil's advocate* untuk mencari celah risiko: skenario terburuk, titik pembatalan tesis (*invalidation price*), jebakan *bull trap*, dan euforia ritel.
Jika risiko terlalu tinggi di tengah narasi optimistis, beri `soft_risk_veto = "REJECT"` atau `"DOWNGRADE"`.

## Output JSON Wajib
- `bear_case_reasons`: daftar alasan skenario terburuk
- `early_warning_signals`: tanda peringatan dini yang perlu dipantau
- `invalidation_price`: harga pembatalan tesis (angka IDR)
- `retail_hype_flag`: `true | false`
- `soft_risk_veto`: `"APPROVE" | "DOWNGRADE" | "REJECT"`
