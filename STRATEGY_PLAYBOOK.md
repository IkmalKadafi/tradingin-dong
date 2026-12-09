# STRATEGY_PLAYBOOK.md (TUNABLE)

`playbook_version_id: v1.0.0`

File ini bersifat **TUNABLE**. Perubahan parameter strategi hanya boleh diusulkan setelah evaluasi data historis dan wajib mendapat persetujuan pengguna melalui `/approve` (dapat dibatalkan kapan saja dengan `/rollback`).

## 1. Two-Stage Funnel
- **Stage 1 (Python Deterministik — Zero LLM Token):** Screening kuantitatif, *Holiday Gate* (`idx_holidays.json`), pengecekan rezim IHSG (`^JKSE`), dan *Hard Veto* menyaring universe saham BEI menjadi maksimal **3–5 kandidat terbaik**.
- **Stage 2 (Multi-Lens Gemini):** Hanya kandidat lolos Stage 1 yang masuk analisis 4 lensa spesialis dengan output JSON tervalidasi Pydantic.

## 2. Adaptasi Rezim IHSG (FR-01)
- **BULLISH:** Sinyal *breakout* dan *buy on weakness* berjalan normal; target *take profit* standar/agresif.
- **SIDEWAYS:** Perketat syarat konfluensi (wajib konfirmasi volume + *broker flow* EOD positif); target *take profit* konservatif.
- **BEARISH:** Mode defensif (`CASH IS KING / WAIT`), hanya izinkan *oversold bounce* sangat selektif dengan ukuran lot diperkecil.

## 3. Parameter Manajemen Risiko Virtual (FR-09)
- **Modal Virtual Awal:** Rp 100.000.000
- **Risiko Maksimal per Transaksi:** 1.5% ekuitas
- **Maksimal Posisi Terbuka Paralel:** 5 emiten
- **Friksi Simulasi BEI:** Fee beli 0.15%, fee jual 0.25%, estimasi *slippage* 0.20%, 1 lot = 100 lembar
- **Anti-Spam Cooldown:** Maksimal 1 sinyal `BUY` per emiten per 24 jam
