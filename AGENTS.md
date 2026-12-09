# AGENTS.md — Hermes-IDX Workspace Instructions

Workspace ini adalah proyek **Hermes-IDX** (*Autonomous Self-Improving IDX Trading Co-Pilot* untuk BEI).

## Aturan Wajib Agen
1. Baca dan patuhi sepenuhnya `CORE_RULES.md` (*IMMUTABLE* — jangan pernah memodifikasi file ini).
2. Gunakan `STRATEGY_PLAYBOOK.md` sebagai acuan strategi aktif (saat ini `v1.0.0`).
3. Jangan membuat panggilan HTTP langsung ke `stock.arjum.com` atau `zapi.ink` dari luar wrapper Python — selalu gunakan skrip/modul di `src/hermes_idx/clients/` agar kuota 1.000 req/hari IDX Edge dan 25 Zap/hari (600 Zap/bulan) Zapi terjaga.

## Lingkungan & Perintah Operasional (Windows)
- **Python Virtual Environment:** `.venv\Scripts\python.exe`
- **Database SQLite (WAL + FTS5):** `data/hermes_idx.db`
- **Audit Konektivitas & Kuota API:**
  `.\.venv\Scripts\python.exe scripts/audit_apis.py`
- **Daily Heartbeat (08.20 WIB):**
  `.\.venv\Scripts\python.exe scripts/run_heartbeat.py` (tambahkan `--dry-run --force` untuk simulasi tanpa mengirim ke Telegram)
- **Telegram Control Bot (`/pause`, `/resume`, `/status`):**
  `.\.venv\Scripts\python.exe scripts/run_bot.py`
- **Unit Test Suite:**
  `.\.venv\Scripts\pytest.exe -v`
