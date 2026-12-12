---
name: hermes-idx-ops
description: Operational runbook for Hermes-IDX (IDX trading co-pilot): Daily Heartbeat, API quota audit, pause/resume state, and strict FR-07 budget governance.
---

# Hermes-IDX Operations Skill

Gunakan skill ini saat mengelola operasional harian, audit API, atau pengecekan status **Hermes-IDX** di workspace `d:\Dafi lab\Trading Bot`.

## Guardrails Wajib
1. Selalu hormati `CORE_RULES.md` (*IMMUTABLE*) dan `STRATEGY_PLAYBOOK.md`.
2. **Dilarang** memanggil endpoint `zapi.ink` atau `stock.arjum.com` secara bebas (*free tool-call*) untuk tugas rutin. Selalu jalankan skrip wrapper Python di bawah `.venv\Scripts\python.exe`.
3. Seluruh data berita eksternal wajib diproses melalui sanitizer `<untrusted_text>`.

## Prosedur Operasional

### 1. Audit API & Kuota (`stock.arjum.com` + `zapi.ink`)
- Cek saldo kuota lokal tanpa request jaringan:
  ```powershell
  .\.venv\Scripts\python.exe scripts/audit_apis.py --dry-run
  ```
- Audit konektivitas live (1 request per API):
  ```powershell
  .\.venv\Scripts\python.exe scripts/audit_apis.py
  ```

### 2. Daily Heartbeat (08.20 WIB pada Hari Bursa)
- Simulasi penuh (mengabaikan libur bursa & tidak mengirim ke Telegram):
  ```powershell
  .\.venv\Scripts\python.exe scripts/run_heartbeat.py --dry-run --force
  ```
- Eksekusi terjadwal hari bursa (otomatis dilewati jika akhir pekan / tanggal di `config/idx_holidays.json`):
  ```powershell
  .\.venv\Scripts\python.exe scripts/run_heartbeat.py
  ```

### 3. Kontrol Bot Telegram (`/pause`, `/resume`, `/status`, `/fill`, `/close`, `/portfolio`, `/deepdive`, `/approve`, `/rollback`, `/stats`, `/reset_cb`)
- Jalankan listener bot:
  ```powershell
  .\.venv\Scripts\python.exe scripts/run_bot.py
  ```
- Pastikan perintah hanya diproses dari `TELEGRAM_CHAT_ID` yang terdaftar di `.env`.

### 4. Pipeline Sinyal Fase 2 (FR-02 EOD vs Intraday)
- **EOD Deep Scan (17.45 WIB, Hari Bursa):**
  ```powershell
  .\.venv\Scripts\python.exe scripts/run_eod.py
  ```
- **Intraday Trigger (09.30–15.30 WIB, Hari Bursa):**
  ```powershell
  .\.venv\Scripts\python.exe scripts/run_intraday.py
  ```

### 5. Fase 3: Deepdive On-Demand & Auto-Backup SQLite Mingguan (Minggu 20.00 WIB)
- **On-Demand Deepdive 1 Saham (Pluang Order Book + Stockbit Stream):**
  ```powershell
  .\.venv\Scripts\python.exe scripts/run_deepdive.py BBCA
  ```
- **Weekly Compressed SQLite Backup (Minggu 20.00 WIB, `0 20 * * 0`):**
  ```powershell
  .\.venv\Scripts\python.exe scripts/backup_db.py
  ```
  *(Tambahkan `--dry-run` untuk menguji backup + restore lokal tanpa mengirim ke Telegram).*

### 6. Fase 4: Update Paper Trading Harian, KPI & Backtest
- **Daily Paper Trading & Triple-Barrier Update (18.15 WIB, Hari Bursa):**
  ```powershell
  .\.venv\Scripts\python.exe scripts/update_paper_positions.py
  ```
- **Laporan KPI Bab 6 & Audit Shadow Veto:**
  ```powershell
  .\.venv\Scripts\python.exe scripts/report_stats.py --veto-audit
  ```
- **Ephemeral Local Backtest & Usulan Kalibrasi Playbook:**
  ```powershell
  .\.venv\Scripts\python.exe scripts/run_backtest.py --dry-run
  ```
