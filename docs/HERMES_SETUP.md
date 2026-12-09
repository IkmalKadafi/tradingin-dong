# Panduan Setup Hermes Agent Lokal (`hermes-idx`)

Panduan singkat menghubungkan **Hermes Agent (v0.23.5)** dengan proyek `hermes-idx` di Windows untuk menyelesaikan **Exit Gate Fase 1**.

## 1. Setup Awal Hermes & Gateway Telegram
Jalankan wizard interaktif Hermes di PowerShell untuk memilih provider Gemini dan mengaktifkan gateway Telegram:
```powershell
hermes setup
```
Atau cek status komponen setelah setup:
```powershell
hermes doctor
hermes status
```

## 2. Isi `.env` Proyek
Salin `.env.example` menjadi `.env` di root `d:\Dafi lab\Trading Bot`, lalu isi seluruh kunci:
- `IDX_EDGE_API_KEY` (`stock.arjum.com`)
- `ZAPI_API_KEY` (`zapi.ink`)
- `GEMINI_API_KEY` (Google AI Studio)
- `TELEGRAM_BOT_TOKEN` & `TELEGRAM_CHAT_ID`

## 3. Trust Repo-Local Skill (`hermes-idx-ops`)
Dari folder `d:\Dafi lab\Trading Bot`, percayakan skill repo-local agar Hermes memuat `.hermes/skills/hermes-idx-ops/SKILL.md`, `CORE_RULES.md`, dan `STRATEGY_PLAYBOOK.md`:
```powershell
hermes skills trust
hermes skills list
```

## 4. Jadwalkan Daily Heartbeat 08.20 WIB (Senin–Jumat)
Daftarkan job cron harian pukul **08.20 WIB** (menggunakan wrapper Python yang sudah dilengkapi `idx_holidays.json` gate):
```powershell
hermes cron add "20 8 * * 1-5" "Jalankan .\.venv\Scripts\python.exe scripts/run_heartbeat.py di d:\Dafi lab\Trading Bot" --name hermes-idx-heartbeat
hermes cron list
```
*(Alternatif native Windows: jalankan `.\.venv\Scripts\python.exe scripts/run_heartbeat.py` melalui Task Scheduler pukul 08.20 WIB).*

## 5. Verifikasi Exit Gate Fase 1
1. Audit API live: `.\.venv\Scripts\python.exe scripts/audit_apis.py`
2. Uji kirim Heartbeat live: `.\.venv\Scripts\python.exe scripts/run_heartbeat.py --force`
3. Uji `/pause`, `/resume`, dan `/status` di Telegram saat `scripts/run_bot.py` aktif.
4. Pastikan Heartbeat terkirim 3 hari bursa berturut-turut tanpa error.
