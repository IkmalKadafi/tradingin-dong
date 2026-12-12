# Panduan Migrasi & Operasional VPS Linux 24/7 (`hermes-idx`)

Panduan ini mengikuti **PRD Bab 5 & Bab 7 Fase 4** untuk menjalankan **Hermes-IDX** secara stabil 24/7 di VPS Ubuntu (spesifikasi minimal `1 vCPU`, `1 GB RAM`, + **`2 GB Swap`**) menggunakan **`systemd`**.

---

## 1. Persiapan Backup dari Laptop Windows
1. Pastikan seluruh data transaksi, cache, dan memori episodik FTS5 terbaru aman dengan membuat arsip `.zip` konsisten WAL:
   ```powershell
   .\.venv\Scripts\python.exe scripts/backup_db.py --keep-local
   ```
2. Salin arsip `data/backups/hermes_idx_backup_*.zip` dan file `.env` ke folder aman lokal Anda.

---

## 2. Clone Repo & Provisioning VPS Ubuntu (`deploy/vps_setup.sh`)
Masuk ke VPS Ubuntu via SSH lalu jalankan:
```bash
sudo mkdir -p /opt/hermes-idx
sudo chown "$USER":"$USER" /opt/hermes-idx
git clone https://github.com/IkmalKadafi/tradingin-dong.git /opt/hermes-idx
cd /opt/hermes-idx
```

Unggah `.env` dari laptop ke `/opt/hermes-idx/.env` (pastikan izin `chmod 600 .env`), lalu jalankan skrip provisioning idempoten yang menyiapkan **Swap 2 GB**, zona waktu **`Asia/Jakarta`**, `.venv`, dan seluruh unit **`systemd`**:
```bash
sudo bash deploy/vps_setup.sh
```

> **Catatan Arsitektur Memori (1 GB RAM):**
> - Service bot Telegram (`hermes-idx-bot.service`) dan setiap timer scheduler (`heartbeat`, `eod`, `intraday`, `paper-update`, `backup`) dibatasi `MemoryHigh=384M` & `MemoryMax=512M`.
> - Tugas berat (*chart rendering* `mplfinance` dan *backtester* lokal) berjalan sebagai *ephemeral subprocess* sehingga 100% RAM langsung kembali ke OS begitu proses selesai.

---

## 3. Restore Database SQLite dari Arsip `.zip`
Jika memindahkan histori transaksi dari laptop Windows ke VPS:
```bash
cd /opt/hermes-idx
unzip -o /path/to/hermes_idx_backup_YYYYMMDD_HHMMSS.zip -d data/
.venv/bin/python scripts/healthcheck.py --strict-env
```
Pastikan output menunjukkan `[HEALTHCHECK_OK]` dengan `sqlite=wal/integrity=True`.

---

## 4. Jadwal `systemd` Timers & Monitoring
Skrip `deploy/vps_setup.sh` mengaktifkan 1 *service* 24/7 dan 5 *timer* (WIB):
- `hermes-idx-bot.service` — Listener bot Telegram (`/pause`, `/resume`, `/status`, `/fill`, `/close`, `/portfolio`, `/deepdive`, `/approve`, `/rollback`, `/stats`).
- `hermes-idx-heartbeat.timer` — `08:20 WIB` (Senin–Jumat).
- `hermes-idx-eod.timer` — `17:45 WIB` (Senin–Jumat).
- `hermes-idx-intraday.timer` — Tiap 30 menit `09:00–15:30 WIB` (Senin–Jumat).
- `hermes-idx-paper-update.timer` — `18:15 WIB` (Senin–Jumat, *Triple-Barrier* + *Circuit Breaker*).
- `hermes-idx-backup.timer` — Minggu `20:00 WIB` (backup `.zip` ke Telegram).

Perintah monitoring rutin di VPS:
```bash
systemctl status hermes-idx-bot.service
systemctl list-timers 'hermes-idx-*'
journalctl -u hermes-idx-bot.service -n 50 --no-pager
free -h
swapon --show
.venv/bin/python scripts/healthcheck.py --strict-env --json
```

---

## 5. Kriteria Exit Gate Fase 4
Fase 4 dinyatakan lulus apabila:
1. Terkumpul minimal **30–50 transaksi virtual** dengan evaluasi `shadow_veto_log` (`scripts/report_stats.py --veto-audit`) dan simulasi kalibrasi *backtester* (`scripts/run_backtest.py`).
2. Bot Telegram dan seluruh *systemd timer* berjalan stabil **24/7 selama 2 minggu berturut-turut** di VPS tanpa *OOM crash*, terverifikasi via *Daily Heartbeat* dan `scripts/healthcheck.py`.
