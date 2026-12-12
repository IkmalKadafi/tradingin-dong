#!/usr/bin/env bash
set -euo pipefail

# Idempotent Ubuntu 22.04/24.04 provisioning for Hermes-IDX 24/7 (1 vCPU, 1 GB RAM + 2 GB Swap)

APP_DIR="${APP_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RUN_USER="${RUN_USER:-${SUDO_USER:-$USER}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ "${EUID}" -ne 0 ]]; then
  echo "[ERROR] Jalankan script ini dengan sudo: sudo bash deploy/vps_setup.sh"
  exit 1
fi

cd "${APP_DIR}"

echo "=== [1/5] Mengatur Zona Waktu Asia/Jakarta ==="
timedatectl set-timezone Asia/Jakarta

echo "=== [2/5] Menyiapkan Swap 2 GB (/swapfile) ==="
if ! swapon --show | grep -q "/swapfile"; then
  if [[ ! -f /swapfile ]]; then
    fallocate -l 2G /swapfile || dd if=/dev/zero of=/swapfile bs=1M count=2048
    chmod 600 /swapfile
    mkswap /swapfile
  fi
  swapon /swapfile
fi

if ! grep -q "^/swapfile " /etc/fstab; then
  echo "/swapfile none swap sw 0 0" >> /etc/fstab
fi

sysctl -w vm.swappiness=10
if ! grep -q "^vm.swappiness=" /etc/sysctl.conf; then
  echo "vm.swappiness=10" >> /etc/sysctl.conf
fi

echo "=== [3/5] Instalasi Paket OS & Python Virtual Environment ==="
apt-get update -y
apt-get install -y "${PYTHON_BIN}-venv" python3-pip sqlite3 unzip

if [[ ! -d "${APP_DIR}/.venv" ]]; then
  sudo -u "${RUN_USER}" "${PYTHON_BIN}" -m venv "${APP_DIR}/.venv"
fi

sudo -u "${RUN_USER}" "${APP_DIR}/.venv/bin/pip" install --upgrade pip
sudo -u "${RUN_USER}" "${APP_DIR}/.venv/bin/pip" install -e "${APP_DIR}"

echo "=== [4/5] Verifikasi .env & Inisialisasi Database ==="
if [[ ! -f "${APP_DIR}/.env" ]]; then
  echo "[ERROR] File ${APP_DIR}/.env tidak ditemukan. Salin dari .env.example dan isi API key sebelum melanjutkan."
  exit 1
fi

sudo -u "${RUN_USER}" env -C "${APP_DIR}" "${APP_DIR}/.venv/bin/python" -c "from hermes_idx.config import load_settings; from hermes_idx.db.database import init_db; s = load_settings(); init_db(s.env.db_path)"

echo "=== [5/5] Instalasi Unit & Timer systemd ==="
for unit_file in "${APP_DIR}"/deploy/systemd/*.service "${APP_DIR}"/deploy/systemd/*.timer; do
  unit_name="$(basename "${unit_file}")"
  sed \
    -e "s|/opt/hermes-idx|${APP_DIR}|g" \
    -e "s|__RUN_USER__|${RUN_USER}|g" \
    "${unit_file}" > "/etc/systemd/system/${unit_name}"
done

systemctl daemon-reload
systemctl enable --now hermes-idx-bot.service
systemctl enable --now hermes-idx-heartbeat.timer
systemctl enable --now hermes-idx-eod.timer
systemctl enable --now hermes-idx-intraday.timer
systemctl enable --now hermes-idx-paper-update.timer
systemctl enable --now hermes-idx-backup.timer

echo "=== Provisioning Selesai ==="
sudo -u "${RUN_USER}" env -C "${APP_DIR}" "${APP_DIR}/.venv/bin/python" "${APP_DIR}/scripts/healthcheck.py"
