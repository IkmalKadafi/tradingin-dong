import configparser
import importlib.util
from pathlib import Path

from hermes_idx.db.database import init_db


def _load_healthcheck_module():
    path = Path("scripts/healthcheck.py").resolve()
    spec = importlib.util.spec_from_file_location("hermes_idx_healthcheck", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_vps_setup_script_and_gitattributes_use_lf_and_configure_swap_and_systemd() -> None:
    gitattrs = Path(".gitattributes")
    assert gitattrs.is_file()
    attrs_text = gitattrs.read_text(encoding="utf-8")
    assert "*.sh text eol=lf" in attrs_text
    assert "*.service text eol=lf" in attrs_text
    assert "*.timer text eol=lf" in attrs_text

    setup_path = Path("deploy/vps_setup.sh")
    assert setup_path.is_file()
    raw_bytes = setup_path.read_bytes()
    assert b"\r\n" not in raw_bytes

    text = raw_bytes.decode("utf-8")
    assert "set -euo pipefail" in text
    assert 'cd "${APP_DIR}"' in text
    assert "Asia/Jakarta" in text
    assert "/swapfile" in text
    assert "2G" in text
    assert "vm.swappiness" in text
    assert "python3-pip" in text
    assert "${PYTHON_BIN}-pip" not in text
    assert "systemctl daemon-reload" in text
    assert "hermes-idx-bot.service" in text
    assert "hermes-idx-backup.timer" in text


def test_systemd_units_and_timers_are_valid_lf_and_reference_existing_scripts() -> None:
    systemd_dir = Path("deploy/systemd")
    services = sorted(systemd_dir.glob("*.service"))
    timers = sorted(systemd_dir.glob("*.timer"))

    assert len(services) == 6
    assert len(timers) == 5

    service_names = {s.stem for s in services}
    for timer in timers:
        assert timer.stem in service_names
        raw_t = timer.read_bytes()
        assert b"\r\n" not in raw_t
        cfg_t = configparser.ConfigParser(strict=False)
        cfg_t.read_string(raw_t.decode("utf-8"))
        assert "Unit" in cfg_t
        assert "Timer" in cfg_t
        assert "Install" in cfg_t
        assert "OnCalendar" in cfg_t["Timer"]
        for line in raw_t.decode("utf-8").splitlines():
            if line.startswith("OnCalendar="):
                assert not (".." in line and "/" in line), f"Invalid OnCalendar: {line}"

    for svc in services:
        raw_s = svc.read_bytes()
        assert b"\r\n" not in raw_s
        cfg_s = configparser.ConfigParser(strict=False)
        cfg_s.read_string(raw_s.decode("utf-8"))
        assert "Unit" in cfg_s
        assert "Service" in cfg_s
        assert "MemoryMax" in cfg_s["Service"]
        exec_cmd = cfg_s["Service"]["ExecStart"]
        script_rel = exec_cmd.split()[-1]
        assert Path(script_rel).is_file(), f"Missing script referenced by {svc}: {script_rel}"


def test_healthcheck_reports_wal_integrity_and_budget_and_migration_doc_exists(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "hc.db"
    init_db(db_path)

    hc_mod = _load_healthcheck_module()
    report = hc_mod.run_healthcheck(
        db_path=db_path,
        root_dir=Path("."),
        max_rss_mb=512.0,
        env_values={"IDX_EDGE_API_KEY": "ok", "GEMINI_API_KEY": "ok"},
        require_env_keys=True,
    )
    assert report.ok is True
    assert report.rss_within_budget is True
    assert report.sqlite_journal_mode == "wal"
    assert report.sqlite_integrity_ok is True
    assert report.required_files_ok is True
    assert report.missing_env_keys == []

    # Missing env key fails strictly when require_env_keys=True
    fail_report = hc_mod.run_healthcheck(
        db_path=db_path,
        root_dir=Path("."),
        max_rss_mb=512.0,
        env_values={"IDX_EDGE_API_KEY": ""},
        require_env_keys=True,
    )
    assert fail_report.ok is False
    assert fail_report.missing_env_keys == ["IDX_EDGE_API_KEY"]

    mig_doc = Path("docs/VPS_MIGRATION.md")
    assert mig_doc.is_file()
    doc_text = mig_doc.read_text(encoding="utf-8")
    for token in ("Swap 2 GB", "systemd", "healthcheck.py", "Exit Gate"):
        assert token in doc_text
