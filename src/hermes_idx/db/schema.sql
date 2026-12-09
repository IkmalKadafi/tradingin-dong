-- Hermes-IDX SQLite Schema (WAL Mode + FTS5)

CREATE TABLE IF NOT EXISTS signals_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    scan_phase TEXT NOT NULL,
    signal_date TEXT NOT NULL,
    playbook_version_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    regime_ihsg TEXT NOT NULL,
    ihsg_sentiment_score REAL,
    equity_score REAL,
    quant_score REAL,
    macro_bias TEXT,
    soft_risk_veto TEXT,
    ml_win_prob REAL,
    entry_price REAL NOT NULL,
    tp1 REAL NOT NULL,
    sl REAL NOT NULL,
    virtual_lots INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'OPEN',
    triple_barrier_label TEXT,
    net_pnl_pct REAL,
    feature_snapshot_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_signals_ledger_ticker_date
    ON signals_ledger (ticker, signal_date);
CREATE INDEX IF NOT EXISTS idx_signals_ledger_status
    ON signals_ledger (status);

CREATE TABLE IF NOT EXISTS real_executions_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    signal_id INTEGER REFERENCES signals_ledger(id),
    ticker TEXT NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('BUY', 'SELL')),
    fill_price REAL NOT NULL,
    lots INTEGER NOT NULL CHECK (lots > 0),
    broker_fee_pct REAL NOT NULL DEFAULT 0.0,
    slippage_vs_plan_pct REAL,
    executed_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_real_executions_ticker_time
    ON real_executions_log (ticker, executed_at);

CREATE TABLE IF NOT EXISTS shadow_veto_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    scan_date TEXT NOT NULL,
    veto_layer TEXT NOT NULL CHECK (veto_layer IN ('HARD_PY', 'SOFT_LLM')),
    veto_reason TEXT NOT NULL,
    price_at_veto REAL NOT NULL,
    virtual_tp REAL,
    virtual_sl REAL,
    triple_barrier_label TEXT,
    feature_snapshot_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_shadow_veto_ticker_date
    ON shadow_veto_log (ticker, scan_date);

CREATE TABLE IF NOT EXISTS zap_usage_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    called_at TEXT NOT NULL,
    source_group TEXT NOT NULL CHECK (source_group IN ('IDX', 'PLUANG', 'STOCKBIT')),
    endpoint TEXT NOT NULL,
    zap_cost INTEGER NOT NULL DEFAULT 0,
    cache_hit INTEGER NOT NULL DEFAULT 0 CHECK (cache_hit IN (0, 1)),
    http_status INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_zap_usage_called_at
    ON zap_usage_log (called_at);
CREATE INDEX IF NOT EXISTS idx_zap_usage_group_called_at
    ON zap_usage_log (source_group, called_at);

CREATE TABLE IF NOT EXISTS training_dataset (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    signal_id INTEGER REFERENCES signals_ledger(id),
    playbook_version_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    input_json TEXT NOT NULL,
    llm_output_json TEXT NOT NULL,
    actual_outcome TEXT,
    human_correction TEXT,
    is_curated_for_ft INTEGER NOT NULL DEFAULT 0 CHECK (is_curated_for_ft IN (0, 1)),
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_training_dataset_curated_created
    ON training_dataset (is_curated_for_ft, created_at);

CREATE VIRTUAL TABLE IF NOT EXISTS episodic_memory USING fts5(
    id UNINDEXED,
    ticker,
    sector,
    regime_ihsg,
    pattern_tags,
    post_mortem_summary,
    outcome_label
);

CREATE TABLE IF NOT EXISTS data_cache (
    cache_key TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_data_cache_expires_at
    ON data_cache (expires_at);

CREATE TABLE IF NOT EXISTS blogger_trust (
    source_name TEXT PRIMARY KEY,
    horizon_type TEXT NOT NULL CHECK (horizon_type IN ('SWING_TECH', 'FUNDAMENTAL_VALUE')),
    total_mentions INTEGER NOT NULL DEFAULT 0,
    win_count INTEGER NOT NULL DEFAULT 0,
    loss_count INTEGER NOT NULL DEFAULT 0,
    trust_weight REAL NOT NULL DEFAULT 1.0
);

CREATE TABLE IF NOT EXISTS signal_cooldown (
    ticker TEXT PRIMARY KEY,
    last_alert_ts TEXT NOT NULL,
    last_signal_type TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS playbook_versions (
    version_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    backtest_delta_json TEXT,
    diff_summary TEXT NOT NULL,
    approved_by_user INTEGER NOT NULL DEFAULT 0 CHECK (approved_by_user IN (0, 1)),
    file_snapshot TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS system_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
