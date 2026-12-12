"""Layer 1 Continuous Learning modules (Dynamic Few-Shot RAG & Playbook Versioning)."""

from hermes_idx.learning.episodic_rag import (
    EpisodicCase,
    build_fts5_or_query,
    build_post_mortem_summary,
    format_few_shot_rag_block,
    record_trade_post_mortem,
    record_trade_post_mortem_on_conn,
    retrieve_similar_episodes,
)
from hermes_idx.learning.playbook_manager import (
    ACTIVE_PLAYBOOK_VERSION_KEY,
    DEFAULT_PLAYBOOK_PATH,
    PlaybookVersionRecord,
    approve_playbook_version,
    compute_unified_diff,
    ensure_baseline_version,
    extract_playbook_version,
    list_playbook_versions,
    propose_playbook_revision,
    rollback_playbook_version,
)

__all__ = [
    "ACTIVE_PLAYBOOK_VERSION_KEY",
    "DEFAULT_PLAYBOOK_PATH",
    "EpisodicCase",
    "PlaybookVersionRecord",
    "approve_playbook_version",
    "build_fts5_or_query",
    "build_post_mortem_summary",
    "compute_unified_diff",
    "ensure_baseline_version",
    "extract_playbook_version",
    "format_few_shot_rag_block",
    "list_playbook_versions",
    "propose_playbook_revision",
    "record_trade_post_mortem",
    "record_trade_post_mortem_on_conn",
    "retrieve_similar_episodes",
    "rollback_playbook_version",
]
