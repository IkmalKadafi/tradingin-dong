from pathlib import Path


def test_core_rules_and_playbook_exist_with_required_anchors() -> None:
    core_rules = Path("CORE_RULES.md")
    playbook = Path("STRATEGY_PLAYBOOK.md")

    assert core_rules.is_file()
    assert playbook.is_file()

    core_text = core_rules.read_text(encoding="utf-8")
    for token in ("IMMUTABLE", "25 Zap", "600 Zap", "<untrusted_text>", "read-only"):
        assert token in core_text

    playbook_text = playbook.read_text(encoding="utf-8")
    for token in ("playbook_version_id: v1.0.0", "BULLISH", "SIDEWAYS", "BEARISH"):
        assert token in playbook_text


def test_hermes_repo_local_skill_frontmatter_and_commands() -> None:
    skill_path = Path(".hermes/skills/hermes-idx-ops/SKILL.md")
    assert skill_path.is_file()

    content = skill_path.read_text(encoding="utf-8")
    assert content.startswith("---\n")
    assert "name: hermes-idx-ops" in content
    assert "description:" in content
    assert "scripts/run_heartbeat.py" in content
    assert "scripts/audit_apis.py" in content


def test_agents_md_and_setup_doc_exist() -> None:
    agents_md = Path("AGENTS.md")
    setup_doc = Path("docs/HERMES_SETUP.md")

    assert agents_md.is_file()
    assert setup_doc.is_file()

    agents_text = agents_md.read_text(encoding="utf-8")
    assert "CORE_RULES.md" in agents_text
    assert "STRATEGY_PLAYBOOK.md" in agents_text

    setup_text = setup_doc.read_text(encoding="utf-8")
    assert "hermes skills trust" in setup_text
    assert "08.20" in setup_text or "20 8 * * 1-5" in setup_text
