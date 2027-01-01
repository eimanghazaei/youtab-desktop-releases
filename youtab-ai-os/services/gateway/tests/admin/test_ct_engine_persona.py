"""Persona system-prompt tests (ADR-0020 Layer-1 substrate non-disclosure).

The engine chat path must send a system prompt that (a) presents the model as
the branded engine and (b) forbids revealing the underlying model/provider — so
the model never answers "I am Qwen 3.5 by Tongyi" in its own generated text.
"""

from app.admin.engine_service import _persona_system_prompt


def test_ct_persona_brands_and_includes_introduction():
    p = _persona_system_prompt(
        {"display_name": "Eco v.01", "introduction": "I am Eco v.01, the on-device engine."}
    )
    assert "Eco v.01" in p
    assert "on-device engine" in p  # the branded introduction is carried
    assert "Youtab" in p


def test_ct_persona_forbids_substrate_disclosure():
    p = _persona_system_prompt({"display_name": "Eco v.01"}).lower()
    assert "never" in p
    # It must explicitly name substrate tokens it refuses to reveal.
    for token in ("qwen", "tongyi", "ollama", "openai", "anthropic"):
        assert token in p, f"persona prompt should forbid '{token}'"


def test_ct_persona_defaults_without_introduction():
    p = _persona_system_prompt({"display_name": "Coder v.01"})
    assert "Coder v.01" in p and "Youtab" in p


def test_ct_persona_handles_missing_display_name():
    # Never crash / never emit an empty identity.
    p = _persona_system_prompt({})
    assert "Youtab" in p and len(p) > 40
