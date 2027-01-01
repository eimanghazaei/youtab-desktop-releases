"""Contract tests — Simorgh is the Brain, bound to no engine or tier."""

from app.core.brain_identity import BRAIN_NAME, brain_identity, thinking_label


def test_ct_brain_name_is_simorgh():
    assert BRAIN_NAME == "Simorgh"


def test_ct_thinking_label_uses_brain_name():
    assert "Simorgh" in thinking_label()


def test_ct_identity_bound_to_no_engine_or_tier():
    ident = brain_identity()
    assert ident["brain_name"] == "Simorgh"
    assert ident["bound_to_engine"] is None
    assert ident["bound_to_tier"] is None


def test_ct_thinking_label_carries_no_tier_name():
    label = thinking_label()
    for tier in ("Fast v.01", "Eco v.01", "Coder v.01", "youtab-reasoning"):
        assert tier not in label
