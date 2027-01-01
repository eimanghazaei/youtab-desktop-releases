"""Claim sharing integrates the single ADR-0060 federation authority (§5.10).

These prove the claims side of federation without a second authority and without
touching any federation file: a claim is exposed only as a governed payload
provider, the actual authorization is delegated to ``KnowledgeFederation.share``,
and private/ineligible claims are fail-closed refused before any effect.
"""

from __future__ import annotations

import asyncio
import json
import uuid

import pytest

from app.memory_claims.enums import AssertionState, JobState
from app.memory_claims.federation import (
    ClaimKnowledgeItemSource,
    ClaimShareRefusedError,
    claim_share_eligibility,
    refuse_auto_promotion,
    share_claim,
)
from app.memory_claims.models import MemoryClaimAssertion, MemoryClaimExtractionJob
from app.memory_claims.scope import ClaimScope

_SCOPE = ClaimScope(tenant_id="t1", user_id="u1")


def _seed(session, *, state=AssertionState.ACTIVE.value, trust="user_declared", closed=False):
    jid, aid = uuid.uuid4().hex, uuid.uuid4().hex
    session.add(
        MemoryClaimExtractionJob(
            job_id=jid,
            tenant_id="t1",
            user_id="u1",
            memory_domain="simorgh",
            source_memory_id="m1",
            source_kind="episodic",
            source_generation=1,
            source_content_hash="h",
            purpose="p",
            eligibility_policy_generation=1,
            schema_generation=1,
            idempotency_key=uuid.uuid4().hex,
            state=JobState.COMPLETED.value,
        )
    )
    session.flush()
    from datetime import datetime, timezone

    session.add(
        MemoryClaimAssertion(
            assertion_id=aid,
            tenant_id="t1",
            user_id="u1",
            memory_domain="simorgh",
            job_id=jid,
            source_memory_id="m1",
            source_generation=1,
            source_content_hash="h",
            fingerprint=uuid.uuid4().hex[:16],
            slot_fingerprint="slot1",
            subject="user",
            predicate="uses",
            object_type="entity",
            object_value="Slack",
            polarity="positive",
            qualifiers={},
            trust_source=trust,
            effective_state=state,
            system_valid_to=datetime.now(timezone.utc) if closed else None,
        )
    )
    session.commit()
    return aid


# -- eligibility (pure) ---------------------------------------------------------


def test_active_user_claim_is_eligible():
    e = claim_share_eligibility(
        effective_state="active", system_valid_to=None, trust_source="user_declared"
    )
    assert e.shareable


@pytest.mark.parametrize(
    "state,valid_to,trust,reason_prefix",
    [
        ("erased", None, "user_declared", "not_active"),
        ("superseded", None, "user_declared", "not_active"),
        ("retracted", None, "user_declared", "not_active"),
        ("active", object(), "user_declared", "not_current_version"),
        ("active", None, "ai_generated", "ai_generated_never_shared"),
    ],
)
def test_ineligible_claims_are_refused(state, valid_to, trust, reason_prefix):
    e = claim_share_eligibility(effective_state=state, system_valid_to=valid_to, trust_source=trust)
    assert not e.shareable
    assert e.reason.startswith(reason_prefix)


# -- payload provider (fail-closed) --------------------------------------------


def test_active_claim_payload_preserves_provenance(claims_session):
    aid = _seed(claims_session)
    src = ClaimKnowledgeItemSource(claims_session)
    payload = src.get_content("kd_source", aid)
    assert payload is not None
    data = json.loads(payload)
    assert data["claim_id"] == aid
    assert data["provenance"]["source_memory_id"] == "m1"
    assert data["provenance"]["trust_source"] == "user_declared"


def test_erased_claim_is_never_offered(claims_session):
    aid = _seed(claims_session, state=AssertionState.ERASED.value)
    assert ClaimKnowledgeItemSource(claims_session).get_content("kd", aid) is None


def test_superseded_claim_is_never_offered(claims_session):
    aid = _seed(claims_session, state=AssertionState.SUPERSEDED.value)
    assert ClaimKnowledgeItemSource(claims_session).get_content("kd", aid) is None


def test_ai_generated_claim_is_never_offered(claims_session):
    aid = _seed(claims_session, trust="ai_generated")
    assert ClaimKnowledgeItemSource(claims_session).get_content("kd", aid) is None


def test_closed_version_is_never_offered(claims_session):
    aid = _seed(claims_session, closed=True)
    assert ClaimKnowledgeItemSource(claims_session).get_content("kd", aid) is None


# -- no auto-promotion ----------------------------------------------------------


def test_auto_promotion_to_global_is_refused():
    with pytest.raises(ClaimShareRefusedError, match="auto_promotion_refused"):
        refuse_auto_promotion(target_owner_type="global", explicit_purpose=None)


def test_global_share_allowed_with_explicit_purpose():
    refuse_auto_promotion(target_owner_type="global", explicit_purpose="owner_approved_org_share")


def test_non_global_share_needs_no_purpose():
    refuse_auto_promotion(target_owner_type="agent", explicit_purpose=None)


# -- delegation to the single authority -----------------------------------------


class _FakeOwnerType:
    def __init__(self, value):
        self.value = value


class _FakeScope:
    def __init__(self, owner_type):
        self.owner_type = _FakeOwnerType(owner_type)


class _FakeDomain:
    def __init__(self, owner_type="agent"):
        self.scope = _FakeScope(owner_type)


class _FakeFederation:
    """Stands in for KnowledgeFederation — the single authority. Records the call."""

    def __init__(self):
        self.calls = []

    async def share(self, *, actor, source, target, source_id, lineage=()):
        self.calls.append(source_id)
        return "APPLIED"


def test_share_claim_delegates_to_the_single_authority(claims_session):
    aid = _seed(claims_session)
    fed = _FakeFederation()
    outcome = asyncio.run(
        share_claim(
            fed,
            session=claims_session,
            scope=_SCOPE,
            assertion_id=aid,
            actor=object(),
            source_domain=_FakeDomain(),
            target_domain=_FakeDomain("agent"),
        )
    )
    assert outcome == "APPLIED"
    assert fed.calls == [aid]  # the single authority performed the share


def test_share_claim_refuses_ineligible_before_calling_authority(claims_session):
    aid = _seed(claims_session, state=AssertionState.ERASED.value)
    fed = _FakeFederation()
    with pytest.raises(ClaimShareRefusedError, match="claim_not_shareable"):
        asyncio.run(
            share_claim(
                fed,
                session=claims_session,
                scope=_SCOPE,
                assertion_id=aid,
                actor=object(),
                source_domain=_FakeDomain(),
                target_domain=_FakeDomain("agent"),
            )
        )
    assert fed.calls == []  # never reached the authority — fail-closed


def test_share_claim_refuses_auto_promotion_before_calling_authority(claims_session):
    aid = _seed(claims_session)
    fed = _FakeFederation()
    with pytest.raises(ClaimShareRefusedError, match="auto_promotion_refused"):
        asyncio.run(
            share_claim(
                fed,
                session=claims_session,
                scope=_SCOPE,
                assertion_id=aid,
                actor=object(),
                source_domain=_FakeDomain(),
                target_domain=_FakeDomain("global"),
            )
        )
    assert fed.calls == []
