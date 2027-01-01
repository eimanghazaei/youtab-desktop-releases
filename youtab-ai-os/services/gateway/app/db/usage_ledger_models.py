"""Governed usage: immutable evidence, mutable coordination, versioned pricing.

Three tables, and the split between the first two is the load-bearing decision.

``usage_ledger_events`` is INSERT-only. It is the answer to "what happened, under
which entitlement, at which prices, and who authorised it" — a question that
must stay answerable after the entitlement and the prices have both been
superseded. Nothing updates a row here; a correction is a new ADJUSTED event
carrying a signed delta, so the correction and the thing it corrected are both
readable afterwards.

``usage_reservations`` is mutable coordination state: the current state of an
in-flight request, the row that gets locked, the row a state machine advances.
It holds no history. Every transition on it also appends a ledger event, and a
reconciliation test asserts the two agree — so the mutable row is a projection
that can be rebuilt, never a second version of the truth.

Merging them would force a choice between the two: a single table either gets
UPDATEd (destroying append-only evidence) or grows a row per transition and
then cannot be locked as one thing.

``pricing_policy_versions`` mirrors ``package_entitlement_versions`` exactly,
including the partial unique index, because it has the same lifecycle for the
same reason: settlement must be explainable by the rates in force when the work
was reserved, so published versions are immutable and exactly one is effective.

Every timestamp is ``DateTime(timezone=True)``. A naive column compared against
an aware ``now()`` either raises or silently compares wrong, and every limit in
this subsystem is timestamp arithmetic. A test asserts this across both the ORM
and the migration.
"""

from app.db.database import Base
from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)


class PricingPolicyVersion(Base):
    """One immutable published set of rates. Internal surface — never public."""

    __tablename__ = "pricing_policy_versions"

    id = Column(String(64), primary_key=True)

    #: Human-stable identifier, e.g. "youtab-pricing-2026-08-02.v1". This is
    #: what a reservation stores and what settlement resolves by.
    policy_version = Column(String(64), nullable=False, index=True)
    product_id = Column(String(64), nullable=False, index=True)

    effective_from = Column(DateTime(timezone=True), nullable=False)
    effective_until = Column(DateTime(timezone=True), nullable=True)
    status = Column(String(16), nullable=False, server_default="enabled")

    config = Column(JSON, nullable=False)
    config_digest = Column(String(64), nullable=False)
    provenance_ref = Column(String(255), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        UniqueConstraint("product_id", "policy_version", name="uq_pricing_policy_version"),
        # FK target for the ledger's composite reference. Without it,
        # (id, policy_version) is not addressable as a pair.
        UniqueConstraint("id", "policy_version", name="uq_pricing_policy_id_version"),
        CheckConstraint("status IN ('enabled', 'retired')", name="ck_pricing_policy_status"),
        # Exactly one effective policy per product, as a database fact. The
        # resolver ALSO fails closed on a duplicate, because this index is one
        # control on one engine and a resolver that took .first() would price
        # an account by whichever row the planner happened to return.
        Index(
            "uq_pricing_policy_single_active",
            "product_id",
            unique=True,
            sqlite_where=text("effective_until IS NULL AND status = 'enabled'"),
            postgresql_where=text("effective_until IS NULL AND status = 'enabled'"),
        ),
    )


class UsageCreditFunding(Base):
    """Immutable funding receipt; only a trusted posting path may create one."""

    __tablename__ = "usage_credit_funding"

    id = Column(String(64), primary_key=True)
    billing_account_id = Column(String(64), nullable=False)
    product_id = Column(String(64), nullable=False)
    currency = Column(String(3), nullable=False)
    units_per_major = Column(BigInteger, nullable=False)
    amount_units = Column(BigInteger, nullable=False)
    source_kind = Column(String(24), nullable=False)
    source_ref = Column(String(128), nullable=False, unique=True)
    authorized_by = Column(String(64), nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        CheckConstraint("units_per_major > 0 AND amount_units > 0", name="ck_usage_credit_positive"),
        CheckConstraint(
            "source_kind IN ('owner_grant','verified_payment')",
            name="ck_usage_credit_source_kind",
        ),
        Index("ix_usage_credit_account", "billing_account_id", "product_id", "currency"),
    )


class SimorghApiPurchase(Base):
    """Frozen customer purchase intent; only verified PSP state may fund credit."""

    __tablename__ = "simorgh_api_purchases"

    id = Column(String(64), primary_key=True)
    billing_account_id = Column(String(64), nullable=False, index=True)
    payer_user_id = Column(String(64), nullable=False)
    idempotency_key = Column(String(128), nullable=False)
    request_fingerprint = Column(String(64), nullable=False)
    commercial_version_id = Column(String(64), nullable=False)
    commercial_digest = Column(String(64), nullable=False)
    tax_policy_version_id = Column(
        String(64), ForeignKey("commerce_tax_policy_versions.id"), nullable=False,
    )
    vat_basis_points = Column(Integer, nullable=False)
    currency = Column(String(3), nullable=False)
    minor_units_per_major = Column(Integer, nullable=False)
    credit_units_per_major = Column(BigInteger, nullable=False)
    net_minor = Column(BigInteger, nullable=False)
    vat_minor = Column(BigInteger, nullable=False)
    gross_minor = Column(BigInteger, nullable=False)
    credit_units = Column(BigInteger, nullable=False)
    buyer_billing_identity = Column(JSON, nullable=False)
    seller_billing_identity = Column(JSON, nullable=False)
    state = Column(String(16), nullable=False, server_default="pending")
    provider_payment_id = Column(String(128), nullable=True)
    refunded_minor = Column(BigInteger, nullable=False, server_default="0")
    charged_back_minor = Column(BigInteger, nullable=False, server_default="0")
    reversal_observed_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False)
    paid_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        ForeignKeyConstraint(
            ["commercial_version_id", "commercial_digest"],
            ["commercial_package_versions.id", "commercial_package_versions.config_digest"],
            name="fk_simorgh_purchase_commercial_version",
        ),
        UniqueConstraint(
            "billing_account_id", "idempotency_key", name="uq_simorgh_purchase_account_retry",
        ),
        UniqueConstraint("provider_payment_id", name="uq_simorgh_purchase_provider_payment"),
        CheckConstraint("state IN ('pending','paid','failed','refunded')", name="ck_simorgh_purchase_state"),
        CheckConstraint("vat_basis_points BETWEEN 0 AND 10000", name="ck_simorgh_purchase_vat"),
        CheckConstraint(
            "refunded_minor >= 0 AND charged_back_minor >= 0 "
            "AND refunded_minor + charged_back_minor <= gross_minor",
            name="ck_simorgh_purchase_reversal_bounds",
        ),
        CheckConstraint(
            "minor_units_per_major > 0 AND credit_units_per_major > 0 AND net_minor > 0 "
            "AND vat_minor >= 0 AND gross_minor = net_minor + vat_minor AND credit_units > 0",
            name="ck_simorgh_purchase_amounts",
        ),
        Index("ix_simorgh_purchase_account_created", "billing_account_id", "created_at"),
    )


class SimorghApiInvoice(Base):
    """Insert-only invoice snapshot, numbered only with verified funding."""

    __tablename__ = "simorgh_api_invoices"

    id = Column(String(64), primary_key=True)
    purchase_id = Column(String(64), ForeignKey("simorgh_api_purchases.id"), nullable=False, unique=True)
    billing_account_id = Column(String(64), nullable=False, index=True)
    number = Column(Integer, nullable=False, unique=True)
    snapshot = Column(JSON, nullable=False)
    issued_at = Column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        CheckConstraint("number > 0", name="ck_simorgh_invoice_number_positive"),
    )


class UsageReservation(Base):
    """Mutable coordination state for one governed operation.

    The only row a lock is ever taken on, and the only place a state lives.
    Amounts here are a projection of the ledger, kept alongside the state so a
    rolling-window query is one indexed scan rather than a fold over every
    event ever written.
    """

    __tablename__ = "usage_reservations"

    id = Column(String(64), primary_key=True)

    # ---- authority, all server-derived; never from a request payload -------
    billing_account_id = Column(String(64), nullable=False, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    #: The authenticated principal, where one exists. A system-initiated
    #: operation legitimately has none, so this is nullable — but the billing
    #: account never is.
    principal_user_id = Column(String(64), nullable=True)
    product_id = Column(String(64), nullable=False, index=True)

    # ---- the exact versions this reservation is bound to -------------------
    # Captured at reserve time and never re-resolved. Publishing a new
    # entitlement or price mid-request cannot retroactively change what this
    # operation was permitted to do or what it costs.
    package_key = Column(String(32), nullable=False)
    entitlement_version_id = Column(
        String(64),
        ForeignKey("package_entitlement_versions.id", name="fk_usage_reservation_entitlement"),
        nullable=False,
    )
    #: COMPOSITE foreign key with ``pricing_policy_version`` (see
    #: __table_args__), identical to the ledger's. Two guarantees in one: the
    #: referenced row provably still exists when settlement resolves rates
    #: months later, and the denormalised version string cannot name a
    #: different row than the id does. A version string alone would be a
    #: promise; this is enforcement.
    pricing_policy_id = Column(String(64), nullable=False)
    pricing_policy_version = Column(String(64), nullable=False)
    retail_commercial_version_id = Column(String(64), nullable=True)
    retail_commercial_digest = Column(String(64), nullable=True)
    retail_currency = Column(String(3), nullable=True)
    retail_units_per_major = Column(BigInteger, nullable=True)
    retail_reserved_units = Column(BigInteger, nullable=False, server_default="0")

    #: PUBLIC logical profile identity. Never an engine, provider or model id.
    profile_id = Column(String(64), nullable=False, index=True)

    #: The engine One Brain selected at reserve time. INTERNAL: never returned
    #: on a public surface. Recorded so settlement can tell "the engine that
    #: was chosen" from "an engine somebody supplied", and so an authorized
    #: failover is visible as a failover rather than as the original plan.
    engine_id = Column(String(64), nullable=False)

    #: The catalogue binding version in force when this was reserved. Provenance
    #: for the snapshot below, and what lets an auditor say which binding
    #: governed this request.
    binding_version = Column(Integer, nullable=False)

    #: IMMUTABLE snapshot of the engines the catalogue authorised for this
    #: profile AT RESERVE TIME. Settlement authorises against this, never
    #: against the catalogue's current binding.
    #:
    #: The catalogue is versioned and mutable: a rebind between reserve and
    #: settle would otherwise either refuse work that was legitimately executed
    #: under the old binding, or retroactively authorise an engine that was not
    #: permitted when the request ran. Both are time-of-check/time-of-use bugs,
    #: and the second is a hole. Snapshotting removes the window entirely.
    authorized_engine_ids = Column(JSON, nullable=False)
    #: Which governed capability this was — chat, agent, file, voice. Present
    #: from the start so the second capability is governed through this table
    #: rather than beside it.
    operation = Column(String(32), nullable=False, server_default="chat")

    # ---- lifecycle ---------------------------------------------------------
    state = Column(String(24), nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), nullable=False, index=True)
    #: When the concurrency slot is reclaimed if no outcome arrives. A crashed
    #: worker cannot hold capacity forever.
    lease_expires_at = Column(DateTime(timezone=True), nullable=False, index=True)
    resolved_at = Column(DateTime(timezone=True), nullable=True)

    # ---- amounts, integers only -------------------------------------------
    reserved_compute_units = Column(BigInteger, nullable=False, server_default="0")
    reserved_micro_usd = Column(BigInteger, nullable=False, server_default="0")
    settled_compute_units = Column(BigInteger, nullable=True)
    settled_micro_usd = Column(BigInteger, nullable=True)
    #: Recorded when a settlement pushes a window past its limit — which late
    #: settlement can legitimately do, because the usage already happened.
    #: Surfaced for reconciliation rather than silently absorbed.
    overage_compute_units = Column(BigInteger, nullable=False, server_default="0")
    overage_micro_usd = Column(BigInteger, nullable=False, server_default="0")

    #: Whether this profile draws down the commercial budgets under the bound
    #: entitlement version. Copied at reserve time so a window query does not
    #: have to re-open the entitlement document per row.
    metering = Column(String(16), nullable=False, server_default="metered")

    # ---- idempotency -------------------------------------------------------
    idempotency_key = Column(String(128), nullable=False)
    #: Digest of the canonical reserve request. The same key with different
    #: parameters is a conflict, not a replay — returning the first result
    #: would silently serve an answer to a question nobody asked.
    request_fingerprint = Column(String(64), nullable=False)
    correlation_id = Column(String(64), nullable=True, index=True)

    __table_args__ = (
        # One reservation per key, per account, per product. THE idempotency
        # control: a concurrent duplicate loses the insert race and is read
        # back rather than double-reserving.
        ForeignKeyConstraint(
            ["pricing_policy_id", "pricing_policy_version"],
            ["pricing_policy_versions.id", "pricing_policy_versions.policy_version"],
            name="fk_usage_reservation_pricing",
        ),
        ForeignKeyConstraint(
            ["retail_commercial_version_id", "retail_commercial_digest"],
            ["commercial_package_versions.id", "commercial_package_versions.config_digest"],
            name="fk_usage_reservation_retail_version",
        ),
        CheckConstraint(
            "(retail_commercial_version_id IS NULL) = (retail_commercial_digest IS NULL)",
            name="ck_usage_reservation_retail_pair",
        ),
        CheckConstraint(
            "(retail_commercial_version_id IS NULL AND retail_currency IS NULL "
            "AND retail_units_per_major IS NULL AND retail_reserved_units = 0) OR "
            "(retail_commercial_version_id IS NOT NULL AND retail_currency IS NOT NULL "
            "AND retail_units_per_major > 0 AND retail_reserved_units > 0)",
            name="ck_usage_reservation_retail_hold",
        ),
        CheckConstraint(
            "retail_commercial_version_id IS NULL OR "
            "(correlation_id IS NOT NULL AND principal_user_id IS NOT NULL)",
            name="ck_usage_reservation_retail_run_required",
        ),
        Index(
            "uq_usage_reservation_retail_run", "correlation_id", unique=True,
            postgresql_where=text("retail_commercial_version_id IS NOT NULL"),
            sqlite_where=text("retail_commercial_version_id IS NOT NULL"),
        ),
        UniqueConstraint(
            "id", "retail_commercial_version_id", "retail_commercial_digest",
            name="uq_usage_reservation_retail_binding",
        ),
        UniqueConstraint(
            "billing_account_id",
            "product_id",
            "idempotency_key",
            name="uq_usage_reservation_idempotency",
        ),
        CheckConstraint(
            "state IN ('reserved','settled','released','expired','expired_settled','failed')",
            name="ck_usage_reservation_state",
        ),
        # No negative amount can be stored, whatever the caller computed.
        CheckConstraint(
            "reserved_compute_units >= 0 AND reserved_micro_usd >= 0 "
            "AND overage_compute_units >= 0 AND overage_micro_usd >= 0 "
            "AND (settled_compute_units IS NULL OR settled_compute_units >= 0) "
            "AND (settled_micro_usd IS NULL OR settled_micro_usd >= 0)",
            name="ck_usage_reservation_non_negative",
        ),
        # A settled state must carry settled amounts, and an unsettled state
        # must not — the impossible combinations are refused by the database,
        # not merely avoided by the code that writes them.
        CheckConstraint(
            "(state IN ('settled','expired_settled')) = "
            "(settled_compute_units IS NOT NULL AND settled_micro_usd IS NOT NULL)",
            name="ck_usage_reservation_settled_amounts",
        ),
        CheckConstraint("metering IN ('metered','exempt')", name="ck_usage_reservation_metering"),
        # The rolling-window query: one account, one product, recent rows.
        Index(
            "ix_usage_reservation_window",
            "billing_account_id",
            "product_id",
            "created_at",
        ),
        # The concurrency query: in-flight rows for one account.
        Index(
            "ix_usage_reservation_active",
            "billing_account_id",
            "product_id",
            "state",
        ),
        # The expiry sweep.
        Index("ix_usage_reservation_lease", "state", "lease_expires_at"),
    )


class UsageLedgerEvent(Base):
    """One immutable record of one transition. INSERT-only, forever.

    There is deliberately no updated_at and no mutable column: the absence of
    an UPDATE path is what makes "append-only" a property of the schema rather
    than a habit of the code.
    """

    __tablename__ = "usage_ledger_events"

    id = Column(String(64), primary_key=True)

    #: Monotonic per reservation, starting at 1. Makes ordering total and
    #: independent of clock resolution, and makes a missing event detectable.
    sequence = Column(Integer, nullable=False)

    reservation_id = Column(
        String(64),
        ForeignKey("usage_reservations.id", name="fk_usage_ledger_reservation"),
        nullable=False,
        index=True,
    )
    event_type = Column(String(24), nullable=False, index=True)
    #: The state the reservation was in before this event, and after it. Stored
    #: rather than inferred so the machine's history is auditable even if the
    #: transition table later changes.
    state_before = Column(String(24), nullable=True)
    state_after = Column(String(24), nullable=False)

    occurred_at = Column(DateTime(timezone=True), nullable=False, index=True)

    # ---- attribution, duplicated deliberately -----------------------------
    # A ledger row is evidence and must stay readable on its own. Joining to
    # the reservation to find out whose usage this was would make the evidence
    # depend on a mutable row.
    billing_account_id = Column(String(64), nullable=False, index=True)
    tenant_id = Column(String(64), nullable=False, index=True)
    principal_user_id = Column(String(64), nullable=True)
    product_id = Column(String(64), nullable=False, index=True)
    package_key = Column(String(32), nullable=False)
    entitlement_version_id = Column(String(64), nullable=False)
    #: Together these form a COMPOSITE foreign key (see __table_args__), so the
    #: denormalised version string can never name a different row than the id
    #: does. Evidence stays readable without a join AND cannot lie about which
    #: rates it was priced under.
    pricing_policy_id = Column(String(64), nullable=False)
    pricing_policy_version = Column(String(64), nullable=False)
    retail_commercial_version_id = Column(String(64), nullable=True)
    retail_commercial_digest = Column(String(64), nullable=True)
    retail_delta_units = Column(BigInteger, nullable=False, server_default="0")
    profile_id = Column(String(64), nullable=False, index=True)
    operation = Column(String(32), nullable=False)

    #: Internal execution evidence. Nullable because it is not known at reserve
    #: time and is meaningless for an operation with no engine behind it. Kept
    #: OUT of every public contract — this column exists so cost can be
    #: attributed to a supplier, not so a user can learn what served them.
    engine_id = Column(String(64), nullable=True)

    # ---- amounts for THIS event, signed ------------------------------------
    # Signed so an ADJUSTED event carries a delta and the running total is a
    # sum rather than a reinterpretation of earlier rows.
    delta_compute_units = Column(BigInteger, nullable=False, server_default="0")
    delta_micro_usd = Column(BigInteger, nullable=False, server_default="0")

    # ---- cache accounting, separated at the source -------------------------
    # Cached and uncached input are distinct columns because they are priced
    # differently. A single input_tokens total cannot be split apart afterwards
    # without inventing the split, and inventing it is how a hit gets billed as
    # a miss.
    cached_input_tokens = Column(BigInteger, nullable=False, server_default="0")
    uncached_input_tokens = Column(BigInteger, nullable=False, server_default="0")
    output_tokens = Column(BigInteger, nullable=False, server_default="0")
    reasoning_tokens = Column(BigInteger, nullable=False, server_default="0")
    image_units = Column(BigInteger, nullable=False, server_default="0")
    audio_units = Column(BigInteger, nullable=False, server_default="0")
    file_processing_units = Column(BigInteger, nullable=False, server_default="0")
    tool_calls = Column(BigInteger, nullable=False, server_default="0")
    agent_steps = Column(BigInteger, nullable=False, server_default="0")

    #: Where the numbers came from: provider_reported or estimated. Travels
    #: with them for life — an estimate may be revised, external evidence may
    #: not be quietly replaced by a nicer number.
    usage_source = Column(String(24), nullable=False, server_default="estimated")

    #: Why, in typed terms. A refusal code or a release reason, never prose
    #: containing an amount, a provider or a credential.
    reason_code = Column(String(48), nullable=True)
    #: Free-text provenance for an Owner-authorised adjustment. Screened for
    #: credential shapes before it is written.
    provenance_ref = Column(Text, nullable=True)

    correlation_id = Column(String(64), nullable=True, index=True)
    #: Set when this event took a window past its limit. The reconciliation
    #: queue is "every event where this is true".
    requires_reconciliation = Column(Boolean, nullable=False, server_default="false", default=False)

    __table_args__ = (
        # Append-only in the strongest form available: the same transition
        # cannot be recorded twice for one reservation.
        ForeignKeyConstraint(
            ["pricing_policy_id", "pricing_policy_version"],
            ["pricing_policy_versions.id", "pricing_policy_versions.policy_version"],
            name="fk_usage_ledger_pricing",
        ),
        ForeignKeyConstraint(
            ["retail_commercial_version_id", "retail_commercial_digest"],
            ["commercial_package_versions.id", "commercial_package_versions.config_digest"],
            name="fk_usage_ledger_retail_version",
        ),
        ForeignKeyConstraint(
            ["reservation_id", "retail_commercial_version_id", "retail_commercial_digest"],
            [
                "usage_reservations.id",
                "usage_reservations.retail_commercial_version_id",
                "usage_reservations.retail_commercial_digest",
            ],
            name="fk_usage_ledger_retail_reservation",
        ),
        CheckConstraint(
            "(retail_commercial_version_id IS NULL) = (retail_commercial_digest IS NULL)",
            name="ck_usage_ledger_retail_pair",
        ),
        CheckConstraint(
            "(retail_commercial_version_id IS NOT NULL OR retail_delta_units = 0) AND "
            "((event_type = 'reserved' AND retail_delta_units >= 0) OR "
            "(event_type IN ('released','expired','failed') AND retail_delta_units <= 0) "
            "OR event_type IN ('settled','settled_late','adjusted'))",
            name="ck_usage_ledger_retail_delta",
        ),
        UniqueConstraint("reservation_id", "sequence", name="uq_usage_ledger_sequence"),
        Index(
            "uq_usage_ledger_retail_earned_once", "reservation_id", unique=True,
            postgresql_where=text(
                "retail_commercial_version_id IS NOT NULL "
                "AND event_type IN ('settled','settled_late')"
            ),
            sqlite_where=text(
                "retail_commercial_version_id IS NOT NULL "
                "AND event_type IN ('settled','settled_late')"
            ),
        ),
        CheckConstraint("sequence > 0", name="ck_usage_ledger_sequence_positive"),
        CheckConstraint(
            "event_type IN ('reserved','settled','settled_late','released',"
            "'expired','failed','adjusted')",
            name="ck_usage_ledger_event_type",
        ),
        # Token counts are physical measurements: never negative, whatever a
        # provider or an estimator returned.
        CheckConstraint(
            "cached_input_tokens >= 0 AND uncached_input_tokens >= 0 "
            "AND output_tokens >= 0 AND reasoning_tokens >= 0 "
            "AND image_units >= 0 AND audio_units >= 0 "
            "AND file_processing_units >= 0 AND tool_calls >= 0 AND agent_steps >= 0",
            name="ck_usage_ledger_non_negative_usage",
        ),
        CheckConstraint(
            "usage_source IN ('provider_reported','estimated')",
            name="ck_usage_ledger_usage_source",
        ),
        # Deltas are SIGNED, and their sign is fixed by the event type. The
        # running sum of a reservation's deltas equals what that reservation
        # currently consumes — which is what makes the ledger reconcilable
        # against the coordination row rather than merely parallel to it:
        #
        #   reserved     +R           sum = R   (in flight, worst case)
        #   settled      +(S - R)     sum = S   (usually negative: S <= R)
        #   released     -R           sum = 0
        #   expired      -R           sum = 0
        #   failed       -R           sum = 0
        #   settled_late +S           sum = S   (from an expired sum of 0)
        #   adjusted     +/-D         sum = S + D
        #
        # 'reserved' and 'settled_late' may be zero, not merely positive: an
        # exempt profile legitimately reserves and settles nothing.
        CheckConstraint(
            "(event_type IN ('reserved','settled_late') AND delta_compute_units >= 0"
            "  AND delta_micro_usd >= 0)"
            " OR (event_type IN ('released','expired','failed')"
            "     AND delta_compute_units <= 0 AND delta_micro_usd <= 0)"
            " OR event_type IN ('settled','adjusted')",
            name="ck_usage_ledger_delta_sign",
        ),
        # The reporting query: one account's events over a period.
        Index(
            "ix_usage_ledger_account_time",
            "billing_account_id",
            "product_id",
            "occurred_at",
        ),
        # The reconciliation queue.
        Index("ix_usage_ledger_reconciliation", "requires_reconciliation", "occurred_at"),
    )
