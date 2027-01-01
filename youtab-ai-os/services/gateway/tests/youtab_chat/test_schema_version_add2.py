"""ADD-2 schema_version invariant enforcement for Phase 7.U Layer 1.

Per ROADMAP §13 line 726:

    "Every chat-protocol payload (request + response + each SSE event
    frame) carries ``schema_version: \"1.0\"``. Test asserts an embedder
    sending the old schema does NOT break against a payload with a new
    additive field (graceful additive evolution). Complements URL
    versioning (``/v1/``); URL versions handle breaking changes,
    payload ``schema_version`` handles additive evolution within a
    major version."

Operator-locked Q2 (a) 2026-06-10: the enumeration of wire shapes is
a **curated allowlist** in :mod:`tests.youtab_chat.wire_shapes` — NOT
auto-discovered. Reasoning recorded in that manifest's docstring.

OWASP coverage:

* **A04 Insecure design.** The pinned ``required_fields`` set per
  wire shape detects silent contract widening (a previously-optional
  field becoming required) — exactly the kind of change that breaks
  embedders quietly.
* **A08 Software/Data Integrity.** Every wire shape carries the
  literal ``"1.0"`` — a bump or omission breaks tests immediately,
  forcing a deliberate operator-audited change.
"""

from __future__ import annotations

import importlib
import pathlib
import typing
from typing import get_args, get_origin

import pytest
from pydantic import BaseModel, ValidationError

from tests.youtab_chat.wire_shapes import (
    SSE_ERROR_FRAME_SOURCE_PIN,
    WIRE_SHAPES,
    WireShape,
)


_EXPECTED_SCHEMA_VERSION: str = "1.0"


def _load_model(import_path: str) -> type[BaseModel]:
    """Turn ``module.path:ClassName`` into the actual class."""
    module_name, class_name = import_path.split(":")
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    assert isinstance(cls, type) and issubclass(
        cls, BaseModel
    ), f"{import_path}: resolved object is not a pydantic.BaseModel subclass"
    return cls


def _minimal_payload(shape: WireShape) -> dict:
    """Build the minimum-required payload for the shape (additive
    evolution proof).

    For required fields whose type is non-trivial (a sub-model), we
    construct a tiny instance. The exact value doesn't matter — only
    that Pydantic accepts the shape with NOTHING beyond what's
    structurally required."""
    out: dict = {}
    for required in shape.required_fields:
        # Specific seeds for the known required-typed fields. The
        # tests rely on the field names being stable; if the manifest
        # is updated to point to a different schema, the seed map
        # must be extended.
        seed = _SEED_VALUES.get(required)
        if seed is None:
            raise AssertionError(
                f"no seed value for required field {required!r}; extend "
                "the _SEED_VALUES map at the top of test_schema_version_add2.py"
            )
        out[required] = seed
    return out


# Seed-value map for required fields. Centralised so adding a new
# required field (which itself should be operator-audited) is a single
# locus of change. Each value is the smallest legal payload for that
# field's type per the existing wire-shape Pydantic constraints.
_SEED_VALUES: dict = {
    "id": "ct_id_minimal",
    "thread_id": "ct_thread_minimal",
    "sequence": 0,
    "role": "user",
    "content": "ct_minimal_content",
    "finish_reason": "stop",
    "model_identity": {
        "provider": "ollama",
        "family": "qwen",
        "variant": "qwen2.5-coder:14b",
    },
    "messages": [
        {
            "id": "ct_id_msg",
            "thread_id": "ct_thread_msg",
            "sequence": 0,
            "role": "user",
            "content": "ct_seed_message_content",
        }
    ],
}


# ---------------------------------------------------------------------------
# Per-wire-shape parametrized matrix.
# ---------------------------------------------------------------------------


_SHAPE_IDS = [s.import_path for s in WIRE_SHAPES]


@pytest.mark.parametrize("shape", WIRE_SHAPES, ids=_SHAPE_IDS)
def test_ct_wire_shape_has_schema_version_field(shape: WireShape) -> None:
    """Every wire shape MUST declare a ``schema_version`` field."""
    cls = _load_model(shape.import_path)
    assert "schema_version" in cls.model_fields, (
        f"{shape.import_path}: missing schema_version field. Per "
        "ROADMAP §13 ADD-2, every wire shape MUST carry it."
    )


@pytest.mark.parametrize("shape", WIRE_SHAPES, ids=_SHAPE_IDS)
def test_ct_wire_shape_schema_version_default_is_one_zero(
    shape: WireShape,
) -> None:
    """The schema_version default literal MUST be exactly ``"1.0"``.

    A bump to ``"1.1"`` here without a corresponding URL version bump
    is the exact kind of silent contract change ADD-2 forbids."""
    cls = _load_model(shape.import_path)
    field = cls.model_fields["schema_version"]
    assert field.default == _EXPECTED_SCHEMA_VERSION, (
        f"{shape.import_path}: schema_version default is "
        f"{field.default!r}, expected {_EXPECTED_SCHEMA_VERSION!r}. "
        "Bumping the literal requires a /v2/ URL version too."
    )


@pytest.mark.parametrize("shape", WIRE_SHAPES, ids=_SHAPE_IDS)
def test_ct_wire_shape_schema_version_type_is_literal_one_zero(
    shape: WireShape,
) -> None:
    """Pydantic's ``Literal["1.0"]`` enforcement at validation time
    is the structural guarantee that bumps must be intentional. Verify
    the annotation is the expected literal type."""
    cls = _load_model(shape.import_path)
    field = cls.model_fields["schema_version"]
    annotation = field.annotation
    # typing.Literal["1.0"] — extract the args.
    origin = get_origin(annotation)
    assert origin is typing.Literal, (
        f"{shape.import_path}: schema_version annotation is "
        f"{annotation!r}, expected typing.Literal['1.0']"
    )
    args = get_args(annotation)
    assert args == (_EXPECTED_SCHEMA_VERSION,), (
        f"{shape.import_path}: Literal args are {args!r}, expected "
        f"({_EXPECTED_SCHEMA_VERSION!r},)"
    )


@pytest.mark.parametrize("shape", WIRE_SHAPES, ids=_SHAPE_IDS)
def test_ct_wire_shape_rejects_non_one_zero_schema_version(
    shape: WireShape,
) -> None:
    """Sending ``schema_version='2.0'`` must fail Pydantic validation.

    Proves the Literal enforcement is live, not just declared.
    """
    cls = _load_model(shape.import_path)
    payload = _minimal_payload(shape)
    payload["schema_version"] = "2.0"
    with pytest.raises(ValidationError):
        cls.model_validate(payload)


@pytest.mark.parametrize("shape", WIRE_SHAPES, ids=_SHAPE_IDS)
def test_ct_wire_shape_minimal_payload_validates(shape: WireShape) -> None:
    """Additive-evolution proof: a minimal payload (just required
    fields, no schema_version supplied) MUST validate.

    This is the operator-locked "old client doesn't break against a
    new optional field" semantics from ROADMAP §13 ADD-2. If a future
    PR moves a previously-optional field to required, this test
    fails — forcing review."""
    cls = _load_model(shape.import_path)
    payload = _minimal_payload(shape)
    instance = cls.model_validate(payload)
    # And: the default schema_version is applied.
    assert getattr(instance, "schema_version") == _EXPECTED_SCHEMA_VERSION


@pytest.mark.parametrize("shape", WIRE_SHAPES, ids=_SHAPE_IDS)
def test_ct_wire_shape_required_field_set_pinned(shape: WireShape) -> None:
    """The set of REQUIRED fields per wire shape is pinned in the
    manifest. A future PR that adds a new required field will trip
    this test, forcing the operator to review whether the change is
    truly additive vs. a breaking widening."""
    cls = _load_model(shape.import_path)
    actual_required = {
        name
        for name, info in cls.model_fields.items()
        if info.is_required() and name != "schema_version"
    }
    assert actual_required == shape.required_fields, (
        f"{shape.import_path}: required-field set drift. "
        f"manifest expected={sorted(shape.required_fields)} "
        f"actual={sorted(actual_required)}. Either update the manifest "
        "(if the addition is intentional + additive) OR revert the "
        "field-required change (if it would break embedders)."
    )


# ---------------------------------------------------------------------------
# Special-case — the SSE error frame is a plain dict (operator Q3 (a)).
# We verify the source-literal carries the schema_version="1.0" pin.
# ---------------------------------------------------------------------------


def test_ct_sse_error_frame_dict_literal_in_endpoint_source() -> None:
    """Operator-locked Q3 (a): the ``event: error`` SSE frame is a
    plain Python dict in ``endpoint.py``, NOT a Pydantic model.

    ADD-2 still applies — verify the source-literal carries the
    expected ``"schema_version": "1.0"`` pair. Promotion of this
    dict to a Pydantic StreamErrorEvent is recorded as backlog
    #230.

    Path derivation: ``parents[2]`` from this test file resolves to
    ``services/gateway/`` (gateway root), NOT the repo root. The
    SSE_ERROR_FRAME_SOURCE_PIN ``file`` is therefore
    gateway-root-relative (matching the convention used by
    ``test_module_boundary_add1.py``). This is cwd-invariant — the
    test passes whether pytest runs from the repo root, the gateway
    directory, or any other cwd."""
    # parents[0] = tests/youtab_chat/, parents[1] = tests/,
    # parents[2] = services/gateway/ (gateway root).
    gateway_root = pathlib.Path(__file__).resolve().parents[2]
    target = gateway_root / SSE_ERROR_FRAME_SOURCE_PIN["file"]
    assert target.is_file(), (
        f"endpoint source not found at {target!r}. If the file moved, "
        "update SSE_ERROR_FRAME_SOURCE_PIN in wire_shapes.py."
    )
    source = target.read_text(encoding="utf-8")
    expected_literal = SSE_ERROR_FRAME_SOURCE_PIN["expected_literal"]
    assert expected_literal in source, (
        f"{target}: missing source-literal {expected_literal!r} for "
        "the SSE error frame. The plain-dict error frame MUST carry "
        "schema_version='1.0' until backlog #230 promotes it to "
        "Pydantic."
    )


def test_ct_wire_shape_manifest_coverage_minimum() -> None:
    """Sanity check: the manifest enumerates at least the 5 wire shapes
    that shipped through Cap 1 + Cap 2 (2026-06-10). If a future PR
    shrinks this below 5, fail closed and force a review of whether
    a wire shape was removed (would be a breaking change)."""
    assert len(WIRE_SHAPES) >= 5, (
        f"WIRE_SHAPES count dropped below 5 (now {len(WIRE_SHAPES)}). "
        "Cap 1 + Cap 2 shipped 5 wire shapes (ChatMessageIn, "
        "ChatMessageOut, ExecutionRequest, TokenFrame, ExecutionResult). "
        "Removing one is a breaking change — confirm intent."
    )
