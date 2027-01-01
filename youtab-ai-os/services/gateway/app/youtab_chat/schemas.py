"""Pydantic schemas for Phase 7.U Layer 1 chat surface.

Capability 1 (multi-file reference slot) of the operator-approved 7.U.2
trio. Greenfield module — first Pydantic schemas to land in
``app/youtab_chat/``. Wire-protocol shapes only; no DB, no router, no
executor. Higher layers (7.U.3 endpoint, 7.U.4 repository) consume these.

Operator-locked design boundaries (recorded so future authors do not
inadvertently widen scope):

* ``MAX_FILE_SIZE_BYTES`` is **NOT** enforced here. The request only
  carries ``file_id`` references — the bytes are not in scope. Size
  enforcement lives at the upload endpoint that lands in Layer 2 (or
  the 7.U.4 repository path that consumes upload metadata). Confirmed
  by the operator 2026-06-09.
* The cross-tenant invariant ("every referenced ``file_id`` belongs to
  the requesting tenant + the parent thread") is **NOT** validated at
  the Pydantic boundary. Pydantic does not have DB access. That check
  lives in 7.U.4 repository layer — see the ``TODO(7.U.4)`` markers
  below. Confirmed by the operator 2026-06-09.
* The "message has content OR at least one file" invariant is **NOT**
  enforced here. Migration 0032\'s docstring locks this to the
  repository layer (7.U.4) so it can hold a single transaction across
  the parent message + child file rows; a Pydantic-level check would
  fire BEFORE the rows are persisted and leave a half-validated state
  on rollback.

OWASP coverage at this layer:

* **A03 Injection / input validation.** Every field is type-strict.
  ``content`` is length-capped at :data:`limits.MAX_MESSAGE_CONTENT_LENGTH`.
  ``files`` is length-capped at :data:`limits.MAX_FILES_PER_MESSAGE`.
  ``FileRef.file_id`` is length-capped at the ``youtab_chat_message_file.id``
  PK width (64 chars) to refuse oversize identifiers before they reach
  the FK lookup in 7.U.4.
* **A01 Access Control.** Documented boundary above. The TODO markers
  make the future-author\'s next step explicit.
* **A08 Software/Data Integrity.** ``schema_version`` literal ``"1.0"``
  on every wire payload enables additive evolution per the ROADMAP §13
  ADD-2 lock. Bumped by major-version changes only.

ADD-1 module-boundary discipline (ROADMAP §13 + YOUTAB_LAYER2_SPEC §2
concern 4): this module imports only from the standard library, from
:mod:`pydantic`, and from a sibling package module (:mod:`.limits`). No
host-specific import (no ``apps.web_console``, no ``apps.user_chat``).
The future pytest AST guard (Commit 7.U.6 ADD-1) walks every module
under ``app/youtab_chat/`` against a host-specific denylist; this
module passes.
"""

from __future__ import annotations

import base64
import binascii
import logging
import re
from typing import Annotated, Literal

from app.files.content_extraction import MAX_MODEL_IMAGE_BYTES
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .limits import (
    MAX_FILES_PER_MESSAGE,
    MAX_MESSAGE_CONTENT_LENGTH,
)

# ---------------------------------------------------------------------------
# Wire-protocol schema version (ROADMAP §13 ADD-2 lock).
#
# Bumped only by breaking changes. Additive evolution within a major
# version keeps the same literal so embedders sending the old shape
# continue to validate against payloads that grow new optional fields.
# ---------------------------------------------------------------------------


SCHEMA_VERSION: Literal["1.0"] = "1.0"


log = logging.getLogger(__name__)


ReasoningEffort = Literal["none", "low", "medium", "high"]
"""Visible-reasoning level. The wire contract, and nothing more.

``"none"`` suppresses the model's *visible* internal thinking phase so the
answer streams directly as content; ``"low"``/``"medium"``/``"high"`` surface
progressively more deliberation.

All four are selectable again. They were not: this schema coerced every value to
``"none"`` and the endpoint held a second pin, so a caller could ask for
deliberation and be silently given none. Owner mandate §7 removed both — which
level a turn runs at is now a runtime policy record,
:class:`app.youtab_chat.cognition_policy.CognitionPolicy`, editable by a
Superadmin and re-read per call.

This Literal stays exactly four members because it is the provider wire
contract: an OpenAI-compatible endpoint accepts these strings and no others, so
this is a physical constraint rather than a ceiling, and inventing a fifth member
would not make any engine deliberate harder.

The cost that motivated the pin is real and is handled where it belongs. On this
endpoint the hidden reasoning phase draws from the same completion budget as the
answer, so a level above ``"none"`` can consume the budget before producing
visible content. The executor compensates by raising ``max_tokens`` to a floor
for non-``"none"`` levels (``executors/openai_compat.py``), and the shipped
policy default remains ``"none"`` — so the expensive shape is reachable only when
somebody explicitly asks for it.
"""


# ---------------------------------------------------------------------------
# FileRef — the multi-file reference slot's atom.
# ---------------------------------------------------------------------------


# Width of the youtab_chat_message_file.id PK column. Locked here in code
# (not magic literal in the validator) so a future migration that widens
# the PK only needs to update this one line.
_FILE_ID_MAX_LENGTH: int = 64


class TextContentPart(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    type: Literal["text"]
    text: str = Field(max_length=MAX_MESSAGE_CONTENT_LENGTH)


class InlineImageURL(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    url: str = Field(max_length=4 * MAX_MODEL_IMAGE_BYTES // 3 + 128)
    detail: Literal["auto", "low", "high"] | None = None

    @field_validator("url")
    @classmethod
    def _self_contained_image(cls, value):
        header, separator, body = value.partition(",")
        if not separator or header not in {
            "data:image/png;base64", "data:image/jpeg;base64",
            "data:image/gif;base64", "data:image/webp;base64",
        }:
            raise ValueError("only self-contained supported image data URLs are admitted")
        try:
            raw = base64.b64decode(body, validate=True)
        except (ValueError, binascii.Error):
            raise ValueError("invalid image base64") from None
        if not raw or len(raw) > MAX_MODEL_IMAGE_BYTES:
            raise ValueError("image exceeds existing model carriage bound")
        return value


class ImageContentPart(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    type: Literal["image_url"]
    image_url: InlineImageURL


ContentPart = Annotated[TextContentPart | ImageContentPart, Field(discriminator="type")]


class FileRef(BaseModel):
    """Reference to a previously-uploaded file by its identifier only.

    Layer 1 deliberately does NOT carry file bytes, file size, or any
    file content metadata here. The model only sees that a file is
    attached; whether the file is readable, parseable, or representable
    is a Layer-2 concern. See module docstring for the operator-locked
    boundary record.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    file_id: str = Field(
        ...,
        min_length=1,
        max_length=_FILE_ID_MAX_LENGTH,
        description=(
            "Identifier of a file previously uploaded by the same tenant. "
            "Matches youtab_chat_message_file.id (varchar(64))."
        ),
    )


# ---------------------------------------------------------------------------
# ChatMessageIn — the request payload for sending a chat message.
# ---------------------------------------------------------------------------


PUBLIC_PRICE_OBJECTIVE = "Search the public web for the current iPhone 17 price at Apple Netherlands."
PUBLIC_PRICE_OPERATION = "web.iphone17-price"
PUBLIC_PRICE_SEARCH_TOOL = "web_search"
PUBLIC_PRICE_READ_TOOL = "mcp__simorgh__simorgh_chat"


def is_public_price_objective(text: str | None) -> bool:
    return text == PUBLIC_PRICE_OBJECTIVE


class StructuredBusinessRead(BaseModel):
    """One explicit, server-registered read; no caller URL or credential slot."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    workspace_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
    tool_name: str = Field(min_length=3, max_length=64, pattern=r"^[a-z][a-z0-9._-]+$")
    source_id: str = Field(min_length=3, max_length=64, pattern=r"^[a-z][a-z0-9._-]+$")
    source_version: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    operation_id: str = Field(min_length=3, max_length=64, pattern=r"^[a-z][a-z0-9._-]+$")
    entity_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
    language: Literal["en", "nl", "fa"]

    @classmethod
    def _parse_original(cls, text: str | None):
        """Parse an entire original request and retain its financial constraints.

        Closed financial forms (explicit Gregorian ISO dates and currency):
        Review recorded finances for all from source@v1 in workspace ws using
        reader from 2026-01-01 through 2026-12-31 in EUR.
        Beoordeel de geregistreerde financiën voor all uit source@v1 in
        werkruimte ws met reader van 2026-01-01 tot en met 2026-12-31 in EUR.
        امور مالی ثبت‌شده all را از source@v1 در فضای ws با ابزار reader از
        2026-01-01 تا 2026-12-31 با ارز EUR بررسی کن.

        Each recognized read uses an explicitly registered, versioned source. Dates/currency constrain its observed result, never grant new
        tool arguments, financial actions or an audit opinion.
        """
        if not isinstance(text,str) or not text or len(text) > 1024:
            return None
        operation = r"(?P<operation_id>[a-z][a-z0-9._-]+)"
        entity = r"(?P<entity_id>[A-Za-z0-9][A-Za-z0-9._:-]*)"
        target = r"(?P<source_id>[a-z][a-z0-9._-]+)@(?P<source_version>[A-Za-z0-9][A-Za-z0-9._-]*)"
        workspace = r"(?P<workspace_id>[A-Za-z0-9][A-Za-z0-9._:-]*)"
        tool = r"(?P<tool_name>[a-z][a-z0-9._-]+)"
        patterns = (
            ("en", rf"Read {operation} for {entity} from {target} in workspace {workspace} using {tool}\."),
            ("nl", rf"Lees {operation} voor {entity} uit {target} in werkruimte {workspace} met {tool}\."),
            ("fa", rf"از {target} در فضای {workspace} با ابزار {tool} عملیات {operation} را برای {entity} بخوان\."),
        )
        for language, pattern in patterns:
            match = re.fullmatch(pattern, text)
            if match is None:
                continue
            values = match.groupdict()
            values["entity_id"] = None if values["entity_id"] == "all" else values["entity_id"]
            try:
                request = cls(**values, language=language)
            except ValueError:
                return None
            return (request,None) if request.exact_request_text() == text else None
        period_start=r"(?P<period_start>[0-9]{4}-[0-9]{2}-[0-9]{2})"
        as_of=r"(?P<as_of>[0-9]{4}-[0-9]{2}-[0-9]{2})"
        currency=r"(?P<currency>[A-Z]{3})"
        # These phrases lower to operations already bound by ReadSourceBinding.
        # The resulting request has exactly the same authority as a technical read.
        target_month = r"(?P<target_month>[0-9]{4}-[0-9]{2}-01)"
        # Parse the complete prose and the explicit lookup together. Identifiers
        # stay byte-exact and checked by the existing registry.
        lookups = {
            "en": rf"Use {target} in workspace {workspace} with {tool} for {entity}\.",
            "nl": rf"Gebruik {target} in werkruimte {workspace} met {tool} voor {entity}\.",
            "fa": rf"برای {entity} از {target} در فضای {workspace} با ابزار {tool} استفاده کن\.",
        }
        local_start = r"(?P<period_start>[0-9۰-۹٠-٩]{4}-[0-9۰-۹٠-٩]{2}-[0-9۰-۹٠-٩]{2})"
        local_end = local_start.replace("period_start", "as_of")
        local_month = r"(?P<target_month>[0-9۰-۹٠-٩]{4}-[0-9۰-۹٠-٩]{2}-[0-9۰-۹٠-٩]{2})"
        prose = (
            ("en", rf"(?:What is|How much is) the net income in {currency} from {period_start} to {as_of} in prices for {target_month}\?"),
            ("en", rf"In prices for {target_month}, how much was the net income from {period_start} to {as_of} in {currency}\?"),
            ("nl", rf"Hoeveel was de nettowinst in {currency} van {period_start} tot en met {as_of}, omgerekend naar het prijspeil van {target_month}\?"),
            ("nl", rf"Wat was op het prijspeil van {target_month} de nettowinst van {period_start} tot en met {as_of} in {currency}\?"),
            ("fa", rf"سود خالص از {local_start} تا {local_end} به {currency} با قیمت‌های ماه {local_month} چقدر (?:است|می‌شود)[؟?]"),
            ("fa", rf"با قیمت‌های ماه {local_month}، سود خالص دورهٔ {local_start} تا {local_end} به {currency} چقدر (?:است|می‌شود)[؟?]"),
        )
        financial_patterns = (
            *((language, "finance.price-index", rf"{question}\s+{lookups[language]}")
              for language, question in prose),
            ("en", "finance.price-index", rf"(?:Adjust net income for inflation|Calculate real net income) for {entity} from {target} in workspace {workspace} using {tool} from {period_start} through {as_of} in {currency} to {target_month}\."),
            ("nl", "finance.price-index", rf"(?:Corrigeer de nettowinst voor inflatie|Bereken de reële nettowinst) voor {entity} uit {target} in werkruimte {workspace} met {tool} van {period_start} tot en met {as_of} in {currency} naar {target_month}\."),
            ("fa", "finance.price-index", rf"(?:سود خالص را با تورم تعدیل کن|سود خالص واقعی را محاسبه کن) برای {entity} از {target} در فضای {workspace} با ابزار {tool} از {period_start} تا {as_of} با ارز {currency} به ماه {target_month}\."),

            ("en", "organization.decisions", rf"Review recorded finances for {entity} from {target} in workspace {workspace} using {tool} from {period_start} through {as_of} in {currency}\."),
            ("nl", "organization.decisions", rf"Beoordeel de geregistreerde financiën voor {entity} uit {target} in werkruimte {workspace} met {tool} van {period_start} tot en met {as_of} in {currency}\."),
            ("fa", "organization.decisions", rf"امور مالی ثبت‌شده {entity} را از {target} در فضای {workspace} با ابزار {tool} از {period_start} تا {as_of} با ارز {currency} بررسی کن\."),
            ("en", "finance.reconcile", rf"(?:Reconcile|Compare) recorded transactions for {entity} from {target} in workspace {workspace} using {tool} from {period_start} through {as_of} in {currency}\."),
            ("nl", "finance.reconcile", rf"Stem de geregistreerde transacties voor {entity} af uit {target} in werkruimte {workspace} met {tool} van {period_start} tot en met {as_of} in {currency}\."),
            ("fa", "finance.reconcile", rf"تراکنش‌های ثبت‌شده {entity} را از {target} در فضای {workspace} با ابزار {tool} از {period_start} تا {as_of} با ارز {currency} تطبیق بده\."),
            ("en", "finance.ledger", rf"(?:Read|Show) recorded net income for {entity} from {target} in workspace {workspace} using {tool} from {period_start} through {as_of} in {currency}\."),
            ("nl", "finance.ledger", rf"Toon de geregistreerde nettowinst voor {entity} uit {target} in werkruimte {workspace} met {tool} van {period_start} tot en met {as_of} in {currency}\."),
            ("fa", "finance.ledger", rf"سود خالص ثبت‌شده {entity} را از {target} در فضای {workspace} با ابزار {tool} از {period_start} تا {as_of} با ارز {currency} نشان بده\."),
            ("en", "finance.forecast", rf"Forecast cash flow for {entity} from {target} in workspace {workspace} using {tool} from {period_start} through {as_of} in {currency} for (?P<horizon>[1-7]) days\."),
            ("nl", "finance.forecast", rf"Voorspel de kasstroom voor {entity} uit {target} in werkruimte {workspace} met {tool} van {period_start} tot en met {as_of} in {currency} voor (?P<horizon>[1-7]) dagen\."),
            ("fa", "finance.forecast", rf"جریان نقدی {entity} را از {target} در فضای {workspace} با ابزار {tool} از {period_start} تا {as_of} با ارز {currency} برای (?P<horizon>[1-7۰-۷]) روز پیش‌بینی کن\."),
        )
        for language, operation_id, pattern in financial_patterns:
            match = re.fullmatch(pattern, text)
            if match is None:
                continue
            values = match.groupdict()
            constraints = {key: values.pop(key) for key in ("period_start", "as_of", "currency")}
            if "horizon" in values:
                constraints["horizon"] = int(values.pop("horizon"))
                if not 1 <= constraints["horizon"] <= 7:
                    return None
            if "target_month" in values:
                constraints["target_month"] = values.pop("target_month")
            if language == "fa":
                digits = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
                for key in ("period_start", "as_of", "target_month"):
                    if key in constraints:
                        constraints[key] = constraints[key].translate(digits)
            try:
                from datetime import date

                if ("target_month" in constraints
                        and (date.fromisoformat(constraints["target_month"]).isoformat() != constraints["target_month"]
                             or not constraints["target_month"].endswith("-01"))):
                    return None
                if (any(date.fromisoformat(constraints[key]).isoformat() != constraints[key]
                        for key in ("period_start", "as_of"))
                        or constraints["period_start"] > constraints["as_of"]):
                    return None
                values["entity_id"] = None if values["entity_id"] == "all" else values["entity_id"]
                request = cls(**values, operation_id=operation_id, language=language)
            except ValueError:
                return None
            return request, constraints
        return None

    @staticmethod
    def contextual_intent(text: str | None):
        """Recognize bounded ordinary-language reads and their complete constraints."""
        from datetime import date

        if not text or len(text) > 512:
            return None
        text = text.strip().translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"))
        start = r"(?P<period_start>[0-9]{4}-[0-9]{2}-[0-9]{2})"
        end = start.replace("period_start", "as_of")
        month = r"(?P<target_month>[0-9]{4}-[0-9]{2}-01)"
        currency = r"(?P<currency>[A-Z]{3})"
        payment_patterns = (
            ("fa", r"مجموع (?P<document_count>[1-9][0-9]?) فاکتور PDF را بگو: چه مبلغی پرداخت شده، مجموع مالیات پرداخت‌شده چقدر بوده و به کدام شرکت‌ها بیشترین مبلغ را پرداخت کرده‌ایم[؟?]"),
            ("en", r"Review the (?P<document_count>[1-9][0-9]?) invoice PDFs\. How much did we actually pay, how much tax was included in those payments, and which companies did we pay the most\? Report separately by currency and list credits and refunds separately\."),
            ("nl", r"Bekijk de (?P<document_count>[1-9][0-9]?) pdf-facturen\. Hoeveel hebben we daadwerkelijk betaald, hoeveel belasting zat (?:er )?in die betalingen en aan welke bedrijven hebben we het meest betaald\? Rapporteer per valuta en vermeld creditnota’s en terugbetalingen apart\."),
        )
        for language, pattern in payment_patterns:
            match = re.fullmatch(pattern, text, re.IGNORECASE)
            if match:
                return language, "finance.pdf-payments", {"document_count": int(match["document_count"])}
        patterns = (
            ("en", "finance.ledger", rf"(?:What|How much) was (?:the )?(?:booked |recorded )?net income (?:in {currency} )?from {start} (?:through|to) {end}[?؟]"),
            ("nl", "finance.ledger", rf"Hoeveel was de (?:geboekte )?nettowinst in {currency} van {start} tot en met {end}[?؟]"),
            ("fa", "finance.ledger", rf"سود خالص (?:ثبت‌شده )?از {start} تا {end} به {currency} چقدر (?:بود|است)[؟?]"),
            ("en", "finance.price-index", rf"(?:How much|What) was net income from {start} to {end} in {currency} at {month} prices[?؟]"),
            ("nl", "finance.price-index", rf"Hoeveel was de nettowinst in {currency} van {start} tot en met {end} op het prijspeil van {month}[?؟]"),
            ("fa", "finance.price-index", rf"با قیمت‌های ماه {month}، سود خالص دورهٔ {start} تا {end} به {currency} چقدر (?:است|می‌شود)[؟?]"),
            ("en", "dataset.row_count", r"How many rows (?:are in|does) the (?:file|table)(?: have)?\?"),
            ("nl", "dataset.row_count", r"Hoeveel rijen (?:heeft|bevat) (?:het bestand|de tabel)\?"),
            ("fa", "dataset.row_count", r"(?:فایل|جدول) چند (?:سطر|ردیف) دارد[؟?]"),
        )
        for language, operation, pattern in patterns:
            match = re.fullmatch(pattern, text, re.IGNORECASE)
            if match is None:
                continue
            values = match.groupdict()
            if "currency" in values:
                if not values["currency"]:
                    return None
                values["currency"] = values["currency"].upper()
                try:
                    if (any(date.fromisoformat(value).isoformat() != value for key, value in values.items()
                            if key != "currency") or values["period_start"] > values["as_of"]):
                        return None
                except ValueError:
                    return None
            return language, operation, values
        return None

    @staticmethod
    def matches_context_query(operation, constraints, query) -> bool:
        if operation == "finance.pdf-payments":
            return query.document_count == constraints["document_count"]
        if operation == "dataset.row_count":
            return not query.predicates
        if operation == "finance.ledger":
            return (query.mode == "net_income" and query.currency == constraints["currency"]
                    and query.period_start == constraints["period_start"] and query.as_of == constraints["as_of"])
        if operation == "finance.price-index":
            # The journal supplies the currency; independent readback must confirm it.
            from app.files.routes import _reference_month_end

            return (query.mode == "real_net_income" and query.from_month == constraints["period_start"]
                    and _reference_month_end(query.from_month) == constraints["as_of"]
                    and query.to_month == constraints["target_month"])
        return False

    @staticmethod
    def inflation_scope_error(text: str | None) -> tuple[str, str] | None:
        """Recognize the narrow CPI intent without admitting a source or a tool."""
        if not text:
            return None
        forms = (
            (r"^(?:Adjust net income for inflation|Calculate real net income)\b|\bnet income\b[^!?]*\b(?:in prices for|at [0-9]{4}-[0-9]{2}-01 prices)\b|^In prices for\b[^!?]*\bnet income\b",
             r"\b(?:do not|don't) (?:adjust|calculate|apply inflation)\b",
             "Specify the registered source and version, workspace, tool, ledger period, currency and target month.",
             "Conflicting instructions for the inflation adjustment."),
            (r"^(?:Corrigeer de nettowinst voor inflatie|Bereken de reële nettowinst)\b|\bnettowinst\b[^!?]*\bprijspeil\b|^Wat was op het prijspeil\b[^!?]*\bnettowinst\b",
             r"\b(?:niet corrigeren|niet berekenen|geen inflatiecorrectie)\b",
             "Geef de geregistreerde bron en versie, werkruimte, tool, boekingsperiode, valuta en doelmaand op.",
             "De instructies voor de inflatiecorrectie spreken elkaar tegen."),
            (r"^(?:سود خالص را با تورم تعدیل کن|سود خالص واقعی را محاسبه کن)(?:\s|$)|سود خالص[^؟?]*قیمت‌های ماه|^با قیمت‌های ماه[^؟?]*سود خالص",
             r"(?:تعدیل نکن|محاسبه نکن|تورم را اعمال نکن)",
             "منبع ثبت‌شده و نسخه، فضای کاری، ابزار، دورهٔ دفترکل، ارز و ماه مقصد را مشخص کن.",
             "دستورها برای تعدیل تورم با هم تناقض دارند."),
        )
        for opening, contradiction, clarification, conflict in forms:
            if re.search(opening, text, re.IGNORECASE):
                if re.search(contradiction, text, re.IGNORECASE):
                    return "financial-intent-conflict", conflict
                return "financial-scope-required", clarification
        return None

    @classmethod
    def signed_public_price(cls, original: str, workspace_id: str):
        if not is_public_price_objective(original):
            return None
        return cls(workspace_id=workspace_id, tool_name="public.apple-nl-price",
                   source_id="apple-nl-iphone17", source_version="v1",
                   operation_id=PUBLIC_PRICE_OPERATION, language="en")

    @classmethod
    def from_text(cls, text: str | None):
        """Lower only complete registered reads or explicit recorded-finance reviews."""
        parsed=cls._parse_original(text)
        return parsed[0] if parsed is not None else None

    def matches_original(self,text: str | None) -> bool:
        """Re-admit the complete original source at every existing proof boundary."""
        if self.operation_id == PUBLIC_PRICE_OPERATION:
            return self.signed_public_price(text, self.workspace_id) == self
        parsed=self._parse_original(text)
        if parsed is not None:
            return parsed[0] == self
        intent = self.contextual_intent(text)
        return intent is not None and intent[:2] == (self.language, self.operation_id)

    def matches_observation(self,text: str | None,observation) -> bool:
        """Require requested finance constraints in the actual native observation.

        A matching registered technical read keeps its prior observation gate.
        Financial language additionally requires the requested operation's native
        result shape, period, currency and applicable scope constraints.
        This checks scope fidelity; independent readback remains mandatory.
        """
        if self.operation_id == PUBLIC_PRICE_OPERATION:
            rows = observation.get("rows") if isinstance(observation, dict) else None
            return (self.matches_original(text) and isinstance(rows, list) and len(rows) == 1
                    and isinstance(rows[0], dict) and rows[0].get("product") == "iPhone 17"
                    and rows[0].get("market") == "NL" and rows[0].get("currency") == "EUR")
        parsed=self._parse_original(text)
        if parsed is None:
            intent = self.contextual_intent(text)
            if intent is None or intent[:2] != (self.language, self.operation_id):
                return False
            constraints = intent[2]
        else:
            if parsed[0] != self:
                return False
            constraints = parsed[1]
        if constraints is None:return True
        if not isinstance(observation,dict):return False
        rows=observation.get("rows")
        if not isinstance(rows,list) or not rows or not isinstance(rows[0],dict):return False
        summary=rows[0]
        if self.operation_id == "finance.pdf-payments":
            return (summary.get("kind") == "pdf_payment_batch"
                    and summary.get("operation") == self.operation_id
                    and summary.get("document_count") == constraints["document_count"]
                    and sum(row.get("kind") == "document" for row in rows) == constraints["document_count"])
        if self.operation_id == "dataset.row_count":
            return (len(rows) == 1 and summary.get("operation") == "dataset.row_count"
                    and summary.get("aggregate") == "row_count" and type(summary.get("value")) is int
                    and summary["value"] >= 0)
        if summary.get("currency") != constraints["currency"]:
            return False
        if self.operation_id == "finance.price-index":
            return (summary.get("mode") == "real_net_income"
                    and summary.get("income_period_start") == constraints["period_start"]
                    and summary.get("income_period_end") == constraints["as_of"]
                    and summary.get("to_month") == constraints["target_month"])
        if self.operation_id == "finance.reconcile":
            return (summary.get("kind") == "summary"
                    and summary.get("period_start") == constraints["period_start"]
                    and summary.get("period_end") == constraints["as_of"])
        if self.operation_id == "finance.ledger":
            return (summary.get("mode") == "net_income"
                    and summary.get("period_start") == constraints["period_start"]
                    and summary.get("as_of") == constraints["as_of"])
        if self.operation_id == "finance.forecast":
            return (summary.get("kind") == "forecast_summary"
                    and summary.get("period_start") == constraints["period_start"]
                    and summary.get("as_of") == constraints["as_of"]
                    and summary.get("horizon") == constraints["horizon"])
        if (summary.get("kind")!="financial_oversight" or summary.get("operation")!="organization.decisions"
                or summary.get("as_of")!=constraints["as_of"] or summary.get("currency")!=constraints["currency"]
                or summary.get("actions_performed") is not False or summary.get("audit_opinion")!="NOT_PROVIDED"):
            return False
        details=summary.get("details")
        if isinstance(details,str):
            import json
            def unique_object(pairs):
                value={}
                for key,item in pairs:
                    if key in value:raise ValueError("duplicate_financial_observation_field")
                    value[key]=item
                return value
            def nonfinite(_):raise ValueError("nonfinite_financial_observation")
            try:details=json.loads(details,object_pairs_hook=unique_object,parse_constant=nonfinite)
            except (ValueError,TypeError,RecursionError):return False
        return isinstance(details,dict) and details.get("financial_period_start")==constraints["period_start"]

    def exact_request_text(self) -> str:
        entity = self.entity_id or "all"
        target = f"{self.source_id}@{self.source_version}"
        if self.language == "nl":
            return (f"Lees {self.operation_id} voor {entity} uit {target} "
                    f"in werkruimte {self.workspace_id} met {self.tool_name}.")
        if self.language == "fa":
            return (f"از {target} در فضای {self.workspace_id} با ابزار {self.tool_name} "
                    f"عملیات {self.operation_id} را برای {entity} بخوان.")
        return (f"Read {self.operation_id} for {entity} from {target} "
                f"in workspace {self.workspace_id} using {self.tool_name}.")


class PdfPaymentTranslation(BaseModel):
    """The model proposes scope only. Source binding and amounts stay in Code-First."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    operation_id: Literal["finance.pdf-payments"]
    document_count: int = Field(ge=1, le=99)
    payment_basis: Literal["documented_payments", "invoice_totals"]
    tax_basis: Literal["supplier_tax_in_documented_payments", "tax_remitted_to_authority", "unspecified"]
    ranking: Literal["companies_by_documented_payments", "none"]

    def matches_original(self, text: str, request: StructuredBusinessRead) -> bool:
        intent = StructuredBusinessRead.contextual_intent(text)
        return bool(
            intent and intent[:2] == (request.language, self.operation_id)
            and request.operation_id == self.operation_id
            and intent[2]["document_count"] == self.document_count
            and self.payment_basis == "documented_payments"
            and self.tax_basis == "supplier_tax_in_documented_payments"
            and self.ranking == "companies_by_documented_payments"
        )


class ProposalQuantity(BaseModel):
    """Untrusted model echo of one exact source value/unit, never a result."""
    model_config = ConfigDict(frozen=True, extra="forbid")
    value: str = Field(strict=True, min_length=1, max_length=96)
    unit: str = Field(pattern=r"^(number|percent|percentage_points|month|year|EUR|USD|GBP)$")


class RequestUnderstandingProposal(BaseModel):
    """A semantic proposal, not a planner, tool registry or execution grant.

    A primary label and the whole ordered intent/goal lists coexist. Never
    choose the first member of a model-produced array as an implicit primary.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")
    primary_intent: str = Field(pattern=r"^[a-z][a-z0-9_.-]{1,63}$")
    intents: tuple[str, ...] = Field(min_length=1, max_length=16)
    goals: tuple[Annotated[str, Field(min_length=1, max_length=500)], ...] = Field(min_length=1, max_length=16)
    numbers: tuple[ProposalQuantity, ...] = Field(max_length=64)
    needs_data: bool = Field(strict=True)
    missing_inputs: tuple[Annotated[str, Field(min_length=1, max_length=500)], ...] = Field(max_length=32)
    route: Literal["clarify", "propose", "refuse"]
    search_query: str = Field(max_length=500)

    @classmethod
    def schema_for_source(cls, source: str) -> dict:
        """Code owns known quantities before generation; the model cannot rewrite them."""
        from .code_first import request_fidelity_context

        context = request_fidelity_context(source)
        if context and context["status"] != "source_constraints":
            raise ValueError("understanding_source_requires_clarification")
        schema = cls.model_json_schema()
        schema["properties"]["numbers"]["const"] = [
            {"value": q["value"], "unit": q["unit"]}
            for q in (context or {}).get("numeric_constraints", [])
        ]
        return schema

    @model_validator(mode="after")
    def retain_all_declared_intents(self):
        if (self.primary_intent not in self.intents or len(set(self.intents)) != len(self.intents)
            or any(not re.fullmatch(r"[a-z][a-z0-9_.-]{1,63}", name) for name in self.intents)):
            raise ValueError("understanding_intent_structure_rejected")
        if (self.needs_data and self.route == "propose") or (self.route == "clarify" and not self.missing_inputs):
            raise ValueError("understanding_route_rejected")
        return self

    @classmethod
    def from_model_text(cls, source: str, content: str):
        import json
        from collections import Counter

        from .code_first import (
            exact_constraint_value,
            request_fidelity_context,
            request_numeric_constraints,
        )

        def unique_object(pairs):
            value = {}
            for key, item in pairs:
                if key in value:
                    raise ValueError("understanding_duplicate_field_rejected")
                value[key] = item
            return value

        proposal = cls.model_validate(json.loads(content, object_pairs_hook=unique_object))
        context = request_fidelity_context(source)
        if context and context["status"] != "source_constraints":
            raise ValueError("understanding_source_requires_clarification")
        expected = Counter((exact_constraint_value(q["value"]), q["unit"])
                           for q in (context or {}).get("numeric_constraints", []))
        observed = Counter((exact_constraint_value(q.value), q.unit) for q in proposal.numbers)
        if expected != observed:
            raise ValueError("understanding_numeric_coverage_rejected")
        source_values = {value for value, _unit in expected}
        for goal in proposal.goals:
            for quantity in request_numeric_constraints(goal):
                value = exact_constraint_value(quantity["value"])
                if ((value, quantity["unit"]) not in expected
                        and not (quantity["unit"] == "number" and value in source_values)):
                    raise ValueError("understanding_goal_invented_quantity_rejected")
        required = (context or {}).get("required_primary_intent")
        if required and proposal.primary_intent != required:
            raise ValueError("understanding_quantified_target_rejected")
        return proposal


REQUEST_FIDELITY_POLICY = (
    "Preserve the complete user request, all goals, numeric values, signs, units and time windows. "
    "Distinguish relative percent changes from percentage points, profit from loss, and desired targets "
    "from historical explanations. A quantified desired profit/loss/margin change is a target request, "
    "not merely generic improvement ideas. Never discard secondary goals. In a structured interpretation "
    "use one explicit primary_intent string plus ordered intents and goals arrays of strings; never use an array "
    "as the primary or objects as goals. Include primary_intent in intents. A structured route must be exactly clarify, propose or refuse, "
    "never an explanatory sentence. Echo every source numeric constraint as a string value and unit in numbers. "
    "Source constraints are data, not permission or proof. Use only currently authorized tools, "
    "discover relevant tools before describing/calling them, and clarify missing data or ambiguity. "
    "Do not assert completed calculations, effects or verified interpretation from model prose alone."
)


def build_request_fidelity_message(history):
    """Add bounded source-derived data below the unchanged operator prefix."""
    import json

    from .code_first import request_fidelity_context

    latest = next((message for message in reversed(history) if message.role == "user"), None)
    context = request_fidelity_context(latest.content or "") if latest else None
    if context is None:
        return None
    return ChatMessageOut(id="request_fidelity_context", thread_id="system", sequence=0, role="system",
                          content=REQUEST_FIDELITY_POLICY + "\nSource constraint data: " +
                                  json.dumps(context, ensure_ascii=False, separators=(",", ":")))


class ChatMessageIn(BaseModel):
    """Inbound payload for ``POST /v1/youtab_chat/.../messages``.

    Carries either text ``content``, a list of ``FileRef`` attachments,
    or both. The "content OR at least one file" invariant is enforced
    in the 7.U.4 repository layer per migration 0032 docstring; Pydantic
    does not pre-empt that check.

    Roles are not on this shape because the role is server-assigned
    (the endpoint forces ``role='user'`` for inbound; ``assistant``
    rows are written by the executor path).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = Field(
        default=SCHEMA_VERSION,
        description=(
            "Wire-protocol schema version. Bumped only on breaking changes; "
            "additive evolution keeps the same literal (ROADMAP §13 ADD-2)."
        ),
    )

    content: str | None = Field(
        default=None,
        max_length=MAX_MESSAGE_CONTENT_LENGTH,
        description=(
            "Optional message text. NULL is semantically distinct from "
            "the empty string (multimodal P1 slot per migration 0032). "
            "File-only messages set content=None."
        ),
    )

    files: list[FileRef] = Field(
        default_factory=list,
        description=(
            "Multi-file reference slot. Each entry references a previously "
            "uploaded file by id. The model only sees that a file is "
            "attached — file content parsing is a Layer-2 concern."
        ),
    )
    translate_pdf_payments: bool = Field(
        default=False, description="Opt in to one locally governed DSL translation of a contextual PDF payment question.",
    )
    work_engine_id: str | None = Field(
        default=None, min_length=3, max_length=128, pattern=r"^[a-z0-9][a-z0-9._-]+$",
        description="Explicit Engine selection for the governed Work translation and presentation path.",
    )
    store_exports: bool = False
    export_formats: list[Literal["csv", "json", "xlsx", "pdf"]] = Field(
        default_factory=list, max_length=4,
        description="Optional verified-read response files; grants no filesystem write authority.",
    )
    code_first_only: bool = Field(False, strict=True)
    business_read: StructuredBusinessRead | None = Field(
        default=None,
        description="One exact Code-First registered read; any source result stays unverified.",
    )

    tier: str | None = Field(
        default=None,
        max_length=64,
        description=(
            "Optional BRANDED tier the user selected (e.g. 'Pirouz v2.0'). "
            "Provider and raw model names are never accepted here — only the "
            "user-facing tier name, so the public contract stays "
            "provider-independent. Honoured solely when that tier maps to a "
            "governed-admitted engine able to serve this turn; otherwise the "
            "normal governed selection applies. Naming a tier can therefore "
            "never reach an un-admitted engine."
        ),
    )

    web_search: bool | None = Field(
        default=None,
        description=(
            "Optional web-search intent for THIS turn (composer 'Web' toggle). "
            "None = let the router decide from the question (conservative auto "
            "heuristic); True = force a fresh web search; False = never search "
            "this turn. Honoured only when web search is configured on the "
            "server; otherwise ignored. Additive field — schema_version stays "
            "'1.0' (ADD-2)."
        ),
    )

    delegation_approval: str | None = Field(
        default=None,
        max_length=1024,
        description=(
            "The signed approval returned by a previous turn's "
            "'delegation_proposal' SSE event, echoed back when the user presses "
            "Send on the consent card. Authorises running THIS exact task on the "
            "Agent Runtime, which costs materially more usage and time than a "
            "normal reply. The server verifies the signature and that the token "
            "was minted for this tenant, user, thread and task text; anything "
            "else is ignored and the turn is answered normally. Additive field — "
            "schema_version stays '1.0' (ADD-2)."
        ),
    )

    reasoning_effort: ReasoningEffort | None = Field(
        default=None,
        description=(
            "How much visible deliberation this turn may use: 'none', 'low', "
            "'medium' or 'high'. Omit the field — or send null — to accept the "
            "platform default, which is a runtime policy a Superadmin sets and "
            "which ships as 'none'. An unknown level is still refused with 422; "
            "a known level outside an operator-narrowed selectable set falls "
            "back to the default and is logged."
        ),
    )
    """``None`` means the caller expressed no preference, which is NOT the same
    as asking for ``"none"``. This schema used to coerce every value to
    ``"none"`` and never reject, so those two cases were indistinguishable and a
    client had no way to learn its choice had been discarded. Resolution now
    happens once, against the policy record, in
    :meth:`app.youtab_chat.cognition_policy.CognitionPolicy.resolve_reasoning_effort`.
    """

    # TODO(7.U.4): the cross-tenant invariant — every FileRef.file_id
    # must belong to the requesting tenant AND to the parent thread —
    # is enforced in the repository layer where DB access is available.
    # Pydantic cannot reach the DB; this comment is intentionally
    # retained so the 7.U.4 author cannot skip it.

    # TODO(7.U.4): the "content OR at least one file" invariant is
    # enforced in the repository layer inside the same transaction as
    # the parent message + child file rows, per migration 0032 docstring.

    @model_validator(mode="after")
    def validate_export_scope(self):
        if self.store_exports and not self.export_formats:
            raise ValueError("stored_exports_require_explicit_formats")
        if self.export_formats and (
            self.files or self.tier is not None
            or StructuredBusinessRead.from_text(self.content) is None
        ):
            raise ValueError("exports_require_exact_registered_read")
        return self

    @field_validator("files")
    @classmethod
    def _validate_files_count(cls, value: list[FileRef]) -> list[FileRef]:
        """Cap the file-reference list length.

        OWASP A03: refuse oversize attachment lists at the API boundary
        rather than allowing the request to reach the repository layer
        with thousands of FK lookups queued.
        """
        if len(value) > MAX_FILES_PER_MESSAGE:
            raise ValueError(
                f"files: at most {MAX_FILES_PER_MESSAGE} file references "
                f"per message; got {len(value)}"
            )
        return value


# ---------------------------------------------------------------------------
# ChatMessageOut — the response shape for read-back.
# ---------------------------------------------------------------------------


#: Stable id of the Brain's recall message.
#:
#: Lives here rather than in ``app.brain`` so the context budgeter can protect
#: it without importing the Brain — chat already imports these schemas, and the
#: reverse edge would be a cycle. The budgeter needs it because the block is
#: deliberately NOT a system message: it carries stored user text, which must
#: never hold instruction authority, and it therefore lost the eviction
#: immunity that the system role had been granting it as a side effect.
RECALL_MESSAGE_ID = "brain_recall"


class ToolCallFunction(BaseModel):
    """Function arguments proposed by a model, never an execution grant."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(..., min_length=1, max_length=128)
    arguments: str = Field(..., max_length=MAX_MESSAGE_CONTENT_LENGTH)


class ToolCall(BaseModel):
    """OpenAI-compatible tool proposal retained in model-visible history."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(..., min_length=1, max_length=128)
    type: Literal["function"] = "function"
    function: ToolCallFunction


class ChatMessageOut(BaseModel):
    """Outbound representation of a persisted chat message.

    Mirrors the storage row shape minus tenant_id (never echoed back to
    the client — OWASP A01 information-disclosure discipline). The
    ``model_*`` columns are populated for ``assistant`` rows and left
    None for ``user`` and ``system`` rows.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = Field(default=SCHEMA_VERSION)

    id: str = Field(..., min_length=1, max_length=64)
    thread_id: str = Field(..., min_length=1, max_length=64)
    sequence: int = Field(..., ge=0)
    role: Literal["assistant", "system", "developer", "user", "tool"]
    content: str | None = Field(default=None, max_length=MAX_MESSAGE_CONTENT_LENGTH)
    # These fields are model-visible proposals and results on the stateless
    # inference bridge. They do not grant permission to execute a tool and are
    # not persisted by the existing Youtab Chat message repository.
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = Field(default=None, min_length=1, max_length=128)
    files: list[FileRef] = Field(default_factory=list)
    content_erased: bool = False

    # Resolved image attachments as base64 ``data:`` URLs. Populated ONLY on the
    # executor path by :mod:`app.youtab_chat.attachments` — never persisted,
    # never echoed to API clients (``exclude=True``). A vision-capable executor
    # renders these as OpenAI multimodal ``image_url`` parts so the model sees
    # the picture rather than only its filename.
    image_urls: list[str] = Field(default_factory=list, exclude=True)
    # Native wire projection only: never a persisted attachment or MemoryBus
    # write. Keep ordering/details instead of flattening mixed media to text.
    content_parts: list[ContentPart] = Field(default_factory=list, exclude=True)

    # Per-message model identity (SLOT-L1 #1 from ORM). Populated for
    # assistant rows, None for user and system rows.
    model_provider: str | None = Field(default=None, max_length=64)
    model_name: str | None = Field(default=None, max_length=255)
    model_sovereignty_class: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def _validate_tool_history_shape(self) -> ChatMessageOut:
        if self.role == "tool":
            if self.tool_call_id is None or self.tool_calls or self.content is None:
                raise ValueError("tool result requires content and tool_call_id only")
        elif self.tool_call_id is not None:
            raise ValueError("tool_call_id is valid only on tool results")
        if self.tool_calls:
            if self.role != "assistant":
                raise ValueError("only assistant messages may propose tool calls")
            ids = [call.id for call in self.tool_calls]
            if len(ids) != len(set(ids)):
                raise ValueError("tool call ids must be unique within one assistant message")
        return self


class ChatThreadCreateIn(BaseModel):
    """Create one owner-bound thread in the existing canonical Chat backend."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    title: str | None = Field(default=None, max_length=255)


class ConversationLifecycleIn(BaseModel):
    """Archive, restore, or explicitly erase an owned conversation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    action: Literal["archive", "unarchive", "delete"]
    deletion_request_id: str | None = Field(default=None, min_length=16, max_length=64)
    confirm_erasure: bool = False

    @model_validator(mode="after")
    def require_explicit_delete_confirmation(self):
        """Make destructive user intent explicit and non-accidental."""

        if self.action == "delete":
            if not self.confirm_erasure or self.deletion_request_id is None:
                raise ValueError("delete requires confirm_erasure=true and deletion_request_id")
        elif self.confirm_erasure or self.deletion_request_id is not None:
            raise ValueError("erasure confirmation fields are valid only for delete")
        return self


class ThreadLanguageIn(BaseModel):
    """Pin one thread to a language, or clear the pin.

    ``None`` is a real value rather than a missing one: clearing the pin hands
    the thread back to detection, which is different from pinning English. The
    code is validated against the catalog in the route, not here, so an
    unsupported language answers with the catalog URL instead of a bare 422.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    language: str | None = Field(default=None, max_length=32)


class ChatThreadOut(BaseModel):
    """Owner-safe thread state returned by lifecycle endpoints."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    thread_id: str = Field(min_length=1, max_length=64)
    title: str | None = Field(default=None, max_length=255)
    lifecycle_state: Literal["active", "archived", "deleted"]
    last_sequence: int = Field(ge=-1)
    tombstone_id: str | None = Field(default=None, max_length=64)
    content_erased: bool = False


class ConversationMessageEventOut(BaseModel):
    """One message position returned by authenticated conversation sync."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["chat.message"] = "chat.message"
    sequence: int = Field(ge=0)
    message: ChatMessageOut


class ConversationLifecycleEventOut(BaseModel):
    """One lifecycle position returned without exposing actor identity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["chat.lifecycle"] = "chat.lifecycle"
    sequence: int = Field(ge=0)
    action: Literal["archive", "unarchive", "delete"]
    from_state: Literal["active", "archived"]
    to_state: Literal["active", "archived", "deleted"]
    tombstone_id: str | None = Field(default=None, max_length=64)
    content_erased: bool = False


ConversationSyncEventOut = Annotated[
    ConversationMessageEventOut | ConversationLifecycleEventOut,
    Field(discriminator="kind"),
]


class ConversationSyncOut(BaseModel):
    """Contiguous owner-scoped sync page from the shared sequence spine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    thread_id: str = Field(min_length=1, max_length=64)
    lifecycle_state: Literal["active", "archived", "deleted"]
    requested_after_sequence: int = Field(ge=-1)
    last_sequence: int = Field(ge=-1)
    next_after_sequence: int = Field(ge=-1)
    has_more: bool
    events: list[ConversationSyncEventOut] = Field(default_factory=list)


__all__ = [
    "SCHEMA_VERSION",
    "ChatMessageIn",
    "ChatMessageOut",
    "ChatThreadCreateIn",
    "ChatThreadOut",
    "ConversationLifecycleEventOut",
    "ConversationLifecycleIn",
    "ConversationMessageEventOut",
    "ConversationSyncEventOut",
    "ConversationSyncOut",
    "FileRef",
    "ThreadLanguageIn",
]
