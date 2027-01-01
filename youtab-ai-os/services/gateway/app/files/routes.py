import logging
import json
import os
import re
import uuid
from datetime import datetime
from hashlib import sha256
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
from sqlalchemy.orm import Session
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.db.database import SessionLocal
from app.db.file_models import FileRecord
from app.files import attachment_ocr
from app.files.delimited_data import MAX_FILE_BYTES
from app.files.delimited_data import top_numeric_groups, readback_numeric_groups, parse_file_query_text
from app.files.reconciliation import AssetSnapshotQuery, analyze_asset_snapshot, ProjectBudgetQuery, analyze_project_budget, PaymentAllocationQuery, analyze_payment_allocation, SettlementQuery, analyze_settlement, PayablesQuery, analyze_payables, CostAllocationQuery, analyze_cost_allocation, ReceivablesQuery, analyze_receivables, AssetPolicyQuery, BudgetQuery, DatedFXQuery, InvoiceSubtotalQuery, LedgerQuery, LoanSourceQuery, PriceIndexQuery, ReconciliationQuery, analyze_asset_policy, analyze_budget, analyze_dated_fx, analyze_invoice_subtotal, analyze_ledger, analyze_loan, analyze_price_index, reconcile
from app.files.predictive_suite import EnterpriseAnalysisQuery, LabelledClassificationQuery, analyze_enterprise, analyze_labelled_classification
from app.files.reconciliation import PayrollReconciliationQuery, analyze_payroll_reconciliation
from app.files.prediction import LearnedPredictiveQuery, analyze_learned, PredictiveQuery, analyze as analyze_prediction
from app.auth.dependencies import get_current_user
from app.office.authorization import resolve_business_read_scope
from app.office.errors import WorkspaceAccessDeniedError

_log = logging.getLogger(__name__)

# Content types we are willing to serve INLINE (browser may render in place).
# Restricted to raster images: SVG/HTML/etc. can carry active content and must
# never be served inline from our origin (stored-XSS). Everything else is sent
# as an attachment (download), never rendered in place.
_INLINE_SAFE_IMAGE_TYPES = frozenset(
    {"image/png", "image/jpeg", "image/gif", "image/webp", "image/bmp"}
)

router = APIRouter(
    prefix="/v1/files",
    tags=["files"]
)

UPLOAD_ROOT = "/app/storage/uploads"

def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()

@router.post("/upload")
async def upload_file(
    workspace_mode: str = Form("ask"),
    uploaded_file: UploadFile = File(...),
    user=Depends(get_current_user),
    database: Session = Depends(db)
):
    file_id = str(uuid.uuid4())

    org_id = user["tenant_id"]
    user_id = user["user_id"]

    safe_mode = workspace_mode if workspace_mode in [
        "ask",
        "agents",
        "engineering"
    ] else "ask"

    folder = os.path.join(
        UPLOAD_ROOT,
        org_id,
        safe_mode
    )

    os.makedirs(folder, exist_ok=True)

    # SECURITY (path traversal): the client-supplied filename must never
    # steer the on-disk path. Take only the basename and allow-list its
    # characters, then derive the stored name from the server file_id.
    raw_name = os.path.basename(uploaded_file.filename or "")
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", raw_name).lstrip(".")
    stored_name = f"{file_id}_{safe_name}" if safe_name else file_id
    storage_path = os.path.join(folder, stored_name)
    # Defence in depth: refuse anything that resolves outside the folder.
    if (
        os.path.commonpath([os.path.realpath(folder), os.path.realpath(storage_path)])
        != os.path.realpath(folder)
    ):
        raise HTTPException(status_code=400, detail="invalid_filename")

    content = await uploaded_file.read(MAX_FILE_BYTES + 1) if workspace_mode == "work_local" else await uploaded_file.read()
    if workspace_mode == "work_local" and len(content) > MAX_FILE_BYTES:
        raise HTTPException(413, "work_file_too_large")

    with open(storage_path, "wb") as f:
        f.write(content)

    record = FileRecord(
        id=file_id,
        org_id=org_id,
        user_id=user_id,
        workspace_mode=safe_mode,
        filename=uploaded_file.filename,
        content_type=uploaded_file.content_type or "application/octet-stream",
        storage_path=storage_path,
        size_bytes=len(content),
        processed=False,
        approved_for_rag=False,
        created_at=datetime.utcnow()
    )

    database.add(record)
    database.commit()

    return {
        "success": True,
        "file_id": file_id,
        "workspace_mode": safe_mode,
        "filename": uploaded_file.filename,
        "size_bytes": len(content)
    }

@router.get("/work/read-workspaces")
def work_read_workspaces(user=Depends(get_current_user), database: Session = Depends(db)):
    from app.office.models import WorkspaceRecord, WorkspaceMembershipRecord
    member = WorkspaceMembershipRecord
    rows = database.query(WorkspaceRecord).join(member, member.workspace_id == WorkspaceRecord.id).filter(
        member.tenant_id == user["tenant_id"], WorkspaceRecord.tenant_id == user["tenant_id"],
        member.user_id == user["user_id"], member.state == "active", WorkspaceRecord.state == "active",
    ).order_by(WorkspaceRecord.id).limit(101)
    result = []
    for row in rows:
        try:
            _analysis_scope(database, user, row.id)
        except HTTPException as error:
            if error.status_code != 404:
                raise
            continue
        result.append({"id": row.id, "name": row.display_name})
    return result


@router.get("")
async def list_files(
    workspace_mode: str | None = None,
    user=Depends(get_current_user),
    database: Session = Depends(db)
):
    # A01 access control: only ever list the caller's OWN files. Scoped to
    # BOTH org_id == caller.tenant_id AND user_id == caller.user_id, mirroring
    # GET /v1/files/{file_id} and app/youtab_chat/attachments.py. Without this
    # the endpoint returned every tenant's file rows (cross-tenant disclosure).
    query = database.query(FileRecord).filter(
        FileRecord.org_id == user["tenant_id"],
        FileRecord.user_id == user["user_id"],
    )

    if workspace_mode:
        query = query.filter(
            FileRecord.workspace_mode == workspace_mode
        )

    rows = query.order_by(
        FileRecord.created_at.desc()
    ).all()

    return {
        "files": [
            {
                "id": r.id,
                "org_id": r.org_id,
                "user_id": r.user_id,
                "workspace_mode": r.workspace_mode,
                "filename": r.filename,
                "content_type": r.content_type,
                "size_bytes": r.size_bytes,
                "processed": r.processed,
                "approved_for_rag": r.approved_for_rag,
                "created_at": r.created_at.isoformat() if r.created_at else None
            }
            for r in rows
        ]
    }

def _owned_file(database: Session, *, file_id: str, user: dict) -> FileRecord:
    """Resolve a file only under its tenant and owner."""
    record = (
        database.query(FileRecord)
        .filter(
            FileRecord.id == file_id,
            FileRecord.org_id == user["tenant_id"],
            FileRecord.user_id == user["user_id"],
        )
        .populate_existing()
        .first()
    )
    if record is None or not os.path.exists(record.storage_path):
        raise HTTPException(status_code=404, detail="file_not_found")
    return record


def read_delimited_upload_version(
    database: Session, *, file_id: str, user: dict, expected_sha256: str,
    workspace_id: str | None = None,
) -> bytes:
    """Read an owned, bounded CSV/TSV snapshot for an already pinned operation."""
    record = _owned_file(database, file_id=file_id, user=user)
    if workspace_id is not None:
        _analysis_scope(database, user, workspace_id)
        if record.analysis_workspace_id != workspace_id or record.analysis_sha256 != expected_sha256:
            raise HTTPException(status_code=409, detail="file_workspace_binding_required")
    if os.path.splitext(record.filename)[1].lower() not in {".csv", ".tsv", ".json", ".xls", ".xlsx", ".pdf", ".sqlite", ".db", ".sql", ".docx", ".txt", ".png", ".jpg", ".jpeg", ".webp"}:
        raise HTTPException(status_code=422, detail="unsupported_delimited_file")
    if not 0 <= record.size_bytes <= MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="file_too_large")
    try:
        with open(record.storage_path, "rb") as handle:
            data = handle.read(MAX_FILE_BYTES + 1)
    except OSError:
        raise HTTPException(status_code=404, detail="file_not_found") from None
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="file_too_large")
    if len(data) != record.size_bytes or sha256(data).hexdigest() != expected_sha256:
        raise HTTPException(status_code=409, detail="file_version_mismatch")
    return data


def _analysis_scope(database, user, workspace_id):
    try:
        scope = resolve_business_read_scope(
            database, principal_user_id=user["user_id"], workspace_locator=workspace_id,
        )
    except WorkspaceAccessDeniedError:
        raise HTTPException(status_code=404, detail="workspace_not_found") from None
    if scope.tenant_id != user["tenant_id"]:
        raise HTTPException(status_code=404, detail="workspace_not_found")
    return scope


class FileProfileQuery(BaseModel):
    model_config=ConfigDict(extra="forbid",frozen=True)
    operation: Literal["dataset.profile"]
    data_format: Literal["delimited","json","xls","xlsx","sqlite","sql"]="delimited"
    delimiter: str=Field(default=",",pattern=r"^[,;\t|]$")
    sheet: str | None=Field(default=None,max_length=100)
    decimal_comma: bool=Field(default=False,strict=True)


class AllocationPolicySourceQuery(BaseModel):
    """Existing owned file declared as one organization/workspace policy source."""
    model_config=ConfigDict(extra="forbid",frozen=True)
    operation: Literal["allocation.policy-source"]
    data_format: Literal["delimited","json","xls","xlsx","sqlite","sql"] = "delimited"
    delimiter: str = Field(default=",",pattern=r"^[,;\t|]$")
    sheet: str | None = Field(default=None,max_length=100)


class AllocationPolicyBinding(BaseModel):
    model_config=ConfigDict(extra="forbid",frozen=True)
    file_id: str = Field(min_length=1,max_length=64)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    version: str = Field(pattern=r"^[a-f0-9]{64}$")
    policy_id: str = Field(min_length=1,max_length=100)
    as_of: str = Field(min_length=10,max_length=10)

    @field_validator("as_of")
    @classmethod
    def _date(cls,value):
        from datetime import date
        if date.fromisoformat(value).isoformat()!=value:raise ValueError("ISO policy date required")
        return value


class FileAnalysisJoin(BaseModel):
    """Pinned owned reference table; never a URL, SQL string or authority grant."""
    model_config=ConfigDict(extra="forbid",frozen=True)
    file_id: str = Field(min_length=1,max_length=64)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    version: str = Field(pattern=r"^[a-f0-9]{64}$")
    kind: Literal["inner","left"]
    cardinality: Literal["many_to_one","many_to_many"] = "many_to_one"
    policy: AllocationPolicyBinding | None = None
    measure_policy: Literal["repeat","allocate_equal","allocate_weighted"] | None = None
    right_row_id: str | None = Field(default=None,min_length=1,max_length=100)
    weight_column: str | None = Field(default=None,min_length=1,max_length=100)
    max_matches_per_row: int | None = Field(default=None,ge=1,le=32,strict=True)
    max_output_rows: int | None = Field(default=None,ge=1,le=50000,strict=True)
    left_on: str | tuple[str,...] = Field(min_length=1,max_length=100)
    right_on: str | tuple[str,...] = Field(min_length=1,max_length=100)
    output_column: str | None = Field(default=None,min_length=1,max_length=100)
    right_group: str = Field(min_length=1,max_length=100)
    unmatched_label: str | None = Field(default=None,min_length=1,max_length=100)
    delimiter: str = Field(default=",",pattern=r"^[,;\t|]$")
    data_format: Literal["delimited","json","xls","xlsx","sqlite","sql"] = "delimited"
    sheet: str | None = Field(default=None,max_length=100)

    @model_validator(mode="after")
    def _mode(self):
        if (self.policy is None and self.kind=="left" and (self.unmatched_label is None or not self.unmatched_label.strip())
                or self.kind=="inner" and self.unmatched_label is not None):
            raise ValueError("left join requires explicit unmatched label; inner does not")
        controls=(self.measure_policy,self.right_row_id,self.weight_column,self.max_matches_per_row,self.max_output_rows)
        if self.cardinality=="many_to_one" and any(value is not None for value in controls):
            raise ValueError("fanout fields require explicit many_to_many")
        if self.policy is not None:
            if self.cardinality!="many_to_many" or any(value is not None for value in (*controls,self.unmatched_label)) or self.policy.file_id==self.file_id:
                raise ValueError("source-bound policy forbids inline controls or same reference/policy source")
        if self.cardinality=="many_to_many" and self.policy is None:
            if self.measure_policy is None or self.right_row_id is None or self.max_matches_per_row is None or self.max_output_rows is None:
                raise ValueError("explicit fanout policy, row IDs and budgets required")
            if (self.measure_policy=="allocate_weighted")!=(self.weight_column is not None):
                raise ValueError("weight column required only for source weighted allocation")
        keys=[]
        for selector in (self.left_on,self.right_on):
            items=(selector,) if isinstance(selector,str) else selector
            if (not 1<=len(items)<=3 or any(not v.strip() or len(v)>100 for v in items)
                    or len(set(items))!=len(items)):
                raise ValueError("join keys require1to3distinct named columns")
            keys.append(items)
        if len(keys[0])!=len(keys[1]):raise ValueError("join key widths differ")
        from app.files.delimited_data import _ROW_WEIGHT
        if _ROW_WEIGHT in (*keys[0],*keys[1],self.output_column,self.right_group,self.right_row_id,self.weight_column):
            raise ValueError("reserved derived weight column")
        return self


class FileAnalysisPredicate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    column: str = Field(strict=True, min_length=1, max_length=100)
    op: Literal["eq", "ne", "gt", "gte", "lt", "lte", "in", "not_in", "contains", "is_null"]
    value_type: Literal["text", "number"] | None = None
    values: tuple[Annotated[str, Field(strict=True, max_length=100)], ...] = Field(
        default=(), max_length=16,
    )


class FileAnalysisQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    column: str | None = Field(default=None,min_length=1, max_length=100)
    row_expression: dict | None = None
    aggregate_expression: dict | None = None
    aggregate: Literal["sum", "avg", "min", "max", "count", "count_distinct", "expression"] = "sum"
    group_by: str = Field(min_length=1, max_length=100)
    top_n: int = Field(ge=1, le=100, strict=True)
    delimiter: str = Field(pattern=r"^[,;\t|]$")
    decimal_comma: bool = False
    data_format: Literal["delimited", "json", "xls", "xlsx", "pdf", "sqlite", "sql"] = "delimited"
    sheet: str | None = Field(default=None, max_length=100)
    where: tuple[str, str] | None = None
    where_op: Literal["eq","ne","gt","gte","lt","lte"] = "eq"
    predicates: tuple[FileAnalysisPredicate, ...] = Field(default=(), max_length=8)
    grain: Literal["month","year"] | None = None
    distinct_type: Literal["text","number"] = "text"
    join: FileAnalysisJoin | None = None
    joins: tuple[FileAnalysisJoin,...] = Field(default=(),max_length=4)
    date_range: tuple[str, str, str] | None = None

    @model_validator(mode="after")
    def _distinct(self):
        if sum(value is not None for value in (self.column,self.row_expression,self.aggregate_expression))!=1:
            raise ValueError("choose exactly one source column,row expression or aggregate expression")
        leaf_aggregates=None
        if (self.aggregate=="expression")!=(self.aggregate_expression is not None):raise ValueError("aggregate expression requires its explicit expression mode")
        if self.aggregate_expression is not None:
            from app.files.delimited_data import compile_aggregate_expression
            _,leaves,_=compile_aggregate_expression(self.aggregate_expression)
            leaf_aggregates=[function for function,_ in leaves]
        if self.row_expression is not None:
            from app.files.delimited_data import compile_row_expression
            compile_row_expression(self.row_expression)
            if self.aggregate=="count_distinct" and self.distinct_type!="number":raise ValueError("expression distinct values must be numeric")
        if self.aggregate!="count_distinct" and self.distinct_type!="text":
            raise ValueError("distinct type requires count_distinct")
        if self.join is not None and self.joins:raise ValueError("choose join or joins")
        from app.files.delimited_data import _join_measure_contract, _ROW_WEIGHT, validate_predicates
        if self.predicates and self.where_op != "eq":
            raise ValueError("where_op belongs to the legacy where filter")
        validate_predicates(
            tuple(item.model_dump() for item in self.predicates),
            where=self.where, data_format=self.data_format, join=self.join or self.joins,
        )
        if _ROW_WEIGHT in (self.column,self.group_by,self.where[0] if self.where else None,self.date_range[0] if self.date_range else None):
            raise ValueError("reserved derived weight column")
        pins=(self.join,) if self.join else self.joins
        if any(pin.policy is not None for pin in pins):
            if (self.aggregate not in {"sum","expression"} or leaf_aggregates is not None and any(function!="sum" for function in leaf_aggregates)
                    or any(pin.measure_policy=="repeat" for pin in pins)):
                raise ValueError("organization allocation policies require sum measures without repeat mixing")
        for aggregate in leaf_aggregates or (self.aggregate,):
            _join_measure_contract(None,[pin.model_dump() for pin in pins if pin.policy is None],aggregate)
        if self.join is not None and self.join.output_column not in {None,self.group_by}:
            raise ValueError("single join output must match group_by")
        if self.joins:
            aliases=[pin.output_column for pin in self.joins]
            if (any(alias is None or not alias.strip() for alias in aliases) or len(set(aliases))!=len(aliases)
                    or len({pin.file_id for pin in self.joins})!=len(self.joins)):
                raise ValueError("ordered joins require distinct reference files and explicit unique output columns")
        return self

    @field_validator("date_range")
    @classmethod
    def _date_range(cls, value):
        from app.files.delimited_data import validate_date_range
        validate_date_range(value)
        return value


class ExcelComparison(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    peer_file_id: str = Field(pattern=r"^[a-f0-9-]{36}$")
    peer_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    key: str = Field(min_length=1, max_length=100)
    peer_key: str = Field(min_length=1, max_length=100)
    peer_sheet: str = Field(min_length=1, max_length=100)
    peer_column: str = Field(min_length=1, max_length=100)


class FileScalarQuery(BaseModel):
    """One bounded whole-table calculation over an assigned file snapshot."""

    model_config = ConfigDict(extra="forbid")
    operation: Literal["dataset.scalar", "dataset.row_count"]
    aggregate: Literal["avg", "min", "max", "count_distinct", "stddev", "sum"] | None = None
    column: str | None = Field(default=None, strict=True, min_length=1, max_length=100)
    value_type: Literal["text", "number"] | None = None
    delimiter: str = Field(default=",", pattern=r"^[,;\t|]$")
    decimal_comma: bool = False
    data_format: Literal["delimited", "json", "sqlite", "sql", "xlsx", "xls", "pdf", "docx", "text", "image"] = "delimited"
    sheet: str | None = Field(default=None, max_length=100)
    predicates: tuple[FileAnalysisPredicate, ...] = Field(default=(), max_length=8)

    @model_validator(mode="after")
    def _scalar_contract(self):
        from app.files.delimited_data import validate_scalar_contract
        validate_scalar_contract(**self.model_dump(exclude={"comparison"}))
        if self.comparison and (self.data_format != "xlsx" or self.aggregate != "sum" or self.predicates
                                or self.comparison.key == self.column or self.comparison.peer_key == self.comparison.peer_column):
            raise ValueError("comparison requires two keyed Excel totals")
        return self

    comparison: ExcelComparison | None = None


class DocumentSearchQuery(BaseModel):
    """One exact source phrase, not arbitrary SQL/code or a generated answer."""
    model_config=ConfigDict(extra="forbid")
    operation: Literal["documents.search"]
    query: str = Field(min_length=1,max_length=256)
    top_n: int = Field(default=3,ge=1,le=20,strict=True)
    sheet: str | None = Field(default=None,max_length=100)
    delimiter: str = Field(default=",",pattern=r"^[,;\t|]$")



class PdfPaymentBatchQuery(BaseModel):
    """Read an explicit manifest of owned, hash-pinned PDF uploads."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    operation: Literal["finance.pdf-payments"]
    document_count: int = Field(strict=True, ge=1, le=50)


class FileWorkspaceAssignment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    workspace_id: str = Field(min_length=1, max_length=128)
    register_work_read: bool = Field(False, strict=True)
    work_question: str | None = Field(None, min_length=1, max_length=500)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    query: PayrollReconciliationQuery | LabelledClassificationQuery | FileProfileQuery | PdfPaymentBatchQuery | EnterpriseAnalysisQuery | AllocationPolicySourceQuery | DocumentSearchQuery | FileScalarQuery | FileAnalysisQuery | ReconciliationQuery | PredictiveQuery | LedgerQuery | LoanSourceQuery | PriceIndexQuery | BudgetQuery | DatedFXQuery | InvoiceSubtotalQuery | AssetPolicyQuery | ReceivablesQuery | CostAllocationQuery | PayablesQuery | SettlementQuery | PaymentAllocationQuery | ProjectBudgetQuery | AssetSnapshotQuery | LearnedPredictiveQuery | None = None

    @field_validator("query", mode="before")
    @classmethod
    def _parse_query_text(cls, value):
        return parse_file_query_text(value) if isinstance(value, str) else value


def _file_format(record):
    return {".json": "json", ".xls": "xls", ".xlsx": "xlsx", ".pdf": "pdf",
            ".sqlite": "sqlite", ".db": "sqlite", ".sql": "sql", ".docx":"docx",
            ".png":"image", ".jpg":"image", ".jpeg":"image", ".webp":"image", ".txt":"text"}.get(
        os.path.splitext(record.filename)[1].lower(), "delimited")


def _extraction_digest(artifact):
    return sha256(json.dumps(artifact,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def _file_analysis_version(record, workspace_id):
    return sha256(((record.analysis_sha256 or "")+workspace_id+(record.analysis_query or "")
                   +(record.analysis_extraction_sha256 or "")).encode()).hexdigest()


def _prepare_document_extraction(record, raw, *, require_parties=True):
    """Expensive private parsing occurs at owner admission, never inside a read tool."""
    import io
    from pypdf import PdfReader
    from app.core.settings import get_settings
    from app.files.content_extraction import _invoice_parties
    from app.files.mineru_client import extract_markdown, MineruExtractionError
    digest=sha256(raw).hexdigest()
    artifact=record.document_extraction
    if artifact and artifact.get("source_sha256")==digest:return artifact
    reader=PdfReader(io.BytesIO(raw))
    if reader.is_encrypted or len(reader.pages)>100:raise ValueError("unsupported PDF bounds")
    text="\n".join(page.extract_text() or "" for page in reader.pages)
    if len(text)>200000:raise ValueError("PDF text exceeds limit")
    if text.strip() and not require_parties:return None
    native=_invoice_parties(text,single_document=True)
    if text.strip() and native["status"] in {"identified_document_roles_only","non_transaction_document"}:return None
    settings=get_settings()
    if not settings.mineru_api_url.strip():return None
    receipt={}
    try:
        with attachment_ocr.document_capacity():
            markdown=extract_markdown(data=raw,filename=record.filename,api_url=settings.mineru_api_url,
                timeout_seconds=settings.mineru_timeout_seconds,max_chars=200000,receipt=receipt)
    except MineruExtractionError as error:
        # A failed/partial job is never saved as a successful extraction.
        raise HTTPException(status_code=503,detail=error.code) from None
    if receipt.get("status")!="completed":raise ValueError("document parse not completed")
    return {"source_sha256":digest,"markdown":markdown,"receipt":receipt,"contract":"owned-document-parse-v1"}


def _parse_analysis_query(data):
    if data.get("operation") == "finance.pdf-payments":
        return PdfPaymentBatchQuery.model_validate(data)
    if data.get("operation") in {"dataset.scalar", "dataset.row_count"}:
        return FileScalarQuery.model_validate(data)
    model = PayrollReconciliationQuery if data.get("operation")=="finance.payroll-reconciliation" else LabelledClassificationQuery if data.get("operation")=="finance.labelled-classification" else FileProfileQuery if data.get("operation")=="dataset.profile" else EnterpriseAnalysisQuery if data.get("operation") in {"organization.decisions","organization.process-gaps","organization.efficiency","organization.macro-scenario","organization.risk-review","organization.three-way-match","organization.customer-profit"} else AllocationPolicySourceQuery if data.get("operation")=="allocation.policy-source" else DocumentSearchQuery if data.get("operation")=="documents.search" else LearnedPredictiveQuery if data.get("operation") == "finance.predictive-model" else AssetSnapshotQuery if data.get("operation") == "finance.asset-snapshot" else ProjectBudgetQuery if data.get("operation") == "finance.project-budget" else PaymentAllocationQuery if data.get("operation") == "finance.unallocated-payments" else SettlementQuery if data.get("operation") == "finance.settlement" else PayablesQuery if data.get("operation") == "finance.payables" else CostAllocationQuery if data.get("operation") == "finance.allocate-cost" else ReceivablesQuery if data.get("operation") == "finance.receivables" else AssetPolicyQuery if data.get("operation") == "finance.asset-policy" else InvoiceSubtotalQuery if data.get("operation") in {"finance.invoice-subtotal","finance.invoice-tax"} else DatedFXQuery if data.get("operation") == "finance.dated-fx" else BudgetQuery if data.get("operation") == "finance.budget" else PriceIndexQuery if data.get("operation") == "finance.price-index" else LoanSourceQuery if data.get("operation") == "finance.loan" else LedgerQuery if data.get("operation") == "finance.ledger" else ReconciliationQuery if data.get("operation") == "finance.reconcile" else PredictiveQuery if data.get("operation") in {"finance.forecast", "finance.risk-review"} else FileAnalysisQuery
    return model.model_validate(data)


def _pinned_financial_source(database, record, query, user, workspace_id):
    """Reuse U10's peer-file authority checks for the same bounded reference reads."""
    invoice = isinstance(query,BudgetQuery) and query.mode == "revenue_variance"
    prefix = "invoice" if invoice else "ledger"
    file_id,expected_sha,expected_version = (getattr(query,prefix+suffix) for suffix in ("_file_id","_sha256","_version"))
    if file_id == record.id:
        raise HTTPException(status_code=422, detail="distinct_financial_sources_required")
    peer = _owned_file(database, file_id=file_id, user=user)
    version = _file_analysis_version(peer,workspace_id)
    if (peer.analysis_query is None or version != expected_version or peer.analysis_workspace_id!=workspace_id
            or peer.analysis_sha256!=expected_sha):
        raise HTTPException(status_code=409, detail="journal_query_version_mismatch")
    raw = read_delimited_upload_version(database, file_id=file_id, user=user,
                                        expected_sha256=expected_sha, workspace_id=workspace_id)
    if _file_analysis_version(peer,workspace_id)!=expected_version:
        raise HTTPException(status_code=409,detail="journal_query_version_changed")
    source_type = InvoiceSubtotalQuery if invoice else LedgerQuery
    ledger = source_type.model_validate_json(peer.analysis_query)
    if ledger.data_format != _file_format(peer):
        raise HTTPException(status_code=422, detail="file_format_mismatch")
    return raw,ledger


def _reference_month_end(month):
    import calendar
    from datetime import date
    value = date.fromisoformat(month)
    return date(value.year,value.month,calendar.monthrange(value.year,value.month)[1]).isoformat()


def _organization_policy_context(database,user,workspace_id):
    from app.office.authorization import resolve_business_policy_scope
    from app.office.models import WorkspaceRecord
    _analysis_scope(database,user,workspace_id)
    try:scope=resolve_business_policy_scope(database,principal_user_id=user["user_id"],workspace_locator=workspace_id)
    except WorkspaceAccessDeniedError:raise HTTPException(404,"organization_policy_not_available") from None
    workspace=database.get(WorkspaceRecord,workspace_id)
    if scope.tenant_id!=user["tenant_id"] or workspace is None or not workspace.organization_id:
        raise HTTPException(404,"organization_policy_not_available")
    return scope,workspace.organization_id


def _source_allocation_policy(database,user,workspace_id,main_id,reference_id,binding,*,readback):
    from app.files.delimited_data import allocation_policy_rows,allocation_policy_at
    if binding.file_id in {main_id,reference_id}:raise HTTPException(422,"distinct_allocation_policy_source_required")
    scope,organization_id=_organization_policy_context(database,user,workspace_id)
    source=_owned_file(database,file_id=binding.file_id,user=user)
    if (source.analysis_workspace_id!=workspace_id or source.analysis_sha256!=binding.sha256
            or _file_analysis_version(source,workspace_id)!=binding.version):
        raise HTTPException(409,"allocation_policy_source_version_mismatch")
    if source.analysis_query is None:raise HTTPException(409,"registered_allocation_policy_source_required")
    definition=AllocationPolicySourceQuery.model_validate_json(source.analysis_query)
    if definition.data_format!=_file_format(source):raise HTTPException(422,"allocation_policy_format_mismatch")
    raw=read_delimited_upload_version(database,file_id=source.id,user=user,expected_sha256=binding.sha256,workspace_id=workspace_id)
    if _file_analysis_version(source,workspace_id)!=binding.version:raise HTTPException(409,"allocation_policy_source_changed")
    rows=allocation_policy_rows(raw,organization_id=organization_id,workspace_id=workspace_id,**definition.model_dump(exclude={"operation"}))
    selected=allocation_policy_at(rows,binding.policy_id,binding.as_of,readback=readback)
    current,_=_organization_policy_context(database,user,workspace_id)
    if current!=scope:raise HTTPException(409,"organization_policy_authority_changed")
    return selected,dict(source_id="upload-"+source.id,source_sha256=binding.sha256,source_version=binding.version,
        policy_id=binding.policy_id,as_of=binding.as_of,organization_id=organization_id,workspace_id=workspace_id,
        effective_from=selected["effective_from"],effective_through=selected["effective_through"],
        policy_authorization_version=scope.authorization_version,source_scope="owner_registered_current_manage_policy_not_legal_attestation")


def _mapped_organization_snapshot(database,record,raw,query,user,workspace_id):
    """Owner-declared data mapping through existing pinned uploads only."""
    from app.files.delimited_data import _table_rows, _DIGITS, MAX_COLUMNS
    from app.files.predictive_suite import FRAME_COLUMNS, MAX_TOTAL_ROWS, MAX_SOURCE_BYTES
    from app.files.jalali import calendar_date
    def unique(pairs):
        value={}
        for key,item in pairs:
            if key in value:raise ValueError("duplicate source manifest field")
            value[key]=item
        return value
    def invalid(_):raise ValueError("nonfinite source manifest value")
    manifest=json.loads(raw,object_pairs_hook=unique,parse_constant=invalid)
    if (not isinstance(manifest,dict) or set(manifest)!={"version","as_of","source_kind","tables"}
            or type(manifest["version"]) is not int or manifest["version"]!=1 or manifest["as_of"]!=query.as_of
            or manifest["source_kind"]!="organization_export" or not isinstance(manifest["tables"],dict)
            or not 1<=len(manifest["tables"])<=16 or set(manifest["tables"])-set(FRAME_COLUMNS)):
        raise ValueError("explicit bounded organization mapping manifest required")
    numeric={"credit_limit","subtotal","tax","total","qty","unit_price","line_total","amount","list_price","cost","qty_on_hand","qty_reserved","reorder_point","debit","credit","hours","recession","real_output","year","value"}
    frame={};receipts=[];count=0;compiled_bytes=0
    for role,pin in sorted(manifest["tables"].items()):
        if (not isinstance(pin,dict) or set(pin)!={"file_id","sha256","version","columns"}
                or not isinstance(pin["file_id"],str) or not 1<=len(pin["file_id"])<=64 or pin["file_id"]==record.id
                or any(not isinstance(pin[field],str) or not re.fullmatch(r"[a-f0-9]{64}",pin[field]) for field in ("sha256","version"))
                or not isinstance(pin["columns"],dict)):
            raise ValueError("typed pinned organization source required")
        allowed=set(FRAME_COLUMNS[role])|{"observed_at","completed_at","started_at","converted_at"}
        if role=="order_line":allowed.add("unit_price")
        if role=="bill" or role=="opportunity" and getattr(query,"operation",None)=="organization.customer-profit":allowed.add("currency")
        if set(pin["columns"])-allowed or set(FRAME_COLUMNS[role])-set(pin["columns"]):raise ValueError("complete explicit canonical role mapping required")
        source=_owned_file(database,file_id=pin["file_id"],user=user)
        if (source.analysis_workspace_id!=workspace_id or source.analysis_sha256!=pin["sha256"]
                or _file_analysis_version(source,workspace_id)!=pin["version"] or source.analysis_query is None):
            raise HTTPException(409,"organization_mapping_source_version_mismatch")
        profile=FileProfileQuery.model_validate_json(source.analysis_query)
        if profile.data_format!=_file_format(source):raise ValueError("organization mapping format mismatch")
        source_raw=read_delimited_upload_version(database,file_id=source.id,user=user,expected_sha256=pin["sha256"],workspace_id=workspace_id)
        if _file_analysis_version(source,workspace_id)!=pin["version"]:raise HTTPException(409,"organization_mapping_source_changed")
        rows=_table_rows(source_raw,profile.delimiter,profile.data_format,profile.sheet);names=next(rows,[])
        if not names or len(names)>MAX_COLUMNS or len(set(names))!=len(names):raise ValueError("unambiguous organization source headers required")
        selectors={};used=set()
        for field,selector in pin["columns"].items():
            if selector is None:selectors[field]=None;continue
            spec={"column":selector} if isinstance(selector,str) else selector
            if (not isinstance(spec,dict) or "column" not in spec or set(spec)-{"column","calendar","value_map"}
                    or not isinstance(spec["column"],str) or spec["column"] not in names):raise ValueError("unknown organization mapped column")
            if "calendar" in spec and (not (field.endswith("_at") or field=="time") or not isinstance(spec["calendar"],str) or spec["calendar"] not in {"Jalali","Gregorian","Gregoriaans","جلالی","میلادی"}):
                raise ValueError("explicit calendar only for source date fields")
            if "value_map" in spec:
                values=spec["value_map"]
                if (field in numeric or field.endswith("_at") or field=="time" or not isinstance(values,dict) or not 1<=len(values)<=64
                        or any(not isinstance(key,str) or len(key)>256 or not (value is None or isinstance(value,(str,bool)))
                               or isinstance(value,str) and len(value)>256 or isinstance(value,bool) and field not in {"qualified","done","active"} for key,value in values.items())):
                    raise ValueError("bounded categorical/boolean source code mapping required")
            selectors[field]=spec;used.add(spec["column"])
        output=[]
        for cells in rows:
            count+=1
            if count>MAX_TOTAL_ROWS or len(cells)!=len(names) or any(not isinstance(value,str) or len(value)>256 for value in cells):raise ValueError("organization source row/cell budget exceeded")
            values=dict(zip(names,cells,strict=True));mapped={}
            for field,spec in selectors.items():
                if spec is None:mapped[field]=None;continue
                value=values[spec["column"]]
                if "value_map" in spec:
                    if value not in spec["value_map"]:raise ValueError("unmapped organization category;no inferred default")
                    value=spec["value_map"][value]
                elif not value.strip():value=None
                elif field in numeric:
                    value=value.strip().translate(_DIGITS)
                    if profile.decimal_comma:value=value.replace(",",".")
                if value is not None and "calendar" in spec:value=calendar_date(value,spec["calendar"])
                mapped[field]=value
            compiled_bytes+=len(json.dumps(mapped,ensure_ascii=False).encode())
            if compiled_bytes>MAX_SOURCE_BYTES-8192:raise ValueError("compiled organization snapshot byte budget exceeded")
            output.append(mapped)
        frame[role]=output
        receipts.append({"role":role,"file_id":source.id,"source_sha256":pin["sha256"],"source_version":pin["version"],
            "mapping_sha256":sha256(json.dumps(pin["columns"],sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
            "rows":len(output),"unused_source_column_count":len(set(names)-used),
            "unused_source_columns_sha256":sha256(json.dumps(sorted(set(names)-used),ensure_ascii=False).encode()).hexdigest(),
            "mapping_status":"OWNER_DECLARED_NOT_AUTOMATICALLY_INFERRED"})
    snapshot=json.dumps({"as_of":query.as_of,"source_kind":"organization_export","tables":frame},ensure_ascii=False).encode()
    if len(snapshot)>MAX_SOURCE_BYTES:raise ValueError("compiled organization snapshot exceeds byte budget")
    return snapshot,{"manifest_sha256":sha256(raw).hexdigest(),"compiled_snapshot_sha256":sha256(snapshot).hexdigest(),"sources":receipts}


def _financial_oversight_sources(database,record,query,user,workspace_id,mode,*,admission_only=False):
    """Fixed existing financial readers, not a model-directed executor/loop."""
    contracts={"reconciliation":ReconciliationQuery,"ledger":LedgerQuery,"receivables":ReceivablesQuery,
               "payables":PayablesQuery,"settlement":SettlementQuery,"payroll":PayrollReconciliationQuery,"forecast":PredictiveQuery}
    observations={};receipts={}
    for component,pin in sorted(query.financial_sources.items()):
        if pin.file_id==record.id:raise HTTPException(422,"distinct_financial_oversight_sources_required")
        source=_owned_file(database,file_id=pin.file_id,user=user)
        if (source.analysis_query is None or source.analysis_workspace_id!=workspace_id or source.analysis_sha256!=pin.sha256
                or _file_analysis_version(source,workspace_id)!=pin.version):raise HTTPException(409,"financial_oversight_source_version_mismatch")
        child=_parse_analysis_query(json.loads(source.analysis_query))
        if not isinstance(child,contracts[component]):raise HTTPException(422,"financial_oversight_source_contract_mismatch")
        if child.currency!=query.currency:raise HTTPException(422,"financial_oversight_currency_mismatch")
        scope={"currency":child.currency,"minor_units":child.minor_units}
        if isinstance(child,ReconciliationQuery):
            if (child.period_start,child.period_end)!=(query.financial_period_start,query.as_of):raise HTTPException(422,"financial_oversight_period_mismatch")
            scope.update(period_start=child.period_start,period_end=child.period_end,account=child.mapping.account_value,
                         peer_account=child.peer_mapping.account_value,max_details=child.max_details,basis="explicit_two_source_account_window")
        elif isinstance(child,LedgerQuery):
            if child.as_of!=query.as_of or child.period_start is not None and child.period_start!=query.financial_period_start:
                raise HTTPException(422,"financial_oversight_period_mismatch")
            scope.update(mode=child.mode,as_of=child.as_of,period_start=child.period_start,account=child.account_value,
                         income_category=child.income_category,expense_category=child.expense_category,
                         comparison_start=child.comparison_start,comparison_end=child.comparison_end,
                         basis="recorded_ledger_query_scope_not_whole_company_assurance")
            if child.mode not in {"trial_balance","financial_statements","financial_comparison","net_income"}:
                scope.update(scope_limited=True,scope_limit_reason="selected_ledger_account_or_category")
        elif isinstance(child,(ReceivablesQuery,PayablesQuery)):
            if child.as_of!=query.as_of or child.view!="ageing" or child.document_id is not None:
                raise HTTPException(422,"financial_oversight_ageing_scope_mismatch")
            scope.update(view=child.view,as_of=child.as_of,minimum_days=child.minimum_days,maximum_days=child.maximum_days,
                         age_basis=child.age_basis,basis="declared_ageing_window_not_financial_posting_period")
            if child.minimum_days not in (0,1) or child.maximum_days is not None or child.age_basis!="due_date":
                scope.update(scope_limited=True,scope_limit_reason="filtered_or_issue_date_ageing_not_full_due_date_view")
        elif isinstance(child,SettlementQuery):
            if child.as_of!=query.as_of or child.view!="control" or child.party_id is not None or child.document_id is not None or child.top_n is not None:
                raise HTTPException(422,"financial_oversight_control_scope_mismatch")
            scope.update(view=child.view,side=child.side,as_of=child.as_of,history_through=child.history_through,
                         control_account=child.control_account,basis=child.balance_policy)
        elif isinstance(child,PayrollReconciliationQuery):
            if (child.period_start,child.as_of)!=(query.financial_period_start,query.as_of):raise HTTPException(422,"financial_oversight_period_mismatch")
            scope.update(period_start=child.period_start,as_of=child.as_of,payroll_account=child.payroll_account,
                         expense_category=child.expense_category,basis=child.amount_basis)
        else:
            if child.operation!="finance.forecast" or child.as_of!=query.as_of:raise HTTPException(422,"financial_oversight_forecast_scope_mismatch")
            scope.update(history_start=child.period_start,as_of=child.as_of,horizon=child.horizon,cadence=child.cadence,
                         basis="conditional_native_forecast_not_verified_future")
        source_raw=read_delimited_upload_version(database,file_id=source.id,user=user,expected_sha256=pin.sha256,workspace_id=workspace_id)
        if _file_analysis_version(source,workspace_id)!=pin.version:raise HTTPException(409,"financial_oversight_source_changed")
        definition=child.model_dump();dependencies=[]
        for field,value in definition.items():
            if field.endswith("_file_id") and value is not None:
                prefix=field[:-8]
                dependencies.append({"file_id":value,"sha256":definition.get(prefix+"_sha256"),"version":definition.get(prefix+"_version"),"scope":"dependency_of_existing_component_not_independent_control"})
        if isinstance(child,LedgerQuery) and child.statement_controls:
            dependencies.extend({"file_id":pin.file_id,"sha256":pin.sha256,"version":pin.version,
                                 "scope":"statement_control_dependency_not_independent_control_count"} for pin in child.statement_controls.values())
        def recheck_dependencies():
            for dependency in dependencies:
                if dependency["file_id"] in {record.id,source.id}:raise HTTPException(422,"cyclic_financial_oversight_dependency")
                peer=_owned_file(database,file_id=dependency["file_id"],user=user)
                database.refresh(peer)
                if (peer.analysis_workspace_id!=workspace_id or peer.analysis_sha256!=dependency["sha256"]
                        or dependency["version"] is not None and _file_analysis_version(peer,workspace_id)!=dependency["version"]):
                    raise HTTPException(409,"financial_oversight_dependency_changed")
        recheck_dependencies()
        receipt={"source_id":"upload-"+source.id,"source_version":pin.version,"sha256":pin.sha256,
                 "operation":child.operation,"query_scope":scope,"dependency_sources":dependencies,
                 "query_sha256":sha256(source.analysis_query.encode()).hexdigest()}
        try:
            observation=_uploaded_observation(database,source,source_raw,child,user,workspace_id,mode,admission_only=admission_only)
        except (ValueError,ArithmeticError):
            # A readable but unusable data component is a coverage gap. Foreign
            # authority,changed source and other HTTP denials still abort.
            observation={"rows":[],"missing_fields":["source_analysis_refused"]}
        source=_owned_file(database,file_id=source.id,user=user)
        database.refresh(source)
        if (source.analysis_workspace_id!=workspace_id or source.analysis_sha256!=pin.sha256
                or _file_analysis_version(source,workspace_id)!=pin.version):raise HTTPException(409,"financial_oversight_source_changed")
        recheck_dependencies()
        observations[component]=observation;receipts[component]=receipt
    return observations,receipts


def _serialized_analysis_query(query):
    if query is None:return None
    if isinstance(query, FileScalarQuery) and query.comparison is None:
        return query.model_dump_json(exclude={"comparison"})
    if isinstance(query,EnterpriseAnalysisQuery) and query.review_mode=="financial_oversight":
        # Same typed defaults are restored by the canonical parser. Keep the
        # existing byte cap;do not enlarge it to accommodate source references.
        return query.model_dump_json(exclude_none=True,exclude_defaults=True)
    if isinstance(query,EnterpriseAnalysisQuery) and query.customer_profit is None:
        return query.model_dump_json(exclude={"customer_profit"})
    if isinstance(query, FileAnalysisQuery) and not query.predicates:
        return query.model_dump_json(exclude={"predicates"})
    return query.model_dump_json()


def _pdf_payment_batch(database, record, raw, query, user, workspace_id, *, readback):
    from decimal import Decimal
    from fractions import Fraction
    from app.files.content_extraction import pdf_payment_evidence

    manifest = json.loads(raw)
    if (not isinstance(manifest, dict) or set(manifest) != {"pdfs"}
            or not isinstance(manifest["pdfs"], list) or len(manifest["pdfs"]) != query.document_count):
        raise ValueError("payment manifest must list every PDF")
    documents = {}
    seen_bytes = set()
    pins = reversed(manifest["pdfs"]) if readback else manifest["pdfs"]
    number = Decimal if readback else Fraction
    total_bytes = 0
    for pin in pins:
        if (not isinstance(pin, dict) or set(pin) != {"file_id", "sha256"}
                or not isinstance(pin["file_id"], str) or not re.fullmatch(r"[a-f0-9-]{36}", pin["file_id"])
                or not isinstance(pin["sha256"], str) or not re.fullmatch(r"[a-f0-9]{64}", pin["sha256"])
                or pin["file_id"] in documents or pin["file_id"] == record.id):
            raise ValueError("invalid or repeated PDF binding")
        source = _owned_file(database, file_id=pin["file_id"], user=user)
        if _file_format(source) != "pdf":
            raise ValueError("manifest lists a non-PDF source")
        total_bytes += source.size_bytes
        if total_bytes > 35 * 1024 * 1024:
            raise ValueError("payment PDF batch exceeds byte limit")
        data = read_delimited_upload_version(
            database, file_id=source.id, user=user, expected_sha256=pin["sha256"], workspace_id=workspace_id)
        evidence = pdf_payment_evidence(data)
        documents[source.id] = (pin["sha256"], source.filename, evidence)

    rows = []
    summaries = {}
    groups = {}
    for file_id, (digest, filename, evidence) in sorted(documents.items(), key=lambda entry: (entry[1][1], entry[0])):
        status = evidence["status"]
        if digest in seen_bytes:
            status = "duplicate_pdf_bytes"
        seen_bytes.add(digest)
        row = {"kind": "document", "file_id": file_id, "file": filename, "source_sha256": digest, "status": status}
        if status in {"paid_receipt", "paid_first_installment", "refund_issued"}:
            currency = evidence["currency"]
            row.update(currency=currency, amount=evidence["amount"], issuer=evidence["issuer"],
                       evidence_line=evidence["evidence_line"], tax_status=evidence["tax_status"])
            group = summaries.setdefault(currency, {"paid": number(0), "refund_issued": number(0),
                                                     "tax": number(0), "tax_source_count": 0, "paid_count": 0})
            amount = number(evidence["amount"])
            if status == "refund_issued":
                group["refund_issued"] += amount
            else:
                group["paid"] += amount
                group["paid_count"] += 1
                row["tax"] = evidence["tax"]
                if evidence["tax"] is not None:
                    group["tax"] += number(evidence["tax"])
                    group["tax_source_count"] += 1
                if evidence["issuer"]:
                    key = (currency, evidence["issuer"])
                    groups[key] = groups.get(key, number(0)) + amount
        rows.append(row)
    money = [{"kind": "currency_summary", "currency": currency, "documented_gross_payment": str(Fraction(s["paid"])),
              "documented_supplier_tax_in_payments": str(Fraction(s["tax"])) if s["tax_source_count"] else None,
              "refund_issued_separately": str(Fraction(s["refund_issued"])), "paid_count": s["paid_count"],
              "payment_tax_not_quantified_count": s["paid_count"] - s["tax_source_count"]}
             for currency, s in sorted(summaries.items())]
    rank = [{"kind": "payee_rank", "currency": currency, "issuer": issuer, "documented_payment": str(Fraction(amount))}
            for (currency, issuer), amount in sorted(groups.items(), key=lambda item: (item[0][0], -item[1], item[0][1]))]
    status_counts = {}
    for row in rows:
        status_counts[row["status"]] = status_counts.get(row["status"], 0) + 1
    result = [{"kind": "pdf_payment_batch", "operation": query.operation, "document_count": len(rows),
               "status_counts": json.dumps(status_counts, sort_keys=True),
               "basis": "documented_receipts_not_bank_settlement;currency_separated;refund_issued_not_bank_credit",
               "coverage": "partial_when_document_or_payment_or_tax_evidence_unavailable"}, *money, *rank, *rows]
    return {"rows": result, "missing_fields": sorted({key for row in result for key, value in row.items() if value is None})}


def _uploaded_observation(database, record, raw, query, user, workspace_id, mode, *, statement_journal_query=None, prepared_extraction=None, admission_only=False):
    if isinstance(query, PdfPaymentBatchQuery):
        if _file_format(record) != "json":
            raise ValueError("payment manifest must be JSON")
        return _pdf_payment_batch(database, record, raw, query, user, workspace_id, readback=mode == "readback")
    if isinstance(query, FileScalarQuery):
        from app.files.delimited_data import readback_table_scalar, table_scalar
        if query.data_format != _file_format(record):
            raise HTTPException(422, "file_format_mismatch")
        calculate = table_scalar if mode == "primary" else readback_table_scalar
        params = query.model_dump(exclude={"comparison"})
        if query.comparison:
            from app.files.delimited_data import compare_excel_totals
            pin = query.comparison
            peer = _owned_file(database, file_id=pin.peer_file_id, user=user)
            if peer.id == record.id or _file_format(peer) != "xlsx":
                raise HTTPException(422, "distinct_excel_sources_required")
            other = read_delimited_upload_version(database, file_id=peer.id, user=user,
                expected_sha256=pin.peer_sha256, workspace_id=workspace_id)
            return compare_excel_totals(raw, other, params, pin, readback=mode == "readback")
        return calculate(raw, **params)
    if isinstance(query,FileProfileQuery):
        from app.files.delimited_data import profile_uploaded_table
        if query.data_format!=_file_format(record):raise HTTPException(422,"file_format_mismatch")
        return profile_uploaded_table(raw,**query.model_dump(exclude={"operation"}))
    if isinstance(query,AllocationPolicySourceQuery):
        from app.files.delimited_data import allocation_policy_rows
        _,organization_id=_organization_policy_context(database,user,workspace_id)
        if query.data_format!=_file_format(record):raise HTTPException(422,"allocation_policy_format_mismatch")
        return {"rows":allocation_policy_rows(raw,organization_id=organization_id,workspace_id=workspace_id,**query.model_dump(exclude={"operation"})),"missing_fields":[]}
    if isinstance(query,DocumentSearchQuery):
        from app.rag.ingest import organization_source_text
        if not admission_only and not record.approved_for_rag:
            raise HTTPException(409,"source_rag_approval_required")
        # Primary and oracle both reopen the independently authorized original.
        # Vector discovery happens in the canonical Gateway tool loop, never
        # as a hidden write/credential on these read-only source processes.
        text=organization_source_text(record,raw,expected_sha256=sha256(raw).hexdigest() if admission_only else None,
            query_options=query.model_dump(),artifact_override=prepared_extraction if admission_only else None)
        if mode=="readback":
            positions=[];offset=0
            while len(positions)<query.top_n:
                start=text.find(query.query,offset)
                if start<0:break
                positions.append((start,start+len(query.query)));offset=start+len(query.query)
        else:
            positions=[(m.start(),m.end()) for m in re.finditer(re.escape(query.query),text)][:query.top_n]
        if not positions:raise HTTPException(404,"document_phrase_not_found")
        return {"rows":[{"file_id":record.id,"source_sha256":sha256(raw).hexdigest(),
            "text_sha256":sha256(text.encode()).hexdigest(),"match_start":a,"match_end":b,
            "text":text[max(0,a-80):min(len(text),b+80)],"text_basis":"canonical_native_or_pinned_parse"}
            for a,b in positions],"missing_fields":[]}
    if statement_journal_query is not None and (not isinstance(query,SettlementQuery) or query.view!="control"):
        raise HTTPException(status_code=422,detail="statement_control_scope_mismatch")
    if isinstance(query,LedgerQuery) and query.mode in {"financial_statements","financial_comparison"}:
        if query.data_format!=_file_format(record):
            raise HTTPException(status_code=422,detail="file_format_mismatch")
        observations={}
        for side,pin in query.statement_controls.items():
            if pin.file_id==record.id:
                raise HTTPException(status_code=422,detail="distinct_financial_sources_required")
            peer=_owned_file(database,file_id=pin.file_id,user=user)
            version=sha256(((peer.analysis_sha256 or "")+workspace_id+(peer.analysis_query or "")).encode()).hexdigest()
            if peer.analysis_query is None or version!=pin.version:
                raise HTTPException(status_code=409,detail="statement_control_query_version_mismatch")
            control_raw=read_delimited_upload_version(database,file_id=pin.file_id,user=user,expected_sha256=pin.sha256,workspace_id=workspace_id)
            control_query=SettlementQuery.model_validate_json(peer.analysis_query)
            if (control_query.view!="control" or control_query.side!=side or control_query.as_of!=query.as_of
                    or control_query.currency!=query.currency or control_query.minor_units!=query.minor_units
                    or control_query.ledger_sha256!=sha256(raw).hexdigest() or control_query.ledger_file_id==record.id):
                raise HTTPException(status_code=422,detail="statement_control_scope_or_journal_mismatch")
            observations[side]=_uploaded_observation(database,peer,control_raw,control_query,user,workspace_id,mode,statement_journal_query=query)
        return analyze_ledger(raw,query,readback=mode=="readback",control_observations=observations)
    if isinstance(query,LabelledClassificationQuery):
        if query.data_format!=_file_format(record):raise HTTPException(422,"file_format_mismatch")
        return analyze_labelled_classification(raw,query,readback=mode=="readback")
    if isinstance(query,PayrollReconciliationQuery):
        if query.data_format!=_file_format(record):raise HTTPException(422,"file_format_mismatch")
        ledger_raw,ledger_query=_pinned_financial_source(database,record,query,user,workspace_id)
        if (ledger_query.mode!="expense_account_total" or ledger_query.account_value!=query.payroll_account
                or ledger_query.expense_category!=query.expense_category or ledger_query.period_start!=query.period_start
                or ledger_query.as_of!=query.as_of or ledger_query.currency!=query.currency
                or ledger_query.minor_units!=query.minor_units):
            raise HTTPException(422,"payroll_ledger_contract_mismatch")
        ledger_observation=analyze_ledger(ledger_raw,ledger_query,readback=mode=="readback")
        return analyze_payroll_reconciliation(raw,query,readback=mode=="readback",ledger_observation=ledger_observation)
    if isinstance(query,(EnterpriseAnalysisQuery,LearnedPredictiveQuery)):
        if _file_format(record)!="json":raise HTTPException(status_code=422,detail="file_format_mismatch")
        receipt=None
        if query.source_mode=="mapped_sources_manifest":raw,receipt=_mapped_organization_snapshot(database,record,raw,query,user,workspace_id)
        if isinstance(query,EnterpriseAnalysisQuery):
            financial={}
            if query.review_mode=="financial_oversight":
                observations,receipts=_financial_oversight_sources(database,record,query,user,workspace_id,mode,admission_only=admission_only)
                financial={"financial_observations":observations,"financial_receipts":receipts}
            observation=analyze_enterprise(raw,query,readback=mode=="readback",**financial)
        else:observation=analyze_learned(raw,query,readback=mode=="readback")
        if receipt is not None:
            observation["rows"][0]["organization_source_mapping_receipt"]=json.dumps(receipt,sort_keys=True,separators=(",",":"))
        return observation
    if isinstance(query,AssetSnapshotQuery):
        if query.data_format!=_file_format(record):raise HTTPException(status_code=422,detail="file_format_mismatch")
        return analyze_asset_snapshot(raw,query,readback=mode=="readback")
    if isinstance(query,ProjectBudgetQuery):
        if query.data_format != _file_format(record):
            raise HTTPException(status_code=422,detail="file_format_mismatch")
        return analyze_project_budget(raw,query,readback=mode == "readback")
    if isinstance(query,PaymentAllocationQuery):
        if query.allocation_file_id == record.id:
            raise HTTPException(status_code=422,detail="distinct_financial_sources_required")
        peer = _owned_file(database,file_id=query.allocation_file_id,user=user)
        version = sha256(((peer.analysis_sha256 or "")+workspace_id+(peer.analysis_query or "")).encode()).hexdigest()
        if version != query.allocation_version:
            raise HTTPException(status_code=409,detail="allocation_query_version_mismatch")
        allocation_raw = read_delimited_upload_version(database,file_id=query.allocation_file_id,user=user,
            expected_sha256=query.allocation_sha256,workspace_id=workspace_id)
        if query.data_format != _file_format(record) or query.allocation_data_format != _file_format(peer):
            raise HTTPException(status_code=422,detail="file_format_mismatch")
        return analyze_payment_allocation(raw,allocation_raw,query,readback=mode == "readback")
    if isinstance(query,SettlementQuery):
        if query.settlement_file_id == record.id:
            raise HTTPException(status_code=422,detail="distinct_financial_sources_required")
        peer = _owned_file(database,file_id=query.settlement_file_id,user=user)
        version = sha256(((peer.analysis_sha256 or "")+workspace_id+(peer.analysis_query or "")).encode()).hexdigest()
        if version != query.settlement_version:
            raise HTTPException(status_code=409,detail="settlement_query_version_mismatch")
        settlement_raw = read_delimited_upload_version(database,file_id=query.settlement_file_id,user=user,
            expected_sha256=query.settlement_sha256,workspace_id=workspace_id)
        if query.data_format != _file_format(record) or query.settlement_data_format != _file_format(peer):
            raise HTTPException(status_code=422,detail="file_format_mismatch")
        ledger_observation = None
        if query.view == "control":
            if query.ledger_file_id == query.settlement_file_id:
                raise HTTPException(status_code=422,detail="distinct_financial_sources_required")
            ledger_raw,ledger_query = _pinned_financial_source(database,record,query,user,workspace_id)
            if (ledger_query.mode!="account_balance" or ledger_query.account_value!=query.control_account
                    or ledger_query.as_of!=query.as_of or ledger_query.currency!=query.currency or ledger_query.minor_units!=query.minor_units):
                raise HTTPException(status_code=422,detail="control_account_scope_mismatch")
            if statement_journal_query is not None:
                expected=statement_journal_query
                if (ledger_query.mapping!=expected.mapping or ledger_query.amount_format!=expected.amount_format
                        or ledger_query.delimiter!=expected.delimiter or ledger_query.data_format!=expected.data_format or ledger_query.sheet!=expected.sheet):
                    raise HTTPException(status_code=422,detail="statement_control_journal_interpretation_mismatch")
            ledger_observation = analyze_ledger(ledger_raw,ledger_query,readback=mode == "readback")
        return analyze_settlement(raw,settlement_raw,query,readback=mode == "readback",ledger_observation=ledger_observation)
    if isinstance(query,PayablesQuery):
        if query.data_format != _file_format(record):
            raise HTTPException(status_code=422,detail="file_format_mismatch")
        return analyze_payables(raw,query,readback=mode == "readback")
    if isinstance(query,CostAllocationQuery):
        if query.data_format != _file_format(record):
            raise HTTPException(status_code=422,detail="file_format_mismatch")
        peer_raw,peer_query = _pinned_financial_source(database,record,query,user,workspace_id)
        if (peer_query.mode!="expense_account_total" or peer_query.account_value!=query.pool_account
                or peer_query.expense_category!=query.expense_category or peer_query.period_start!=query.period_start
                or peer_query.as_of!=query.as_of or peer_query.currency!=query.currency or peer_query.minor_units!=query.minor_units):
            raise HTTPException(status_code=422,detail="cost_pool_scope_mismatch")
        peer_observation = analyze_ledger(peer_raw,peer_query,readback=mode == "readback")
        return analyze_cost_allocation(raw,query,readback=mode == "readback",ledger_observation=peer_observation)
    if isinstance(query,ReceivablesQuery):
        if query.allocation_file_id == record.id:
            raise HTTPException(status_code=422,detail="distinct_financial_sources_required")
        peer = _owned_file(database,file_id=query.allocation_file_id,user=user)
        version = sha256(((peer.analysis_sha256 or "")+workspace_id+(peer.analysis_query or "")).encode()).hexdigest()
        if version != query.allocation_version:
            raise HTTPException(status_code=409,detail="allocation_query_version_mismatch")
        allocation_raw = read_delimited_upload_version(database,file_id=query.allocation_file_id,user=user,
            expected_sha256=query.allocation_sha256,workspace_id=workspace_id)
        if query.data_format != _file_format(record) or query.allocation_data_format != _file_format(peer):
            raise HTTPException(status_code=422,detail="file_format_mismatch")
        return analyze_receivables(raw,allocation_raw,query,readback=mode == "readback")
    if isinstance(query,AssetPolicyQuery):
        if query.policy_file_id == record.id:
            raise HTTPException(status_code=422,detail="distinct_financial_sources_required")
        peer = _owned_file(database,file_id=query.policy_file_id,user=user)
        version = sha256(((peer.analysis_sha256 or "")+workspace_id+(peer.analysis_query or "")).encode()).hexdigest()
        if version != query.policy_version:
            raise HTTPException(status_code=409,detail="policy_query_version_mismatch")
        policy_raw = read_delimited_upload_version(database,file_id=query.policy_file_id,user=user,
            expected_sha256=query.policy_sha256,workspace_id=workspace_id)
        if query.data_format != _file_format(record) or query.policy_data_format != _file_format(peer):
            raise HTTPException(status_code=422,detail="file_format_mismatch")
        return analyze_asset_policy(raw,policy_raw,query,readback=mode == "readback")
    if isinstance(query,InvoiceSubtotalQuery):
        if query.data_format != _file_format(record):
            raise HTTPException(status_code=422,detail="file_format_mismatch")
        return analyze_invoice_subtotal(raw,query,readback=mode == "readback")
    if isinstance(query, (DatedFXQuery,BudgetQuery)):
        if query.data_format != _file_format(record):
            raise HTTPException(status_code=422, detail="file_format_mismatch")
        ledger_observation = None
        if query.ledger_file_id is not None or isinstance(query,BudgetQuery) and query.invoice_file_id is not None:
            peer_raw,peer_query = _pinned_financial_source(database,record,query,user,workspace_id)
            if isinstance(query,DatedFXQuery):
                valid = (peer_query.mode == "account_balance" and peer_query.as_of == query.as_of
                         and peer_query.currency == query.base_currency)
            elif query.mode == "revenue_variance":
                valid = (isinstance(peer_query,InvoiceSubtotalQuery) and peer_query.operation == "finance.invoice-subtotal"
                         and peer_query.record_id is None and peer_query.month == query.month
                         and peer_query.period_bounds() == query.period_bounds()
                         and peer_query.currency == query.currency and peer_query.minor_units == query.minor_units)
            else:
                valid = (peer_query.mode == "expense_total" and peer_query.period_start == query.month
                         and peer_query.as_of == query.period_bounds()[1].isoformat()
                         and peer_query.currency == query.currency and peer_query.minor_units == query.minor_units)
            if not valid:
                raise HTTPException(status_code=422, detail="journal_reference_scope_mismatch")
            actual_reader = analyze_invoice_subtotal if isinstance(peer_query,InvoiceSubtotalQuery) else analyze_ledger
            ledger_observation = actual_reader(peer_raw,peer_query,readback=mode == "readback")
        analyze = analyze_dated_fx if isinstance(query,DatedFXQuery) else analyze_budget
        return analyze(raw,query,readback=mode == "readback",ledger_observation=ledger_observation)
    if isinstance(query, PriceIndexQuery):
        if query.data_format != _file_format(record):
            raise HTTPException(status_code=422, detail="file_format_mismatch")
        ledger_observation = None
        if query.mode == "real_net_income":
            peer_raw,peer_query = _pinned_financial_source(database,record,query,user,workspace_id)
            if (peer_query.mode != "net_income" or peer_query.period_start != query.from_month
                    or peer_query.as_of != _reference_month_end(query.from_month)):
                raise HTTPException(status_code=422, detail="journal_income_period_contract_mismatch")
            ledger_observation = analyze_ledger(peer_raw, peer_query, readback=mode == "readback")
        return analyze_price_index(raw, query, readback=mode == "readback", ledger_observation=ledger_observation)
    if isinstance(query, LoanSourceQuery):
        if query.data_format != _file_format(record):
            raise HTTPException(status_code=422, detail="file_format_mismatch")
        return analyze_loan(raw, query, readback=mode == "readback")
    if isinstance(query, LedgerQuery):
        if query.data_format != _file_format(record):
            raise HTTPException(status_code=422, detail="file_format_mismatch")
        return analyze_ledger(raw, query, readback=mode == "readback")
    if isinstance(query, PredictiveQuery):
        if query.mapping.data_format != _file_format(record):
            raise HTTPException(status_code=422, detail="file_format_mismatch")
        return analyze_prediction(raw, query, readback=mode == "readback")
    if isinstance(query, ReconciliationQuery):
        if query.peer_file_id == record.id:
            raise HTTPException(status_code=422, detail="distinct_financial_sources_required")
        peer = _owned_file(database, file_id=query.peer_file_id, user=user)
        if query.mapping.data_format != _file_format(record) or query.peer_mapping.data_format != _file_format(peer):
            raise HTTPException(status_code=422, detail="file_format_mismatch")
        peer_raw = read_delimited_upload_version(
            database, file_id=query.peer_file_id, user=user,
            expected_sha256=query.peer_sha256, workspace_id=workspace_id,
        )
        return reconcile(raw, peer_raw, query, readback=mode == "readback")
    if query.data_format != _file_format(record):
        raise HTTPException(status_code=422, detail="file_format_mismatch")
    parameters=query.model_dump()
    if query.data_format=="pdf" and query.sheet=="document_parties" and (prepared_extraction or record.analysis_extraction_sha256):
        from app.files.content_extraction import document_party_rows
        artifact=prepared_extraction or record.document_extraction
        if (not artifact or artifact.get("source_sha256")!=sha256(raw).hexdigest()
                or not prepared_extraction and _extraction_digest(artifact)!=record.analysis_extraction_sha256):
            raise HTTPException(status_code=409,detail="document_extraction_version_mismatch")
        receipt=artifact.get("receipt",{})
        if receipt.get("status")!="completed" or sha256(artifact["markdown"].encode()).hexdigest()!=receipt.get("markdown_sha256"):
            raise HTTPException(status_code=409,detail="document_extraction_integrity_mismatch")
        table=document_party_rows(artifact["markdown"],markdown=True,provenance={
            "source_sha256":artifact["source_sha256"],"artifact_sha256":_extraction_digest(artifact),
            "extractor":receipt.get("extractor"),"parser_version":receipt.get("parser_version"),"tier":receipt.get("tier")})
        raw=json.dumps([dict(zip(table[0],row,strict=True)) for row in table[1:]],ensure_ascii=False).encode()
        parameters.update(data_format="json",sheet=None)
    pins=(query.join,) if query.join is not None else query.joins
    peer_raws=[]
    for pin in pins:
        if pin.file_id==record.id:raise HTTPException(422,"distinct_join_sources_required")
        peer=_owned_file(database,file_id=pin.file_id,user=user)
        if (peer.analysis_workspace_id!=workspace_id or peer.analysis_sha256!=pin.sha256
                or _file_analysis_version(peer,workspace_id)!=pin.version):
            raise HTTPException(409,"join_source_version_or_workspace_mismatch")
        if pin.data_format!=_file_format(peer):raise HTTPException(422,"join_source_format_mismatch")
        peer_raws.append(read_delimited_upload_version(database,file_id=pin.file_id,user=user,
            expected_sha256=pin.sha256,workspace_id=workspace_id))
        # The byte read refreshes the owned row; recheck the complete query pin.
        if _file_analysis_version(peer,workspace_id)!=pin.version:
            raise HTTPException(409,"join_source_version_changed")
    if query.join is not None:parameters["peer_raw"]=peer_raws[0]
    elif query.joins:parameters["peer_raws"]=peer_raws
    policy_receipts=[];resolved=[]
    for stage,pin in enumerate(pins,1):
        concrete=pin.model_dump()
        if pin.policy is not None:
            policy,receipt=_source_allocation_policy(database,user,workspace_id,record.id,pin.file_id,pin.policy,readback=mode=="readback")
            if policy["join_kind"]!=pin.kind:raise HTTPException(422,"allocation_policy_join_kind_mismatch")
            concrete.update(measure_policy=policy["measure_policy"],right_row_id=policy["right_row_id"],
                weight_column=policy["weight_column"] or None,unmatched_label=policy["unmatched_label"] or None,
                max_matches_per_row=int(policy["max_matches_per_row"]),max_output_rows=int(policy["max_output_rows"]))
            policy_receipts.append({"stage":stage,**receipt})
        resolved.append(concrete)
    if query.join is not None:parameters["join"]=resolved[0]
    elif query.joins:parameters["joins"]=resolved
    expansion_receipts=[]
    parameters["join_receipts"]=expansion_receipts
    rows = (top_numeric_groups if mode == "primary" else readback_numeric_groups)(raw, **parameters)
    metric = {"sum": "total", "avg": "average", "min": "minimum", "max": "maximum", "count": "count", "count_distinct":"distinct_count","expression":"value"}[query.aggregate]
    observation = {"rows": [{"group": group, metric: str(total)} for group, total in rows], "missing_fields": []}
    if query.row_expression is not None:
        expression_sha=sha256(json.dumps(query.row_expression,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        for row in observation["rows"]:
            row.update(row_expression_sha256=expression_sha,numeric_basis="exact_rational_expression;independent_integer_pair_readback")
    if query.aggregate_expression is not None:
        expression_sha=sha256(json.dumps(query.aggregate_expression,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        for row in observation["rows"]:
            row.update(aggregate_expression_sha256=expression_sha,numeric_basis="exact_group_aggregate_composition;independent_integer_pair_readback")
    if query.join is not None:
        for row in observation["rows"]:
            row.update(join_source_id="upload-"+query.join.file_id,join_source_version=query.join.version,
                join_source_sha256=query.join.sha256)
    elif query.joins:
        for row in observation["rows"]:
            for i,pin in enumerate(query.joins,1):
                row.update({f"join_source_{i}_id":"upload-"+pin.file_id,
                    f"join_source_{i}_version":pin.version,f"join_source_{i}_sha256":pin.sha256})
    if expansion_receipts:
        receipt=json.dumps(expansion_receipts,sort_keys=True,separators=(",",":"))
        repeated=any(r["measure_policy"]=="repeat" for r in expansion_receipts)
        basis=("expression_of_expanded_pairs_not_base_total" if repeated else "expression_of_allocated_source_sums") if query.aggregate_expression is not None else ("expanded_pairs_not_base_total" if repeated else "allocated_source_amount")
        for row in observation["rows"]:
            row.update(join_expansion_receipt=receipt,measure_basis=basis)
    if policy_receipts:
        policy_proof=json.dumps(policy_receipts,sort_keys=True,separators=(",",":"))
        for row in observation["rows"]:row["organization_allocation_policy_receipt"]=policy_proof
    return observation


@router.put("/{file_id}/analysis-workspace")
async def assign_analysis_workspace(
    file_id: str, body: FileWorkspaceAssignment,
    user=Depends(get_current_user), database: Session = Depends(db),
):
    record = _owned_file(database, file_id=file_id, user=user)
    _analysis_scope(database, user, body.workspace_id)
    previous=json.loads(record.analysis_query) if record.analysis_query else {}
    if isinstance(body.query,AllocationPolicySourceQuery) or previous.get("operation")=="allocation.policy-source":
        _organization_policy_context(database,user,body.workspace_id)
    raw = read_delimited_upload_version(
        database, file_id=file_id, user=user, expected_sha256=body.sha256,
    )
    if body.work_question is not None:
        if not body.register_work_read or body.query is not None:
            raise HTTPException(422, "ambiguous_work_question")
        from app.files.delimited_data import resolve_work_question
        from app.files.work_intent import bind_proposal, evidence, split_reference
        from app.inference.simorgh_translation import translate_file_question
        from app.auth.dependencies import require_active_account_session
        fmt = _file_format(record)
        try:
            try:
                resolved = await run_in_threadpool(resolve_work_question, raw, fmt, record.filename, body.work_question)
            except ValueError as initial:
                if fmt not in {"xlsx", "xls", "delimited", "json", "sqlite", "sql"} or str(initial) not in {
                    "file question requires clarification", "work_select_sheet_and_unique_column"
                }:
                    raise
                # Only a complete, unconstrained intent may use the local translator.
                # Explicit columns, unsupported scopes and conflicting instructions
                # must never be relaxed just because a model can suggest a simpler read.
                question, _ = split_reference(body.work_question)
                evidence(question)
                require_active_account_session(database, user=user)
                previous_binding = (record.analysis_workspace_id, record.analysis_sha256, record.analysis_query)
                database.rollback()
                proposal = await translate_file_question(question, user=user)
                record = _owned_file(database, file_id=file_id, user=user)
                require_active_account_session(database, user=user)
                _analysis_scope(database, user, body.workspace_id)
                if (_file_format(record) != fmt or previous_binding != (
                        record.analysis_workspace_id, record.analysis_sha256, record.analysis_query)):
                    raise HTTPException(409, "file_assignment_conflict")
                raw = read_delimited_upload_version(
                    database, file_id=file_id, user=user, expected_sha256=body.sha256)
                resolved = await run_in_threadpool(bind_proposal, raw, fmt, record.filename, body.work_question, proposal)
            body.query = _parse_analysis_query(resolved)
        except HTTPException:
            raise
        except Exception as error:
            if re.fullmatch(r"(?:xlsx_(?:name|cell)_errors_[0-9]+|work_[a-z_]+)", str(error)):
                raise HTTPException(422, str(error)) from None
            raise HTTPException(422, "work_question_or_format_unsupported") from None
    if record.approved_for_rag and (record.analysis_workspace_id!=body.workspace_id or record.analysis_sha256!=body.sha256
            or record.analysis_query!=_serialized_analysis_query(body.query)):
        raise HTTPException(status_code=409,detail="revoke_source_rag_before_rebinding")
    prepared=None
    if (isinstance(body.query,FileAnalysisQuery) and body.query.data_format=="pdf" and body.query.sheet=="document_parties"
            or isinstance(body.query,DocumentSearchQuery) and _file_format(record)=="pdf"):
        try:prepared=await run_in_threadpool(_prepare_document_extraction,record,raw,require_parties=not isinstance(body.query,DocumentSearchQuery))
        except ValueError:raise HTTPException(status_code=422,detail="invalid_file_analysis") from None
    query = _serialized_analysis_query(body.query)
    if query is not None:
        if len(query) > 2048:
            raise HTTPException(status_code=422, detail="analysis_query_too_large")
        try:
            _uploaded_observation(database, record, raw, body.query, user, body.workspace_id, "primary",prepared_extraction=prepared,admission_only=True)
        except (ValueError, ArithmeticError) as error:
            if re.fullmatch(r"xlsx_(?:(?:name|cell)_errors_[0-9]+|ambiguous_column|invalid_number|precision_limit)", str(error)):
                raise HTTPException(422, str(error)) from None
            raise HTTPException(status_code=422, detail="invalid_file_analysis") from None
    statement = database.query(FileRecord).filter(
        FileRecord.id == file_id, FileRecord.org_id == user["tenant_id"],
        FileRecord.user_id == user["user_id"],
    )
    updated = statement.filter(
        FileRecord.analysis_workspace_id == record.analysis_workspace_id,
        FileRecord.analysis_sha256 == record.analysis_sha256,
        FileRecord.analysis_query == record.analysis_query,
        FileRecord.analysis_extraction_sha256 == record.analysis_extraction_sha256,
    ).update({
        FileRecord.analysis_workspace_id: body.workspace_id,
        FileRecord.analysis_sha256: body.sha256,
        FileRecord.analysis_query: query,
        FileRecord.document_extraction: prepared,
        FileRecord.analysis_extraction_sha256: _extraction_digest(prepared) if prepared else None,
    }, synchronize_session=False)
    if updated != 1:
        database.rollback()
        raise HTTPException(status_code=409, detail="file_assignment_conflict")
    version = sha256((body.sha256 + body.workspace_id + (query or "") + (_extraction_digest(prepared) if prepared else "")).encode()).hexdigest()
    extra = {}
    if body.register_work_read:
        if not isinstance(body.query, FileScalarQuery) and not (body.work_question and isinstance(body.query, FileAnalysisQuery)):
            raise HTTPException(422, "work_query_required")
        operation = getattr(body.query, "operation", "dataset.top-groups")
        extra["tool_name"] = _register_excel_read(database, user, body.workspace_id, file_id, version, operation)
        extra.update(operation=operation, sheet=body.query.sheet, column=body.query.column, aggregate=body.query.aggregate,
                     matched_lines=bool(operation=="dataset.row_count" and body.query.predicates))
    database.commit()
    return {"file_id": file_id, "workspace_id": body.workspace_id, "sha256": body.sha256,
            "analysis_version": version, **extra}


def _register_excel_read(database, user, workspace_id, file_id, version, operation):
    """Only operator-selected reader pairs can serve owned Excel snapshots."""
    import os
    import re
    from app.cognitive.agents.models import ToolCategory, ToolRegistration
    from app.cognitive.agents.tool_registry import ReadSourceBinding, insert_tool_in_session, read_sources_share_credential
    from app.cognitive.protocols.tenant_scope import TenantScope
    from app.db.cognitive_agent_models import AgentToolRegistryRow

    workspace = _analysis_scope(database, user, workspace_id)
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", workspace_id):
        raise HTTPException(422, "unsupported_workspace_locator")
    scope = TenantScope(tenant_id=user["tenant_id"], user_id=user["user_id"], workspace=workspace)
    pair = os.getenv("SIMORGH_WORK_XLSX_READERS", "").split(",")
    if len(pair) != 2 or not all(pair):
        raise HTTPException(503, "work_excel_readers_not_configured")
    templates = [database.get(AgentToolRegistryRow, key) for key in pair]
    sources = []
    for template in templates:
        if not template or template.tenant_id != scope.tenant_id or not template.sandbox_default:
            raise HTTPException(403, "work_excel_reader_denied")
        source = ReadSourceBinding.model_validate(template.metadata_.get("read_source"))
        if (not source.enabled or source.public_reference or source.tenant_id != scope.tenant_id
                or source.workspace_id != workspace_id):
            raise HTTPException(403, "work_excel_reader_denied")
        sources.append(source)
    if (sources[0].readback_tool_name != templates[1].tool_name or sources[0].origin == sources[1].origin
            or read_sources_share_credential(*sources)):
        raise HTTPException(403, "work_excel_independent_reader_required")
    suffix = sha256((file_id + version).encode()).hexdigest()[:32]
    primary, oracle = "upload.file.read." + suffix, "upload.file.oracle." + suffix
    for source, mode, prefix, name in zip(sources, ("primary", "readback"), ("upload-", "oracle-"), (primary, oracle)):
        binding = source.model_dump(exclude_none=True)
        binding.update(source_id=prefix + file_id, version=version, operations={
            operation: {"path_template": f"/v1/files/{{entity_id}}/analysis/{workspace_id}/{version}/{mode}"}
        })
        if mode == "primary":
            binding["readback_tool_name"] = oracle
        tool_id = prefix + suffix
        existing = database.get(AgentToolRegistryRow, tool_id)
        if existing:
            if existing.tenant_id != scope.tenant_id or existing.tool_name != name or existing.metadata_ != {"read_source": binding}:
                raise HTTPException(409, "work_excel_binding_conflict")
            continue
        insert_tool_in_session(database, scope=scope, tool=ToolRegistration(
            tool_id=tool_id, tenant_id=scope.tenant_id, tool_name=name, category=ToolCategory.NETWORK,
            sandbox_default=True, risk_class="medium", description="Workspace Excel snapshot read.",
            metadata={"read_source": binding},
        ))
    return primary


@router.get("/{file_id}/analysis/{workspace_id}/{version}/{mode}")
@router.get("/{file_id}/loans/{loan_id}/analysis/{workspace_id}/{version}/{mode}")
async def read_upload_analysis(
    file_id: str, workspace_id: str, version: str, mode: str,
    user=Depends(get_current_user), database: Session = Depends(db),
    loan_id: str | None = None,
):
    record = _owned_file(database, file_id=file_id, user=user)
    expected = _file_analysis_version(record,workspace_id)
    expected_source_sha256=record.analysis_sha256
    if mode not in {"primary", "readback"} or version != expected or record.analysis_query is None:
        raise HTTPException(status_code=409, detail="analysis_version_mismatch")
    raw = read_delimited_upload_version(
        database, file_id=file_id, user=user, expected_sha256=expected_source_sha256,
        workspace_id=workspace_id,
    )
    if (record.analysis_workspace_id!=workspace_id or record.analysis_sha256!=expected_source_sha256
            or _file_analysis_version(record,workspace_id)!=version):
        raise HTTPException(status_code=409,detail="analysis_version_changed")
    data = json.loads(record.analysis_query)
    query = _parse_analysis_query(data)
    if (isinstance(query, LoanSourceQuery) and loan_id != query.loan_id
            or not isinstance(query, LoanSourceQuery) and loan_id is not None):
        raise HTTPException(status_code=404, detail="loan_source_not_found")
    try:
        observation = _uploaded_observation(database, record, raw, query, user, workspace_id, mode)
    except (ValueError, ArithmeticError):
        raise HTTPException(status_code=422, detail="invalid_file_analysis") from None
    record=_owned_file(database,file_id=file_id,user=user)
    database.refresh(record)
    if (record.analysis_workspace_id!=workspace_id or record.analysis_sha256!=expected_source_sha256
            or _file_analysis_version(record,workspace_id)!=version):
        raise HTTPException(status_code=409,detail="analysis_version_changed")
    _analysis_scope(database,user,workspace_id)
    if mode == "readback":
        observation = {"subject": {
            "tenant_id": user["tenant_id"], "workspace_id": workspace_id,
            "source_id": "upload-" + file_id, "source_version": version,
            "operation_id": query.operation if isinstance(query, (FileScalarQuery, PayrollReconciliationQuery, LabelledClassificationQuery, FileProfileQuery, PdfPaymentBatchQuery, EnterpriseAnalysisQuery, AllocationPolicySourceQuery, DocumentSearchQuery, ReconciliationQuery, PredictiveQuery, LedgerQuery, LoanSourceQuery, PriceIndexQuery, DatedFXQuery, BudgetQuery, InvoiceSubtotalQuery, AssetPolicyQuery, ReceivablesQuery, CostAllocationQuery, PayablesQuery, SettlementQuery, PaymentAllocationQuery, ProjectBudgetQuery, AssetSnapshotQuery, LearnedPredictiveQuery)) else "dataset.top-groups",
            "entity_id": loan_id if isinstance(query, LoanSourceQuery) else file_id,
        }, "observation": observation}
    return {"observation": observation, "verified": False,
            "source_receipt_sha256": sha256(json.dumps(observation, sort_keys=True).encode()).hexdigest()}


@router.get("/{file_id}")
async def get_file(
    file_id: str,
    user=Depends(get_current_user),
    database: Session = Depends(db),
):
    """Stream one uploaded file's bytes back to its owner."""
    record = _owned_file(database, file_id=file_id, user=user)

    content_type = record.content_type or "application/octet-stream"
    # Raster images may render in place; everything else downloads. Never serve
    # SVG/HTML/etc. inline from our origin (stored-XSS defence).
    disposition = "inline" if content_type in _INLINE_SAFE_IMAGE_TYPES else "attachment"
    return FileResponse(
        path=record.storage_path,
        media_type=content_type,
        filename=record.filename,
        content_disposition_type=disposition,
    )


def _rag_source_scope(user, workspace_id):
    # The canonical Memory authority is PRIVATE. Organization knowledge has a
    # separate existing grant contract; never reinterpret an organization file
    # as personal Memory or silently broaden that authority here.
    from app.memory.workspace_authority import resolve_private_memory_workspace
    from app.office.enums import WorkspaceCapability
    scope=resolve_private_memory_workspace(principal_user_id=user["user_id"],
        required_capabilities={WorkspaceCapability.READ_CONTENT,WorkspaceCapability.WRITE_CONTENT})
    if scope.tenant_id!=user["tenant_id"] or scope.workspace_id!=workspace_id:
        raise HTTPException(status_code=404,detail="rag_workspace_not_available")
    return scope


def _source_rag_scope(database,user,workspace_id):
    from app.office.models import WorkspaceRecord
    from app.office.enums import WorkspaceKind
    row=database.query(WorkspaceRecord).filter(WorkspaceRecord.id==workspace_id,
        WorkspaceRecord.tenant_id==user["tenant_id"]).first()
    if row is None:raise HTTPException(404,"rag_workspace_not_available")
    if row.kind==WorkspaceKind.ORGANIZATION.value:
        # Index/revoke creates or removes an owned derived document result.
        # Reuse Office's existing WRITE_CONTENT resolver, not the narrowed
        # business READ scope and never a caller-constructed capability set.
        from app.office.authorization import resolve_business_export_scope
        try:
            scope=resolve_business_export_scope(database,principal_user_id=user["user_id"],workspace_locator=workspace_id)
        except WorkspaceAccessDeniedError:
            raise HTTPException(404,"rag_workspace_not_available") from None
        if scope.tenant_id!=user["tenant_id"]:raise HTTPException(404,"rag_workspace_not_available")
        return scope
    return _rag_source_scope(user,workspace_id)


def validate_rag_source_readback(database, *, scope, memory_id, provenance):
    """Reopen the original owned source; stale RAG projections grant no access."""
    required={"source_file_id","source_sha256","source_workspace_id","source_version"}
    if not required.issubset(provenance) or scope.workspace is None or not scope.user_id:
        raise HTTPException(status_code=404,detail="rag_source_not_available")
    workspace_id=scope.workspace.workspace_id
    if provenance["source_workspace_id"]!=workspace_id:
        raise HTTPException(status_code=404,detail="rag_source_not_available")
    user={"tenant_id":scope.tenant_id,"user_id":scope.user_id}
    record=_owned_file(database,file_id=provenance["source_file_id"],user=user)
    if (not record.approved_for_rag or record.rag_memory_id!=str(memory_id)
            or record.analysis_workspace_id!=workspace_id
            or _file_analysis_version(record,workspace_id)!=provenance["source_version"]):
        raise HTTPException(status_code=404,detail="rag_source_not_available")
    current=_rag_source_scope(user,workspace_id)
    if current!=scope.workspace:
        raise HTTPException(status_code=404,detail="rag_workspace_not_current")
    raw=read_delimited_upload_version(database,file_id=record.id,user=user,
        expected_sha256=provenance["source_sha256"])
    if record.analysis_extraction_sha256 and (
            not record.document_extraction
            or _extraction_digest(record.document_extraction)!=record.analysis_extraction_sha256):
        raise HTTPException(status_code=409,detail="document_extraction_version_mismatch")
    return {"source_readback_sha256":sha256(raw).hexdigest(),
        "source_readback_version":_file_analysis_version(record,workspace_id),
        "source_access_revalidated":True}


class FileRagApproval(BaseModel):
    model_config=ConfigDict(extra="forbid")
    approved: bool = True
    workspace_id: str | None = Field(default=None,min_length=1,max_length=64)
    sha256: str | None = Field(default=None,pattern=r"^[a-f0-9]{64}$")


async def _erase_file_rag(record, user, database, *, surface):
    if record.approved_for_rag and record.analysis_workspace_id:
        scope=_source_rag_scope(database,user,record.analysis_workspace_id)
        from app.office.enums import WorkspaceKind
        if scope.workspace_kind is WorkspaceKind.ORGANIZATION:
            from app.rag.ingest import erase_organization_source
            await run_in_threadpool(erase_organization_source,database,user,record)
            return
    if not record.rag_memory_id:return
    from app.memory.bus import get_memory_bus
    from app.memory.types import MemoryRef, MemoryKind
    from app.memory.authority import personal_write_authority, MemoryOperation, MemoryPurpose, MemoryConsentBasis, MemoryRetentionClass
    from app.office.enums import WorkspaceCapability
    scope=_source_rag_scope(database,user,record.analysis_workspace_id)
    if WorkspaceCapability.WRITE_CONTENT not in scope.capabilities:
        raise HTTPException(status_code=403,detail="workspace_write_required")
    authority=personal_write_authority(tenant_id=user["tenant_id"],user_id=user["user_id"],agent_id=None,
        operation=MemoryOperation.DELETE,purpose=MemoryPurpose.LIFECYCLE,
        consent_basis=MemoryConsentBasis.EXPLICIT_USER_ACTION,retention_class=MemoryRetentionClass.SOURCE_BOUNDED,
        source_surface=surface,correlation_id=str(uuid.uuid4()),workspace=scope)
    outcome=await get_memory_bus().forget(MemoryRef(id=uuid.UUID(record.rag_memory_id),
        kind=MemoryKind.EPISODIC,tenant_id=user["tenant_id"]),"source_file_owner_revocation",authority=authority)
    if not outcome.succeeded:
        raise HTTPException(status_code=409,detail="source_rag_erasure_not_completed")


@router.post("/{file_id}/approve-rag")
async def approve_file_for_rag(file_id: str, body: FileRagApproval | None = None,
    user=Depends(get_current_user), database: Session = Depends(db)):
    """Explicit source-bound ingestion; an approval flag alone is not indexed data."""
    from app.office.enums import WorkspaceCapability
    from app.memory.bus import get_memory_bus
    from app.rag.ingest import ingest_document
    record=database.query(FileRecord).filter(FileRecord.id==file_id,
        FileRecord.org_id==user["tenant_id"],FileRecord.user_id==user["user_id"]).with_for_update().first()
    if record is None:return {"success":False,"detail":"file_not_found"}
    if body is not None and not body.approved:
        await _erase_file_rag(record,user,database,surface="file_rag_revoke")
        record.rag_memory_id=None;record.approved_for_rag=False;database.commit()
        return {"success":True,"file_id":file_id,"approved_for_rag":False,"rag_status":"revoked"}
    if not record.analysis_workspace_id:
        if body is None or not body.workspace_id or not body.sha256:
            raise HTTPException(status_code=409,detail="explicit_file_workspace_assignment_required")
        _source_rag_scope(database,user,body.workspace_id)
        read_delimited_upload_version(database,file_id=file_id,user=user,expected_sha256=body.sha256)
        record.analysis_workspace_id=body.workspace_id;record.analysis_sha256=body.sha256
        database.flush()
    elif body is not None and (body.workspace_id and body.workspace_id!=record.analysis_workspace_id
            or body.sha256 and body.sha256!=record.analysis_sha256):
        raise HTTPException(status_code=409,detail="explicit_source_reassignment_required")
    scope=_source_rag_scope(database,user,record.analysis_workspace_id)
    if WorkspaceCapability.WRITE_CONTENT not in scope.capabilities:
        raise HTTPException(status_code=403,detail="workspace_write_required")
    raw=read_delimited_upload_version(database,file_id=file_id,user=user,
        expected_sha256=record.analysis_sha256)
    if _file_format(record)=="pdf" and not record.document_extraction:
        prepared=await run_in_threadpool(_prepare_document_extraction,record,raw,require_parties=False)
        if prepared:
            record.document_extraction=prepared
            record.analysis_extraction_sha256=_extraction_digest(prepared)
    from app.office.enums import WorkspaceKind
    if scope.workspace_kind is WorkspaceKind.ORGANIZATION:
        from app.rag.ingest import ingest_organization_source
        result=await run_in_threadpool(ingest_organization_source,database,user,record,raw)
        try:
            if _source_rag_scope(database,user,record.analysis_workspace_id)!=scope:
                raise HTTPException(409,"workspace_authority_changed")
            record.approved_for_rag=True
            database.commit()
        except Exception:
            database.rollback()
            # Unlinked projections cannot be retrieved; also remove their
            # retained content through the SAME current authority/lifecycle.
            from app.rag.ingest import erase_organization_source
            await run_in_threadpool(erase_organization_source,database,user,record)
            raise
        return {"success":True,"file_id":file_id,"approved_for_rag":True,**result}
    bus=get_memory_bus()
    if not bus.embed.is_semantic:raise HTTPException(status_code=503,detail="semantic_embedding_required")
    if record.rag_memory_id:
        existing=bus.store.fetch_episodic_candidates(tenant_id=user["tenant_id"],user_id=user["user_id"],
            agent_id=None,time_window_start=None,time_window_end=None,limit=1,
            candidate_ids=[record.rag_memory_id],workspace=scope)
        if existing:
            return {"success":True,"file_id":file_id,"approved_for_rag":True,
                "memory_id":record.rag_memory_id,"rag_status":"canonical_source_already_persisted"}
    if _file_format(record)=="pdf":
        import io
        from pypdf import PdfReader
        reader=PdfReader(io.BytesIO(raw))
        if reader.is_encrypted or len(reader.pages)>100:raise HTTPException(status_code=422,detail="unsupported_pdf_bounds")
        if not record.document_extraction:
            prepared=await run_in_threadpool(_prepare_document_extraction,record,raw,require_parties=False)
            if prepared:
                record.document_extraction=prepared
                record.analysis_extraction_sha256=_extraction_digest(prepared)
        if record.document_extraction:
            if (record.document_extraction.get("source_sha256")!=record.analysis_sha256
                    or _extraction_digest(record.document_extraction)!=record.analysis_extraction_sha256
                    or record.document_extraction.get("receipt",{}).get("status")!="completed"
                    or sha256(record.document_extraction.get("markdown","").encode()).hexdigest()
                        !=record.document_extraction.get("receipt",{}).get("markdown_sha256")):
                raise HTTPException(status_code=409,detail="document_extraction_version_mismatch")
            text=record.document_extraction["markdown"]
        else:text="\n".join(page.extract_text() or "" for page in reader.pages)
    elif _file_format(record) in {"delimited","json","sql","sqlite","xls","xlsx","docx"}:
        from app.rag.ingest import organization_source_text
        text=organization_source_text(record,raw)
    else:
        raise HTTPException(status_code=422,detail="rag_source_format_not_yet_supported")
    if not text.strip():raise HTTPException(status_code=422,detail="document_text_required")
    if len(text)>200000:raise HTTPException(status_code=413,detail="rag_source_text_too_large")
    version=_file_analysis_version(record,scope.workspace_id)
    outcome=await ingest_document(user["tenant_id"],user["user_id"],text,workspace=scope,bus=bus,
        source_reference={"source_file_id":file_id,"source_sha256":record.analysis_sha256,
            "source_workspace_id":scope.workspace_id,"source_version":version})
    # Memory enforces current authority and persists before the upload claims RAG.
    record.rag_memory_id=outcome["memory_id"];record.approved_for_rag=True
    try:
        database.commit()
    except Exception:
        database.rollback()
        from types import SimpleNamespace
        # A durable Memory write must not become an untracked retained copy
        # when linking it to its original upload fails.
        await _erase_file_rag(SimpleNamespace(rag_memory_id=outcome["memory_id"],
            analysis_workspace_id=scope.workspace_id),user,database,surface="file_rag_link_failed")
        raise
    return {"success":True,"file_id":file_id,"approved_for_rag":True,
        **outcome,"rag_status":"canonical_persisted_projection_pending","source_version":version}


@router.delete("/{file_id}")
async def delete_file(
    file_id: str,
    user=Depends(get_current_user),
    database: Session = Depends(db)
):
    """Permanently remove one of the caller's OWN Library files.

    Fills the gap that made ``DELETE /v1/files/{id}`` answer 405 (only
    upload/list/get/approve-rag existed), which surfaced in the Web OS Library
    as "Method Not Allowed" on the trash button.

    OWASP A01/BOLA: scoped to BOTH ``org_id == caller.tenant_id`` AND
    ``user_id == caller.user_id``, mirroring get_file — a file owned by another
    tenant/user returns the same 404 as a non-existent id, so ownership is never
    probeable. ``file_records`` has no inbound FKs, so this hard-deletes the row
    (the Library's authoritative state) and THEN best-effort unlinks the stored
    bytes to free disk; if the unlink fails the Library is still correct. The
    200 ``{"success": true, ...}`` body matches what the Web OS deleteFile
    handler checks (``r.data.success``).
    """
    record = database.query(FileRecord).filter(
        FileRecord.id == file_id,
        FileRecord.org_id == user["tenant_id"],
        FileRecord.user_id == user["user_id"],
    ).first()

    if not record:
        raise HTTPException(status_code=404, detail="file_not_found")

    await _erase_file_rag(record,user,database,surface="file_delete")
    storage_path = record.storage_path
    database.delete(record)
    database.commit()

    try:
        if storage_path and os.path.exists(storage_path):
            os.remove(storage_path)
    except OSError as exc:
        # The authoritative row is already gone, so the Library is correct and
        # the orphan bytes are unreachable (get_file requires a matching row).
        # But a silent failure leaves the bytes on disk with no operator trail —
        # for a user-initiated (and privacy-sensitive) delete that is worth a
        # WARNING so a sweep/audit can reclaim them. We log the id + errno, never
        # the path (it embeds tenant/user), and still return success because the
        # deletion the caller asked for (the row) did happen.
        _log.warning(
            "file %s row deleted but byte unlink failed (%s); orphan bytes need cleanup",
            file_id,
            type(exc).__name__,
        )

    # Also drop the in-memory OCR cache for this file: it holds the extracted text,
    # which is as sensitive as the original bytes and must not outlive a
    # user-initiated delete. Instant and I/O-free (a dict pop), so it runs inline.
    attachment_ocr.purge_cache(storage_path)

    return {
        "success": True,
        "file_id": file_id,
        "deleted": True
    }
