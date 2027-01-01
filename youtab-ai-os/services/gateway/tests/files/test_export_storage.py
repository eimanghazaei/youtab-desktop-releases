"""Actual bounded writer/symlink/exclusive-create tests; no mocked file effects."""
import hashlib

import pytest
from app.files.export_storage import _write_owned, _run_write, ExportStorageError
from app.youtab_chat.schemas import ChatMessageIn
from pydantic import ValidationError


def test_owned_store_actual_bytes_exclusive_and_tenant_isolation(tmp_path):
    root = str(tmp_path / "uploads")
    name = "a" * 32 + "_report.xlsx"
    data = b"actual-binary\x00\xff"
    receipt = _run_write(root, "tenant-a", "owner", name, data)
    path = tmp_path / "uploads" / hashlib.sha256(b"tenant-a").hexdigest() / hashlib.sha256(b"owner").hexdigest() / "ask" / name
    assert path.read_bytes() == data
    assert receipt == {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}
    with pytest.raises(ExportStorageError):
        _run_write(root, "tenant-a", "owner", name, b"overwrite")
    assert path.read_bytes() == data
    _run_write(root, "tenant-b", "owner", name, b"other")
    assert path.read_bytes() == data


def test_no_arbitrary_path_and_symlink_escape(tmp_path):
    root, outside = tmp_path / "uploads", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / hashlib.sha256(b"tenant-a").hexdigest()).symlink_to(outside, target_is_directory=True)
    with pytest.raises(OSError):
        _write_owned(str(root), "tenant-a", "owner", "a" * 32 + "_report.pdf", b"data")
    assert list(outside.iterdir()) == []
    for bad in ("../escape.pdf", "/tmp/escape.xlsx", "a_report.pdf"):
        with pytest.raises(ExportStorageError):
            _write_owned(str(root), "tenant-a", "owner", bad, b"data")


def test_storage_requires_explicit_format_not_just_a_flag():
    with pytest.raises(ValidationError, match="stored_exports_require_explicit_formats"):
        ChatMessageIn(content="2+2", store_exports=True)
