"""Limit constants for Phase 7.U Layer 1 chat substrate.

Application-layer limits enforced in the 7.U.4 repository layer; the
schema does not encode these as CHECK constraints (the schema enforces
only what's structurally impossible — role values, sequence uniqueness,
tenant consistency). Decoupling app-layer limits from the schema keeps
limits raisable later without a migration.
"""
from __future__ import annotations

# Thread.
MAX_THREAD_TITLE_LENGTH: int = 255
MAX_THREADS_PER_TENANT: int = 10_000

# Message.
MAX_MESSAGE_CONTENT_LENGTH: int = 32_768  # chars; ~8000 LLM tokens
MAX_MESSAGES_PER_THREAD: int = 5_000

# File attachments per message.
MAX_FILES_PER_MESSAGE: int = 8
MAX_FILE_SIZE_BYTES: int = 25 * 1024 * 1024  # 25 MiB per file
MAX_FILE_NAME_LENGTH: int = 255
MAX_FILE_TYPE_LENGTH: int = 64
MAX_STORAGE_REF_LENGTH: int = 4_096  # bytes; reasonable upper bound for an S3-style key

# Sequence assignment safety net (7.U.4 implementation-time choice).
SEQUENCE_RETRY_MAX_ATTEMPTS: int = 5  # if retry-on-conflict shape is picked
SEQUENCE_RETRY_BACKOFF_MS: int = 25
