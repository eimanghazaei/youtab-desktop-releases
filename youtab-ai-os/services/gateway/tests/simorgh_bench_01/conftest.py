"""Make the SIMORGH-BENCH-01 harness importable from the gateway test suite.

The harness lives under ``<repo>/benchmarks/simorgh_bench_01`` (self-contained,
outside the gateway's ``app`` package). These unit tests import it as the
top-level package ``simorgh_bench_01``; adding ``<repo>/benchmarks`` to
``sys.path`` here keeps the tests self-contained and requires no real backend.
"""

from __future__ import annotations

import sys
from pathlib import Path

# tests/simorgh_bench_01/conftest.py -> parents: [0]=simorgh_bench_01, [1]=tests,
# [2]=gateway, [3]=services, [4]=<repo root>.
_REPO_ROOT = Path(__file__).resolve().parents[4]
_BENCHMARKS_DIR = _REPO_ROOT / "benchmarks"

if _BENCHMARKS_DIR.is_dir():
    p = str(_BENCHMARKS_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)
